"""
DeepLabV3 PseudoSeg-Lite Semi-Supervised Learning (SSL) 訓練腳本
實現 PseudoSeg-Lite 的核心功能：
- Teacher EMA (Exponential Moving Average)
- Soft pseudo labels
- Top confidence mask
- Weak-strong augmentation
"""

import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split, Dataset
import albumentations as A
import cv2
import random
import copy

# 添加 ML_DL_final_utils_data 路徑到 sys.path
base_path = Path(__file__).parent / "ML_DL_final_utils_data"
sys.path.insert(0, str(base_path))
from utils.utils import set_seed

# 導入模型定義（文件名包含括號，使用 importlib）
import importlib.util
model_file = Path(__file__).parent / "model(DeepLabV3).py"
spec = importlib.util.spec_from_file_location("model_deeplabv3", model_file)
model_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_module)
DeepLabV3 = model_module.DeepLabV3

# 導入訓練輔助功能
from train_helper import TrainingLogger, compute_miou

# ----------------------------
# Dataset
# ----------------------------
class LabeledDataset(Dataset):
    """
    載入有標籤的數據集（PNG格式）
    """
    def __init__(self, root: str, img_size: int = 720, augment: bool = False):
        self.root = Path(root)
        self.img_dir = self.root / "images"
        self.mask_dir = self.root / "masks"
        
        assert self.img_dir.is_dir() and self.mask_dir.is_dir(), \
            f"Expect data_dir/images & data_dir/masks. Found: {self.img_dir} and {self.mask_dir}"
        
        # 獲取所有PNG圖片文件名
        all_names = sorted([p.name for p in self.img_dir.iterdir() 
                           if p.is_file() and p.suffix.lower() == '.png'])
        
        # 過濾：檢查每個 image 是否有對應的 mask，且尺寸一致
        self.names = []
        for name in all_names:
            mask_path = self.mask_dir / name
            if mask_path.exists():
                try:
                    img = Image.open(self.img_dir / name)
                    mask = Image.open(mask_path)
                    if img.size == mask.size:
                        self.names.append(name)
                except:
                    continue
        
        self.img_size = img_size
        self.augment = augment
        
        # Weak augmentation (用於 labeled data)
        self.weak_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
        ], additional_targets={"mask": "mask"})
        
        # Strong augmentation (用於 labeled data)
        self.strong_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.10,
                rotate_limit=30,
                border_mode=0,
                p=0.7
            ),
            A.RandomResizedCrop(
                size=(img_size, img_size),
                scale=(0.7, 1.0),
                ratio=(0.9, 1.1),
                p=0.6
            ),
            A.GaussianBlur(p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        ], additional_targets={"mask": "mask"})
    
    def __len__(self):
        return len(self.names)
    
    def __getitem__(self, idx):
        name = self.names[idx]
        
        # 載入圖片和mask
        img = Image.open(self.img_dir / name).convert("L")
        mask = Image.open(self.mask_dir / name).convert("L")
        
        img = np.array(img, dtype=np.uint8)
        mask = (np.array(mask, dtype=np.uint8) > 127).astype(np.uint8)
        
        # Resize到目標尺寸
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[:2] != (self.img_size, self.img_size):
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        
        # Augmentation
        if self.augment:
            augmented = self.strong_transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]
        
        # 確保尺寸正確
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[:2] != (self.img_size, self.img_size):
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        
        # 轉換為tensor
        img_t = torch.from_numpy(img).float().div_(255.0).unsqueeze(0)
        mask_t = torch.from_numpy(mask).float().unsqueeze(0)
        
        return img_t, mask_t, name


class UnlabeledDataset(Dataset):
    """
    載入無標籤的數據集（支持 PNG 和 TIF 格式）
    返回原始圖片，augmentation 在訓練時應用
    """
    def __init__(self, root: str, img_size: int = 720):
        self.root = Path(root)
        self.img_dir = self.root / "images"
        
        assert self.img_dir.is_dir(), f"Expect data_dir/images. Found: {self.img_dir}"
        
        # 獲取所有圖片文件名（支持 PNG 和 TIF）
        all_files = list(self.img_dir.iterdir())
        self.names = sorted([p.name for p in all_files 
                             if p.is_file() and p.suffix.lower() in ['.png', '.jpg', '.jpeg', '.tif', '.tiff']])
        
        if len(self.names) == 0:
            # 調試信息：顯示目錄中的實際文件
            print(f"   ⚠️  警告：在 {self.img_dir} 中找不到圖片文件")
            print(f"   📋 目錄中的文件（前10個）:")
            for f in all_files[:10]:
                print(f"      - {f.name} (suffix: {f.suffix})")
            if len(all_files) > 10:
                print(f"      ... 還有 {len(all_files) - 10} 個文件")
        
        self.img_size = img_size
    
    def __len__(self):
        return len(self.names)
    
    def __getitem__(self, idx):
        name = self.names[idx]
        
        # 載入圖片
        img = Image.open(self.img_dir / name).convert("L")
        img = np.array(img, dtype=np.uint8)
        
        # Resize到目標尺寸
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        
        # 返回原始圖片（augmentation在訓練時應用）
        img_t = torch.from_numpy(img).float().div_(255.0).unsqueeze(0)
        
        return img_t, name


# ----------------------------
# EMA (Exponential Moving Average) for Teacher
# ----------------------------
def update_teacher_ema(student_model, teacher_model, alpha=0.99):
    """
    使用 EMA 更新 Teacher 模型權重
    
    Args:
        student_model: Student 模型
        teacher_model: Teacher 模型
        alpha: EMA 係數 (0 < alpha <= 1)，越大更新越慢
    """
    with torch.no_grad():
        for student_param, teacher_param in zip(student_model.parameters(), teacher_model.parameters()):
            teacher_param.data.mul_(alpha).add_(student_param.data, alpha=1 - alpha)


# ----------------------------
# Top Confidence Mask
# ----------------------------
def get_top_confidence_mask(probs, top_ratio=0.5):
    """
    獲取高置信度區域的 mask
    
    Args:
        probs: 概率圖 (B, C, H, W) 或 (B, H, W)
        top_ratio: 保留前 top_ratio 比例的像素
    
    Returns:
        mask: 二值 mask，1 表示高置信度區域，0 表示低置信度區域
    """
    if probs.dim() == 4:
        # (B, C, H, W) -> (B, H, W)
        probs = probs.squeeze(1)
    
    B, H, W = probs.shape
    
    # 計算每個樣本的置信度（使用 entropy 或直接使用概率）
    # 這裡使用概率的絕對值（距離0.5越遠，置信度越高）
    confidence = torch.abs(probs - 0.5)  # (B, H, W)
    
    # 計算每個樣本的閾值（保留 top_ratio 的像素）
    flat_confidence = confidence.view(B, -1)  # (B, H*W)
    k = int(H * W * top_ratio)
    k = max(1, k)  # 至少保留1個像素
    
    # 獲取每個樣本的 top-k 閾值
    topk_values, _ = torch.topk(flat_confidence, k, dim=1)
    threshold = topk_values[:, -1:]  # (B, 1)
    threshold = threshold.unsqueeze(-1)  # (B, 1, 1)
    
    # 生成 mask
    mask = (confidence >= threshold).float()  # (B, H, W)
    
    return mask


# ----------------------------
# Loss Functions
# ----------------------------
def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Dice Loss"""
    probs = torch.sigmoid(logits)
    num = 2.0 * (probs * targets).sum(dim=(2, 3)) + eps
    den = (probs ** 2).sum(dim=(2, 3)) + (targets ** 2).sum(dim=(2, 3)) + eps
    dice = 1.0 - (num / den)
    return dice.mean()


def weighted_bce_loss(logits: torch.Tensor, targets: torch.Tensor, pos_weight: float) -> torch.Tensor:
    """加權 BCE Loss"""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    weights = torch.where(targets > 0.5, pos_weight, 1.0)
    weighted_bce = (bce * weights).mean()
    return weighted_bce


def soft_pseudo_loss(logits: torch.Tensor, soft_targets: torch.Tensor, confidence_mask: torch.Tensor) -> torch.Tensor:
    """
    Soft Pseudo Label Loss（使用 soft targets 而不是硬標籤）
    
    Args:
        logits: Student 模型輸出 (B, C, H, W)
        soft_targets: Teacher 模型輸出的 soft pseudo labels (B, C, H, W)，值在 [0, 1]
        confidence_mask: 置信度 mask (B, H, W)，1 表示高置信度區域
    
    Returns:
        loss: 加權的 soft pseudo loss
    """
    probs = torch.sigmoid(logits)  # (B, C, H, W)
    
    # 計算 soft cross-entropy loss
    # L = -[soft_target * log(prob) + (1-soft_target) * log(1-prob)]
    eps = 1e-8
    loss = -(soft_targets * torch.log(probs + eps) + 
             (1 - soft_targets) * torch.log(1 - probs + eps))
    
    # 應用置信度 mask
    if confidence_mask.dim() == 3:
        confidence_mask = confidence_mask.unsqueeze(1)  # (B, 1, H, W)
    
    loss = loss * confidence_mask
    
    # 只計算有 mask 的區域
    valid_pixels = confidence_mask.sum()
    if valid_pixels > 0:
        loss = loss.sum() / valid_pixels
    else:
        loss = torch.tensor(0.0, device=logits.device)
    
    return loss


# ----------------------------
# Main Training Function
# ----------------------------
def main():
    """主訓練函數 - PseudoSeg-Lite SSL"""
    # 配置參數
    configs = {
        "model_save_dir": "./models_pseudoseg",
        "pretrained_weight": "./train0/model_epoch56_val0.184925(0.78381).pth",
        "resume_from": "last.pth",  # None 或 "last.pth" 或權重文件路徑
        "img_size": 720,
        "base_ch": 32,
        "epochs": 20,
        "batch_size": 4,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "val_split": 0.2,
        "thresh": 0.5,
        "seed": 42,
        "val_loss_thre": 0.25,
        "val_mIOU_thre": 0.75,
        # PseudoSeg-Lite 特定參數
        "ema_alpha": 0.99,  # EMA 係數
        "top_confidence_ratio": 0.5,  # Top confidence mask 比例
        "unlabeled_weight": 1.0,  # Unlabeled data 的 loss 權重
        "labeled_weight": 1.0,  # Labeled data 的 loss 權重
        # Loss weights for labeled data
        "loss_weights": {
            0: 0.39,  # 前景權重（基於統計）
        },
        # LR Scheduler
        "use_scheduler": True,
        "scheduler_type": "cosine",
        "scheduler_T_max": 20,
    }
    
    # 設定數據集路徑
    base_dir = Path(__file__).parent
    labeled_dir = base_dir / "ML_DL_final_utils_data" / "datasets"
    unlabeled_dir = base_dir / "ML_DL_final_utils_data" / "unlabel_images"
    
    print("=" * 60)
    print("DeepLabV3 PseudoSeg-Lite Semi-Supervised Learning")
    print("=" * 60)
    print(f"📁 Labeled 數據集: {labeled_dir}")
    print(f"📁 Unlabeled 數據集: {unlabeled_dir}")
    print(f"📁 預訓練權重: {configs['pretrained_weight']}")
    print(f"📁 模型保存目錄: {configs['model_save_dir']}")
    print(f"📐 輸入尺寸: {configs['img_size']} x {configs['img_size']}")
    print(f"📊 EMA Alpha: {configs['ema_alpha']}")
    print(f"📊 Top Confidence Ratio: {configs['top_confidence_ratio']}")
    
    # 檢查數據集是否存在
    if not labeled_dir.exists():
        raise FileNotFoundError(f"Labeled 數據集目錄不存在: {labeled_dir}")
    if not unlabeled_dir.exists():
        raise FileNotFoundError(f"Unlabeled 數據集目錄不存在: {unlabeled_dir}")
    
    # 檢查預訓練權重是否存在
    pretrained_path = Path(configs["pretrained_weight"])
    if not pretrained_path.exists():
        raise FileNotFoundError(f"預訓練權重不存在: {pretrained_path}")
    
    # 設定隨機種子
    set_seed(configs["seed"])
    
    # 檢查 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  使用設備: {device}")
    if torch.cuda.is_available():
        print(f"   GPU 名稱: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA 版本: {torch.version.cuda}")
    
    # 創建輸出目錄
    out_dir = base_dir / "outputs_pseudoseg"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化訓練日誌記錄器
    csv_path = out_dir / "training_log_pseudoseg.csv"
    logger = TrainingLogger(str(csv_path), configs["model_save_dir"])
    
    # 載入數據集
    print(f"\n📥 載入數據集...")
    ds_labeled = LabeledDataset(str(labeled_dir), img_size=configs["img_size"], augment=True)
    ds_unlabeled = UnlabeledDataset(str(unlabeled_dir), img_size=configs["img_size"])
    print(f"   Labeled: {len(ds_labeled)} 張圖片")
    print(f"   Unlabeled: {len(ds_unlabeled)} 張圖片")
    
    # 分割訓練集和驗證集（只對 labeled data 分割）
    if configs["val_split"] > 0:
        n_total = len(ds_labeled)
        n_val = max(1, int(round(n_total * configs["val_split"])))
        n_train = n_total - n_val
        train_labeled, val_labeled = random_split(
            ds_labeled, [n_train, n_val], 
            generator=torch.Generator().manual_seed(configs["seed"])
        )
        print(f"   Labeled 訓練集: {n_train} 張, 驗證集: {n_val} 張")
    else:
        train_labeled = ds_labeled
        val_labeled = None
    
    # 檢查 unlabeled dataset 是否為空
    if len(ds_unlabeled) == 0:
        raise ValueError(f"Unlabeled 數據集為空！請檢查 {unlabeled_dir}/images 目錄中是否有圖片文件（支持 .png, .jpg, .jpeg, .tif, .tiff）")
    
    # 創建 DataLoader
    dl_labeled = DataLoader(train_labeled, batch_size=configs["batch_size"], shuffle=True, pin_memory=True)
    dl_unlabeled = DataLoader(ds_unlabeled, batch_size=configs["batch_size"], shuffle=True, pin_memory=True)
    val_batch_size = max(2, configs["batch_size"])
    vdl = DataLoader(val_labeled, batch_size=val_batch_size, shuffle=False) if val_labeled else None
    
    # 創建 Student 和 Teacher 模型
    print(f"\n🏗️  創建模型...")
    student_model = DeepLabV3(in_ch=1, out_ch=1, backbone='resnet50', pretrained=False).to(device)
    teacher_model = copy.deepcopy(student_model).to(device)
    
    # 載入預訓練權重到 Student（Teacher 會通過 EMA 更新）
    checkpoint_path = Path(configs["pretrained_weight"])
    print(f"📥 載入預訓練權重: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # 處理不同的 checkpoint 格式
    state_dict = None
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            model_data = checkpoint['model']
            if isinstance(model_data, dict):
                sample_keys = list(model_data.keys())[:3] if model_data else []
                if any('deeplab' in str(k).lower() or 'backbone' in str(k).lower() for k in sample_keys):
                    state_dict = model_data
        else:
            # 檢查是否為直接的 state_dict
            sample_keys = list(checkpoint.keys())[:3] if checkpoint else []
            if any('deeplab' in str(k).lower() or 'backbone' in str(k).lower() for k in sample_keys):
                state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    if state_dict is not None:
        try:
            student_model.load_state_dict(state_dict, strict=True)
            teacher_model.load_state_dict(state_dict, strict=True)
            print(f"   ✅ 權重載入完成")
        except RuntimeError as e:
            print(f"   ⚠️  Strict mode 載入失敗，嘗試非 strict mode...")
            student_model.load_state_dict(state_dict, strict=False)
            teacher_model.load_state_dict(state_dict, strict=False)
            print(f"   ✅ 權重載入完成（非 strict mode）")
    else:
        print(f"   ⚠️  無法從 checkpoint 中提取 state_dict，使用隨機初始化")
    
    # 設置 Teacher 為 eval 模式（不更新梯度）
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False
    
    # 優化器和學習率調度器（只優化 Student）
    opt = torch.optim.AdamW(student_model.parameters(), lr=configs["lr"], weight_decay=configs["weight_decay"])
    
    if configs["use_scheduler"]:
        if configs["scheduler_type"] == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=configs["scheduler_T_max"], eta_min=1e-6
            )
            print(f"   📊 使用 CosineAnnealingLR (T_max={configs['scheduler_T_max']})")
        else:
            scheduler = None
    else:
        scheduler = None
    
    # 初始化最佳指標
    best_val_loss = float("inf")
    best_val_miou = 0.0
    start_epoch = 0
    
    # 如果從 last.pth 恢復
    if configs["resume_from"] == "last.pth":
        last_pth_path = Path(configs["model_save_dir"]) / "last.pth"
        if last_pth_path.exists():
            print(f"📥 從 last.pth 恢復訓練狀態: {last_pth_path}")
            checkpoint = torch.load(last_pth_path, map_location=device, weights_only=False)
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch']
            if 'model_state_dict' in checkpoint:
                student_model.load_state_dict(checkpoint['model_state_dict'])
                teacher_model.load_state_dict(checkpoint['model_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                opt.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint and scheduler is not None:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if 'best_val_loss' in checkpoint:
                best_val_loss = checkpoint['best_val_loss']
            if 'best_val_miou' in checkpoint:
                best_val_miou = checkpoint['best_val_miou']
            print(f"   ✅ 恢復訓練狀態：從 epoch {start_epoch + 1} 開始")
    
    bce = nn.BCEWithLogitsLoss()
    
    # 確保模型保存目錄存在
    model_save_dir = Path(configs["model_save_dir"])
    model_save_dir.mkdir(parents=True, exist_ok=True)
    
    # 開始訓練
    print(f"\n🚀 開始訓練...")
    print(f"   Labeled weight: {configs['labeled_weight']}")
    print(f"   Unlabeled weight: {configs['unlabeled_weight']}")
    
    # 創建 unlabeled data 的迭代器（可以無限循環）
    unlabeled_iter = iter(dl_unlabeled)
    
    for epoch in range(start_epoch + 1, configs["epochs"] + 1):
        # 訓練階段
        student_model.train()
        running_loss = 0.0
        running_labeled_loss = 0.0
        running_unlabeled_loss = 0.0
        
        pbar = tqdm(dl_labeled, desc=f'Epoch {epoch}/{configs["epochs"]}')
        
        for batch_idx, (img_labeled, mask_labeled, names_labeled) in enumerate(pbar):
            img_labeled = img_labeled.to(device, non_blocking=True)
            mask_labeled = mask_labeled.to(device, non_blocking=True)
            
            # 獲取 unlabeled data
            try:
                img_unlabeled, names_unlabeled = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(dl_unlabeled)
                img_unlabeled, names_unlabeled = next(unlabeled_iter)
            
            img_unlabeled = img_unlabeled.to(device, non_blocking=True)
            
            # ========== Labeled Data Loss ==========
            try:
                logits_labeled = student_model(img_labeled)
            except ValueError as e:
                if "Expected more than 1 value per channel when training" in str(e):
                    student_model.eval()
                    logits_labeled = student_model(img_labeled)
                    student_model.train()
                else:
                    raise
            
            # Weighted BCE + Dice Loss
            pos_weight = configs["loss_weights"][0]
            pos_weight_tensor = torch.tensor(pos_weight, device=device).view(1, 1, 1, 1)
            bce_labeled = weighted_bce_loss(logits_labeled, mask_labeled, pos_weight_tensor)
            dice_labeled = dice_loss(logits_labeled, mask_labeled)
            loss_labeled = 0.5 * bce_labeled + 0.5 * dice_labeled
            
            # ========== Unlabeled Data Loss (PseudoSeg-Lite) ==========
            # 1. Teacher 生成 soft pseudo labels (weak augmentation)
            # 對 unlabeled data 應用 weak augmentation
            weak_transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
            ])
            
            # 將 tensor 轉換為 numpy 進行 augmentation
            img_unlabeled_np_list = []
            for i in range(img_unlabeled.size(0)):
                img_np = (img_unlabeled[i, 0].cpu().numpy() * 255).astype(np.uint8)
                augmented = weak_transform(image=img_np)
                img_unlabeled_np_list.append(augmented["image"])
            
            # 轉換回 tensor
            img_unlabeled_weak = torch.stack([
                torch.from_numpy(img_np).float().div_(255.0).unsqueeze(0)
                for img_np in img_unlabeled_np_list
            ]).to(device)
            
            with torch.no_grad():
                teacher_model.eval()
                logits_teacher = teacher_model(img_unlabeled_weak)
                soft_pseudo_labels = torch.sigmoid(logits_teacher)  # (B, C, H, W)
            
            # 2. 獲取 top confidence mask
            confidence_mask = get_top_confidence_mask(
                soft_pseudo_labels, 
                top_ratio=configs["top_confidence_ratio"]
            )  # (B, H, W)
            
            # 3. Student 在 strong augmentation 的 unlabeled data 上預測
            # 對 unlabeled data 應用 strong augmentation
            strong_transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=0.10,
                    rotate_limit=30,
                    border_mode=0,
                    p=0.7
                ),
                A.RandomResizedCrop(
                    size=(configs["img_size"], configs["img_size"]),
                    scale=(0.7, 1.0),
                    ratio=(0.9, 1.1),
                    p=0.6
                ),
                A.GaussianBlur(p=0.3),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            ])
            
            # 將 tensor 轉換為 numpy 進行 augmentation
            img_unlabeled_strong_np_list = []
            for i in range(img_unlabeled.size(0)):
                img_np = (img_unlabeled[i, 0].cpu().numpy() * 255).astype(np.uint8)
                augmented = strong_transform(image=img_np)
                img_unlabeled_strong_np_list.append(augmented["image"])
            
            # 轉換回 tensor
            img_unlabeled_strong = torch.stack([
                torch.from_numpy(img_np).float().div_(255.0).unsqueeze(0)
                for img_np in img_unlabeled_strong_np_list
            ]).to(device)
            
            try:
                logits_student_unlabeled = student_model(img_unlabeled_strong)
            except ValueError as e:
                if "Expected more than 1 value per channel when training" in str(e):
                    student_model.eval()
                    logits_student_unlabeled = student_model(img_unlabeled_strong)
                    student_model.train()
                else:
                    raise
            
            # 4. 計算 soft pseudo loss
            # 注意：需要將 soft_pseudo_labels 調整到與 strong augmentation 後的尺寸一致
            # 如果 strong augmentation 改變了尺寸（如 RandomResizedCrop），需要 resize
            if soft_pseudo_labels.shape[2:] != logits_student_unlabeled.shape[2:]:
                soft_pseudo_labels = F.interpolate(
                    soft_pseudo_labels,
                    size=logits_student_unlabeled.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
                confidence_mask = F.interpolate(
                    confidence_mask.unsqueeze(1),
                    size=logits_student_unlabeled.shape[2:],
                    mode='nearest'
                ).squeeze(1)
            
            loss_unlabeled = soft_pseudo_loss(
                logits_student_unlabeled, 
                soft_pseudo_labels, 
                confidence_mask
            )
            
            # ========== Total Loss ==========
            total_loss = (configs["labeled_weight"] * loss_labeled + 
                         configs["unlabeled_weight"] * loss_unlabeled)
            
            # 反向傳播
            opt.zero_grad()
            total_loss.backward()
            opt.step()
            
            # 更新 Teacher (EMA)
            update_teacher_ema(student_model, teacher_model, alpha=configs["ema_alpha"])
            
            # 記錄損失
            running_loss += total_loss.item() * img_labeled.size(0)
            running_labeled_loss += loss_labeled.item() * img_labeled.size(0)
            running_unlabeled_loss += loss_unlabeled.item() * img_unlabeled.size(0)
            
            # 顯示進度
            current_lr = opt.param_groups[0]['lr']
            pbar.set_postfix(
                loss=f"{total_loss.item():.4f}",
                labeled=f"{loss_labeled.item():.4f}",
                unlabeled=f"{loss_unlabeled.item():.4f}",
                lr=f"{current_lr:.2e}"
            )
        
        tr_loss = running_loss / len(dl_labeled.dataset)
        tr_labeled_loss = running_labeled_loss / len(dl_labeled.dataset)
        tr_unlabeled_loss = running_unlabeled_loss / len(dl_unlabeled.dataset)
        
        # 更新學習率
        if scheduler is not None:
            scheduler.step()
        
        # 驗證階段
        if vdl:
            student_model.eval()
            vl = 0.0
            with torch.no_grad():
                for img, mask, names in vdl:
                    img = img.to(device)
                    mask = mask.to(device)
                    
                    logits = student_model(img)
                    
                    # 計算loss
                    pos_weight_tensor = torch.tensor(configs["loss_weights"][0], device=device).view(1, 1, 1, 1)
                    bce_val = weighted_bce_loss(logits, mask, pos_weight_tensor)
                    dice_val = dice_loss(logits, mask)
                    loss_val = 0.5 * bce_val + 0.5 * dice_val
                    vl += loss_val.item() * img.size(0)
            
            val_loss = vl / len(vdl.dataset)
            
            # 計算 mIOU
            val_miou = compute_miou(student_model, vdl, device, thresh=configs["thresh"])
        else:
            val_loss = tr_loss
            val_miou = 0.0
        
        # 更新最佳指標
        if val_loss < best_val_loss:
            best_val_loss = val_loss
        if val_miou > best_val_miou:
            best_val_miou = val_miou
        
        # 記錄到 CSV
        logger.log(epoch, tr_loss, val_loss, val_miou)
        
        # 打印進度
        print(f'Epoch {epoch}/{configs["epochs"]} - '
              f'train_loss {tr_loss:.4f} (labeled: {tr_labeled_loss:.4f}, unlabeled: {tr_unlabeled_loss:.4f}) - '
              f'val_loss {val_loss:.4f} - val_miou {val_miou:.6f}')
        
        # 保存模型權重
        weight_filename = f"epoch_{epoch:03d}_val{val_loss:.6f}_miou{val_miou:.6f}.pth"
        weight_path = model_save_dir / weight_filename
        torch.save(student_model.state_dict(), weight_path)
        print(f"  💾 權重已保存: {weight_filename}")
        
        # 保存 last.pth
        last_pth_path = model_save_dir / "last.pth"
        last_checkpoint = {
            'epoch': epoch,
            'model_state_dict': student_model.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
            'train_loss': tr_loss,
            'val_loss': val_loss,
            'val_miou': val_miou,
            'best_val_loss': best_val_loss,
            'best_val_miou': best_val_miou,
            'configs': configs,
        }
        torch.save(last_checkpoint, last_pth_path)
        print(f"  💾 last.pth 已更新: {last_pth_path}")
    
    print(f"\n訓練完成！")
    print(f"最佳 val_loss: {best_val_loss:.6f}")
    print(f"最佳 val_miou: {best_val_miou:.6f}")
    
    # 繪製訓練曲線
    print(f"\n📊 繪製訓練曲線...")
    logger.plot_training_curves()
    
    # 顯示最佳指標
    best_epoch, best_tr_loss, best_vl_loss, best_miou = logger.get_best_metrics()
    print(f"\n📊 最佳指標:")
    print(f"  - Epoch: {best_epoch}")
    print(f"  - Train Loss: {best_tr_loss:.6f}")
    print(f"  - Val Loss: {best_vl_loss:.6f}")
    print(f"  - Val mIOU: {best_miou:.6f}")
    print(f"\n📁 訓練日誌 CSV: {csv_path}")
    print(f"📁 模型保存目錄: {configs['model_save_dir']}")


if __name__ == "__main__":
    main()

