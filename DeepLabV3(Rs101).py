"""
DeepLabV3(101) 訓練腳本 - 使用 ResNet101 backbone
從 ResNet50 訓練的權重載入 conv1, layer1, layer2 等兼容層，然後繼續訓練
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
class FoamSemDataset(Dataset):
    """
    Loads grayscale SEM images and binary masks (0 background, 1 pore).
    支持保持長寬比，中心放置，zero padding。
    """
    def __init__(self, root: str, img_size: tuple = (512, 512), augment: bool=False, dataset_id: int = 0):
        """
        Args:
            root: 數據集根目錄
            img_size: (H, W) 目標尺寸，支持長方形
            augment: 是否使用augmentation
            dataset_id: 數據集ID (0=dataset, 1=exdataset)，用於loss weighting
        """
        self.root = Path(root)
        self.img_dir = self.root / "images"
        self.mask_dir = self.root / "masks"

        assert self.img_dir.is_dir() and self.mask_dir.is_dir(), f"Expect data_dir/images & data_dir/masks. Found: {self.img_dir} and {self.mask_dir}"
        
        # 獲取所有圖片文件名（支持PNG和TIF）
        all_names = sorted([p.name for p in self.img_dir.iterdir() if p.is_file() and p.suffix.lower() in ['.png', '.tif', '.tiff']])
        
        # 過濾：檢查每個 image 是否有對應的 mask，且尺寸一致
        self.names = []
        skipped_no_mask = 0
        skipped_size_mismatch = 0
        
        for name in all_names:
            # 檢查 mask 是否存在
            mask_path = self.mask_dir / name
            if not mask_path.exists():
                # 嘗試轉換前綴（img_ <-> mask_）
                if name.startswith("img_"):
                    mask_name = name.replace("img_", "mask_", 1)
                    mask_path = self.mask_dir / mask_name
                elif name.startswith("mask_"):
                    mask_name = name.replace("mask_", "img_", 1)
                    mask_path = self.mask_dir / mask_name
            
            if not mask_path.exists():
                skipped_no_mask += 1
                continue
            
            # 檢查尺寸是否一致
            try:
                img = Image.open(self.img_dir / name)
                mask = Image.open(mask_path)
                
                if img.size != mask.size:
                    skipped_size_mismatch += 1
                    continue
                
                # 通過檢查，加入列表
                self.names.append(name)
            except Exception as e:
                # 如果無法讀取，跳過
                skipped_no_mask += 1
                continue
        
        if skipped_no_mask > 0 or skipped_size_mismatch > 0:
            print(f"   ⚠️  跳過 {skipped_no_mask} 個缺少 mask 的文件")
            print(f"   ⚠️  跳過 {skipped_size_mismatch} 個尺寸不一致的文件")
        
        self.img_size = img_size
        self.augment = augment
        self.dataset_id = dataset_id

        # ----------- Strong augmentations -----------
        self.train_transform = A.Compose([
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
                size=img_size,
                scale=(0.7, 1.0),
                ratio=(0.9, 1.1),
                p=0.6
            ),

            A.GaussianBlur(p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),

        ], additional_targets={"mask": "mask"})
        # --------------------------------------------

    def __len__(self):
        return len(self.names)

    def _letterbox_padding(self, arr_hw: np.ndarray, target_h: int, target_w: int, is_mask: bool = False):
        """保持長寬比，中心放置，zero padding"""
        H, W = arr_hw.shape[:2]
        scale = min(target_h / float(H), target_w / float(W))
        new_h = max(1, int(round(H * scale)))
        new_w = max(1, int(round(W * scale)))
        
        resample = Image.NEAREST if is_mask else Image.BILINEAR
        resized = np.array(Image.fromarray(arr_hw).resize((new_w, new_h), resample=resample))
        
        if arr_hw.ndim == 2:
            canvas = np.zeros((target_h, target_w), dtype=resized.dtype)
        else:
            canvas = np.zeros((target_h, target_w, arr_hw.shape[2]), dtype=resized.dtype)
        
        pad_top = (target_h - new_h) // 2
        pad_left = (target_w - new_w) // 2
        canvas[pad_top:pad_top+new_h, pad_left:pad_left+new_w] = resized
        
        meta = (H, W, new_h, new_w, pad_top, pad_left, target_h, target_w)
        return canvas, meta

    def __getitem__(self, idx):
        name = self.names[idx]
        img = Image.open(self.img_dir / name).convert("L")
        
        # 嘗試找到對應的 mask
        mask_path = self.mask_dir / name
        if not mask_path.exists():
            # 嘗試轉換前綴
            if name.startswith("img_"):
                mask_name = name.replace("img_", "mask_", 1)
                mask_path = self.mask_dir / mask_name
            elif name.startswith("mask_"):
                mask_name = name.replace("mask_", "img_", 1)
                mask_path = self.mask_dir / mask_name
        
        if not mask_path.exists():
            raise FileNotFoundError(f"找不到對應的mask文件: {name} (嘗試了 {self.mask_dir / name} 和 {mask_path})")
        
        mask = Image.open(mask_path).convert("L")

        img = np.array(img, dtype=np.uint8)
        mask = (np.array(mask, dtype=np.uint8) > 127).astype(np.uint8)

        # 確保 image 和 mask 尺寸一致（在初始化時已檢查，這裡再次確認）
        if img.shape[:2] != mask.shape[:2]:
            raise ValueError(f"Image and mask size mismatch for {name}: img={img.shape[:2]}, mask={mask.shape[:2]}")

        # Augmentation（在resize之前進行，保持原始尺寸）
        if self.augment:
            augmented = self.train_transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]
            
            # Augmentation 後再次確認尺寸一致
            if img.shape[:2] != mask.shape[:2]:
                raise ValueError(f"Image and mask size mismatch after augmentation for {name}: img={img.shape[:2]}, mask={mask.shape[:2]}")

        # 保持長寬比，中心放置，zero padding
        target_h, target_w = self.img_size
        img_padded, _ = self._letterbox_padding(img, target_h, target_w, is_mask=False)
        mask_padded, _ = self._letterbox_padding(mask, target_h, target_w, is_mask=True)

        # 轉換為tensor並標準化
        # 步驟1: 歸一化到 [0, 1]
        img_t = torch.from_numpy(img_padded).float().div_(255.0).unsqueeze(0)  # [1, H, W]
        
        # 步驟2: 標準化（使用 ImageNet 統計值，單通道）
        # ImageNet RGB: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        # 單通道使用平均值
        mean = 0.485  # ImageNet mean（單通道使用平均值）
        std = 0.229   # ImageNet std（單通道使用平均值）
        img_t = (img_t - mean) / std
        
        mask_t = torch.from_numpy(mask_padded).float().unsqueeze(0)  # [1, H, W]
        dataset_id_t = torch.tensor(self.dataset_id, dtype=torch.long)
        
        # 返回 (img, mask, name, dataset_id)
        return img_t, mask_t, name, dataset_id_t


class CombinedDataset(Dataset):
    """
    合併兩個數據集並shuffle
    """
    def __init__(self, dataset1: FoamSemDataset, dataset2: FoamSemDataset, shuffle: bool = True, seed: int = 2025):
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        self.total_len = len(dataset1) + len(dataset2)
        
        # 創建索引映射 (dataset_id, idx_in_dataset)
        self.indices = []
        for i in range(len(dataset1)):
            self.indices.append((0, i))
        for i in range(len(dataset2)):
            self.indices.append((1, i))
        
        # Shuffle
        if shuffle:
            random.seed(seed)
            random.shuffle(self.indices)
    
    def __len__(self):
        return self.total_len
    
    def __getitem__(self, idx):
        dataset_id, inner_idx = self.indices[idx]
        if dataset_id == 0:
            return self.dataset1[inner_idx]
        else:
            return self.dataset2[inner_idx]

# ----------------------------
# Metrics / Losses
# ----------------------------
def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float=1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    num = 2.0 * (probs * targets).sum(dim=(2,3)) + eps
    den = (probs**2).sum(dim=(2,3)) + (targets**2).sum(dim=(2,3)) + eps
    dice = 1.0 - (num / den)
    return dice.mean()


def weighted_bce_loss(logits: torch.Tensor, targets: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    """
    加權BCE Loss，根據dataset來源調整權重
    
    Args:
        logits: 模型輸出
        targets: 真實標籤
        pos_weight: 正樣本權重 (batch_size, 1, 1, 1) 或 scalar
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    # pos_weight > 1 時，增加前景（1）的權重
    weights = torch.where(targets > 0.5, pos_weight, torch.ones_like(pos_weight))
    weighted_bce = (bce * weights).mean()
    return weighted_bce


def load_partial_weights_from_resnet50(model_resnet101, checkpoint_path, device):
    """
    從 ResNet50 訓練的 checkpoint 載入兼容的層權重到 ResNet101 模型
    
    ResNet50 和 ResNet101 的結構：
    - ResNet50: [3, 4, 6, 3] blocks
    - ResNet101: [3, 4, 23, 3] blocks
    
    兼容的層（可以共享權重）：
    - conv1, bn1
    - layer1 (3 blocks)
    - layer2 (4 blocks)
    
    不兼容的層（不能載入）：
    - layer3 (ResNet50: 6 blocks, ResNet101: 23 blocks)
    - layer4 (ResNet50: 3 blocks, ResNet101: 3 blocks，但結構可能不同)
    - classifier (輸出層)
    
    Args:
        model_resnet101: ResNet101 模型實例
        checkpoint_path: ResNet50 checkpoint 路徑
        device: 設備
    """
    print(f"\n📥 從 ResNet50 checkpoint 載入兼容層權重: {checkpoint_path}")
    
    # 載入 checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # 提取 state_dict
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            pretrained_state_dict = checkpoint['model_state_dict']
        elif 'model' in checkpoint:
            pretrained_state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            pretrained_state_dict = checkpoint['state_dict']
        else:
            # 整個 checkpoint 就是 state_dict
            pretrained_state_dict = checkpoint
    else:
        pretrained_state_dict = checkpoint
    
    # 獲取當前模型的 state_dict
    model_state_dict = model_resnet101.state_dict()
    
    # 定義兼容的層前綴（ResNet50 和 ResNet101 共享的部分）
    compatible_prefixes = [
        'deeplab.backbone.conv1',
        'deeplab.backbone.bn1',
        'deeplab.backbone.layer1',
        'deeplab.backbone.layer2',
    ]
    
    # 載入兼容的層
    loaded_keys = []
    skipped_keys = []
    shape_mismatch_keys = []
    
    for key in model_state_dict.keys():
        # 檢查是否為兼容的層
        is_compatible = any(key.startswith(prefix) for prefix in compatible_prefixes)
        
        if is_compatible:
            # 檢查 pretrained_state_dict 中是否有對應的 key
            if key in pretrained_state_dict:
                pretrained_weight = pretrained_state_dict[key]
                model_weight = model_state_dict[key]
                
                # 檢查形狀是否匹配
                if pretrained_weight.shape == model_weight.shape:
                    model_state_dict[key] = pretrained_weight
                    loaded_keys.append(key)
                else:
                    shape_mismatch_keys.append(f"{key} (pretrained: {pretrained_weight.shape}, model: {model_weight.shape})")
            else:
                skipped_keys.append(f"{key} (not found in checkpoint)")
        else:
            # 不兼容的層，跳過（使用隨機初始化）
            skipped_keys.append(f"{key} (incompatible layer)")
    
    # 更新模型權重
    model_resnet101.load_state_dict(model_state_dict, strict=False)
    
    # 打印載入結果
    print(f"   ✅ 成功載入 {len(loaded_keys)} 個兼容層:")
    for key in loaded_keys[:10]:  # 只顯示前10個
        print(f"      - {key}")
    if len(loaded_keys) > 10:
        print(f"      ... 還有 {len(loaded_keys) - 10} 個層")
    
    if shape_mismatch_keys:
        print(f"\n   ⚠️  形狀不匹配的層 ({len(shape_mismatch_keys)} 個):")
        for key in shape_mismatch_keys[:5]:
            print(f"      - {key}")
        if len(shape_mismatch_keys) > 5:
            print(f"      ... 還有 {len(shape_mismatch_keys) - 5} 個層")
    
    if skipped_keys:
        print(f"\n   ℹ️  跳過的層 ({len(skipped_keys)} 個，將使用隨機初始化):")
        for key in skipped_keys[:10]:
            print(f"      - {key}")
        if len(skipped_keys) > 10:
            print(f"      ... 還有 {len(skipped_keys) - 10} 個層")
    
    print(f"\n   📊 載入統計:")
    print(f"      - 成功載入: {len(loaded_keys)} 層")
    print(f"      - 形狀不匹配: {len(shape_mismatch_keys)} 層")
    print(f"      - 跳過: {len(skipped_keys)} 層")
    
    return len(loaded_keys)


def main():
    """主訓練函數"""
    # 配置參數
    configs = {
        "model_save_dir": "./models_resnet101",  # 模型保存目錄
        "img_size": (512, 640),  # (H, W) 長方形輸入
        "base_ch": 32,
        "epochs": 20,
        "batch_size": 4,
        "lr": 1e-4,
        "val_split": 0.2,
        "thresh": 0.5,  # 用於 mIOU 計算和二值化
        "seed": 42,
        "val_loss_thre": 0.35,
        "val_mIOU_thre": 0.65,
        # Loss weights for different datasets
        "loss_weights": {
            0: 0.39,   # dataset (前景比例高，降低前景權重)
            1: 10.09   # exdataset (前景比例低，提高前景權重)
        },
        # 新增：ResNet50 預訓練權重路徑（用於載入兼容層）
        "pretrained_weight_path": None,  # 例如: "./models/model_epoch56_val0.184925(0.78381).pth"
    }

    # 設定數據集路徑（本地環境）
    base_dir = Path(__file__).parent
    dataset_dir = base_dir / "ML_DL_final_utils_data" / "datasets"  # PNG格式
    exdataset_dir = base_dir / "ML_DL_final_utils_data" / "exdataset"  # TIF格式
    
    print("=" * 60)
    print("DeepLabV3(101) 訓練腳本 - 使用 ResNet101 backbone")
    print("=" * 60)
    print(f"📁 數據集路徑 1 (PNG): {dataset_dir}")
    print(f"📁 數據集路徑 2 (TIF): {exdataset_dir}")
    print(f"📁 模型保存目錄: {configs['model_save_dir']}")
    print(f"📐 輸入尺寸: {configs['img_size']} (H, W)")
    
    # 檢查數據集是否存在
    if not dataset_dir.exists():
        raise FileNotFoundError(f"數據集目錄不存在: {dataset_dir}")
    if not exdataset_dir.exists():
        raise FileNotFoundError(f"擴展數據集目錄不存在: {exdataset_dir}")
    
    # 設定隨機種子
    set_seed(configs["seed"])
    
    # 檢查 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  使用設備: {device}")
    if torch.cuda.is_available():
        print(f"   GPU 名稱: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA 版本: {torch.version.cuda}")
    
    # 創建輸出目錄（用於保存 CSV 和圖表）
    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化訓練日誌記錄器
    csv_path = out_dir / "training_log_resnet101.csv"
    logger = TrainingLogger(str(csv_path), configs["model_save_dir"])
    
    # 載入兩個數據集
    print(f"\n📥 載入數據集...")
    ds1 = FoamSemDataset(str(dataset_dir), img_size=configs["img_size"], augment=True, dataset_id=0)
    ds2 = FoamSemDataset(str(exdataset_dir), img_size=configs["img_size"], augment=True, dataset_id=1)
    print(f"   Dataset 1 (PNG): {len(ds1)} 張圖片")
    print(f"   Dataset 2 (TIF): {len(ds2)} 張圖片")
    
    # 合併並shuffle
    combined_ds = CombinedDataset(ds1, ds2, shuffle=True, seed=configs["seed"])
    print(f"   合併後總共: {len(combined_ds)} 張圖片")
    
    # 分割訓練集和驗證集
    if configs["val_split"] > 0:
        n_total = len(combined_ds)
        n_val = max(1, int(round(n_total * configs["val_split"])))
        n_train = n_total - n_val
        train_ds, val_ds = random_split(combined_ds, [n_train, n_val], generator=torch.Generator().manual_seed(configs["seed"]))
        print(f"   訓練集: {n_train} 張, 驗證集: {n_val} 張")
    else:
        train_ds, val_ds = combined_ds, None
    
    # 創建 DataLoader
    dl = DataLoader(train_ds, batch_size=configs["batch_size"], shuffle=True, pin_memory=True)
    vdl = DataLoader(val_ds, batch_size=1, shuffle=False) if val_ds else None
    
    # 創建模型（使用 ResNet101 backbone）
    print(f"\n🏗️  創建模型 (ResNet101 backbone)...")
    model = DeepLabV3(in_ch=1, out_ch=1, backbone='resnet101', pretrained=False).to(device)
    
    # 如果指定了 ResNet50 預訓練權重路徑，載入兼容的層
    if configs["pretrained_weight_path"] is not None:
        pretrained_path = Path(configs["pretrained_weight_path"])
        if not pretrained_path.is_absolute():
            pretrained_path = base_dir / pretrained_path
        
        if pretrained_path.exists():
            load_partial_weights_from_resnet50(model, pretrained_path, device)
        else:
            print(f"⚠️  警告: 預訓練權重文件不存在: {pretrained_path}，將使用隨機初始化")
    else:
        print("ℹ️  未指定 pretrained_weight_path，將使用隨機初始化")
    
    opt = torch.optim.AdamW(model.parameters(), lr=configs["lr"], weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    
    # 訓練循環
    print(f"\n🚀 開始訓練...")
    print(f"   Loss weights - Dataset 0: {configs['loss_weights'][0]}, Dataset 1: {configs['loss_weights'][1]}")
    best_val_loss = float("inf")
    best_val_miou = 0.0
    
    for epoch in range(1, configs["epochs"]+1):
        # 訓練階段
        model.train()
        running = 0.0
        pbar = tqdm(dl, desc=f'Epoch {epoch}/{configs["epochs"]}')
        for batch in pbar:
            img, msk, names, dataset_ids = batch
            img = img.to(device, non_blocking=True)
            msk = msk.to(device, non_blocking=True)
            dataset_ids = dataset_ids.to(device)  # (batch_size,)
            
            logits = model(img)
            
            # 根據dataset來源計算加權loss
            batch_loss = 0.0
            for i in range(img.size(0)):
                dataset_id = dataset_ids[i].item()
                pos_weight = configs["loss_weights"][dataset_id]
                
                # 為每個樣本計算loss
                logit_i = logits[i:i+1]  # (1, C, H, W)
                msk_i = msk[i:i+1]  # (1, C, H, W)
                
                # Weighted BCE
                pos_weight_tensor = torch.tensor(pos_weight, device=device).view(1, 1, 1, 1)
                bce_i = weighted_bce_loss(logit_i, msk_i, pos_weight_tensor)
                
                # Dice loss
                dice_i = dice_loss(logit_i, msk_i)
                
                # 組合loss
                loss_i = 0.5 * bce_i + 0.5 * dice_i
                batch_loss += loss_i
            
            loss = batch_loss / img.size(0)
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            running += loss.item() * img.size(0)
        
        tr_loss = running / len(dl.dataset)
        
        # 驗證階段
        if vdl:
            model.eval()
            vl = 0.0
            miou_sum = 0.0
            with torch.no_grad():
                for img, msk, names, dataset_ids in vdl:
                    img = img.to(device)
                    msk = msk.to(device)
                    logits = model(img)
                    
                    # Loss
                    dataset_id = dataset_ids[0].item()
                    pos_weight = configs["loss_weights"][dataset_id]
                    pos_weight_tensor = torch.tensor(pos_weight, device=device).view(1, 1, 1, 1)
                    bce_val = weighted_bce_loss(logits, msk, pos_weight_tensor)
                    dice_val = dice_loss(logits, msk)
                    loss_val = 0.5 * bce_val + 0.5 * dice_val
                    vl += loss_val.item()
                    
                    # mIOU
                    miou = compute_miou(logits, msk, thresh=configs["thresh"])
                    miou_sum += miou
            
            val_loss = vl / len(vdl)
            val_miou = miou_sum / len(vdl)
        else:
            val_loss = tr_loss
            val_miou = 0.0
        
        # 記錄日誌
        logger.log(epoch, tr_loss, val_loss, val_miou, opt.param_groups[0]['lr'])
        
        # 打印進度
        if epoch % 1 == 0:
            print(f'Epoch {epoch}/{configs["epochs"]} - train_loss {tr_loss:.4f} - val_loss {val_loss:.4f} - val_miou {val_miou:.4f}')
        
        # 保存最佳模型
        if val_loss < best_val_loss and val_loss < configs["val_loss_thre"] and val_miou > configs["val_mIOU_thre"]:
            best_val_loss = val_loss
            best_val_miou = val_miou
            model_save_path = Path(configs["model_save_dir"]) / f"model_epoch{epoch}_val{val_loss:.6f}({val_miou:.5f}).pth"
            model_save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "val_miou": val_miou,
                "configs": configs
            }, model_save_path)
            print(f"  💾 保存最佳模型: {model_save_path.name}")
    
    print(f"\n✅ 訓練完成！")
    print(f"   最佳 val_loss: {best_val_loss:.4f}")
    print(f"   最佳 val_miou: {best_val_miou:.4f}")
    logger.close()


if __name__ == "__main__":
    main()

