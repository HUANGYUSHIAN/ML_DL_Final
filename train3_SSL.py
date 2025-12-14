"""
DeepLabV3 Semi-Supervised Learning (SSL) 訓練腳本
比照 DeepLabV3_best(0_74774).ipynb 的 FoamSemDataset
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
from torch.utils.data import DataLoader, random_split, Dataset, ConcatDataset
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
    比照 DeepLabV3_best(0_74774).ipynb 的版本：
    - 使用 RandomResizedCrop
    - 不用標準化（只有 div_(255.0)）
    - 不用 padding（直接 resize 到 img_size x img_size）
    """
    def __init__(self, root: str, img_size: int = 512, augment: bool=False, dataset_id: int = 0):
        """
        Args:
            root: 數據集根目錄
            img_size: 目標尺寸（正方形）
            augment: 是否使用augmentation
            dataset_id: 數據集ID (0=正確label, 1=pseudo label)，用於loss weighting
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
            print(f"   ✅ 保留 {len(self.names)} 個有效文件")
        
        self.img_size = img_size
        self.augment = augment
        self.dataset_id = dataset_id  # 記錄數據集來源

        # ----------- Strong augmentations -----------
        # 比照 DeepLabV3_best(0_74774).ipynb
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
                size=(img_size, img_size),
                scale=(0.7, 1.0),
                ratio=(0.9, 1.1),
                p=0.6
            ),

            A.GaussianBlur(p=0.3),
            A.GaussNoise(var_limit=(0, 10), p=0.3),

        ], additional_targets={"mask": "mask"})
        # --------------------------------------------

    def __len__(self): 
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        
        # 載入圖片（支持PNG和TIF）
        img = Image.open(self.img_dir / name).convert("L")
        
        # 嘗試載入mask，如果文件名不同則嘗試轉換
        mask_path = self.mask_dir / name
        if not mask_path.exists():
            # 嘗試將 img_ 替換為 mask_（用於 exdataset）
            if name.startswith("img_"):
                mask_name = name.replace("img_", "mask_", 1)
                mask_path = self.mask_dir / mask_name
            # 或者嘗試將 mask_ 替換為 img_（反向情況）
            elif name.startswith("mask_"):
                mask_name = name.replace("mask_", "img_", 1)
                mask_path = self.mask_dir / mask_name
        
        if not mask_path.exists():
            raise FileNotFoundError(f"找不到對應的mask文件: {name} (嘗試了 {self.mask_dir / name} 和 {mask_path})")
        
        mask = Image.open(mask_path).convert("L")

        img = np.array(img, dtype=np.uint8)
        mask = (np.array(mask, dtype=np.uint8) > 127).astype(np.uint8)

        # 在 augmentation 之前，先確保 image 和 mask 尺寸一致
        # 這樣可以避免 albumentations 的尺寸檢查錯誤
        # 先統一 resize 到目標尺寸，確保 image 和 mask 尺寸一致
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[:2] != (self.img_size, self.img_size):
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        # augmentation
        if self.augment:
            augmented = self.train_transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]

        # augmentation 後再次確保尺寸正確（某些 augmentation 可能改變尺寸）
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[:2] != (self.img_size, self.img_size):
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        # 轉換為tensor，只歸一化到 [0, 1]，不使用標準化
        img_t = torch.from_numpy(img).float().div_(255.0).unsqueeze(0)
        mask_t = torch.from_numpy(mask).float().unsqueeze(0)
        dataset_id_t = torch.tensor(self.dataset_id, dtype=torch.long)
        
        # 返回 (img, mask, name, dataset_id)
        return img_t, mask_t, name, dataset_id_t


class CombinedDataset(Dataset):
    """
    合併兩個數據集並shuffle
    用於 SSL：合併正確 label 和 pseudo label 數據集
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


def main():
    """主訓練函數 - Semi-Supervised Learning"""
    # 配置參數
    configs = {
        "model_save_dir": "./models_ssl",  # 模型保存目錄
        "pretrained_weight": "./train0/model_epoch56_val0.184925(0.78381).pth",  # 預訓練權重（僅權重文件）
        # 恢復訓練選項：
        # - None: 從 pretrained_weight 載入權重（僅權重）
        # - "last.pth": 從 last.pth 恢復完整訓練狀態（包含 optimizer、scheduler 等）
        # - 其他路徑: 從指定路徑恢復（僅權重）
        "resume_from": "last.pth",# None 或 "last.pth" 或權重文件路徑
        "img_size": 720,  # 比照 DeepLabV3_best(0_74774).ipynb
        "base_ch": 32,
        "epochs": 4,  # SSL 通常需要更多 epoch
        "batch_size": 8,
        "lr": 5e-5,  # 較小的學習率（fine-tuning）
        "weight_decay": 1e-4,
        "val_split": 0.2,
        "thresh": 0.5,  # 用於 mIOU 計算和二值化
        "seed": 42,
        "val_loss_thre": 0.25,
        "val_mIOU_thre": 0.75,
        # Loss weights for different datasets
        # dataset 0 (正確label): 88張圖片, 前景比例 0.719574, W_1 = 0.39
        # dataset 1 (pseudo label): 213張圖片, 前景比例 0.462773, W_1 = 1.16
        "loss_weights": {
            0: 0.39,   # 正確 label (前景比例高，降低前景權重)
            1: 1.16    # pseudo label (前景比例中等，權重適中)
        },
        # 平衡權重：考慮正確 label (88) vs pseudo label (213) 的數量差異
        # 可以通過 sample weighting 或 loss weighting 來平衡
        "label_balance_weight": 1.0,  # 正確 label 的權重
        "pseudo_balance_weight": 88.0 / 213.0,  # pseudo label 的權重（約 0.413）
        # LR Scheduler
        "use_scheduler": True,
        "scheduler_type": "cosine",  # "cosine" 或 "step"
        "scheduler_step_size": 2,  # 用於 step scheduler
        "scheduler_gamma": 0.5,  # 用於 step scheduler
        "scheduler_T_max": 20,  # 用於 cosine scheduler
        # 測試模式：使用 random 數據模擬訓練（用於測試保存/載入功能）
        "test_mode": False,  # 設為 True 時使用 random 數據快速測試
    }

    # 設定數據集路徑（本地環境）
    base_dir = Path(__file__).parent
    dataset_dir = base_dir / "ML_DL_final_utils_data" / "datasets"  # 正確 label (88張)
    unlabel_dir = base_dir / "ML_DL_final_utils_data" / "unlabel_images"  # Pseudo label (213張)
    
    print("=" * 60)
    print("DeepLabV3 Semi-Supervised Learning (SSL) 訓練腳本")
    print("=" * 60)
    print(f"📁 正確 Label 數據集: {dataset_dir}")
    print(f"📁 Pseudo Label 數據集: {unlabel_dir}")
    print(f"📁 預訓練權重: {configs['pretrained_weight']}")
    print(f"📁 模型保存目錄: {configs['model_save_dir']}")
    print(f"📐 輸入尺寸: {configs['img_size']} x {configs['img_size']}")
    
    # 檢查數據集是否存在
    if not dataset_dir.exists():
        raise FileNotFoundError(f"數據集目錄不存在: {dataset_dir}")
    if not unlabel_dir.exists():
        raise FileNotFoundError(f"Pseudo label 數據集目錄不存在: {unlabel_dir}")
    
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
    
    # 創建輸出目錄（用於保存 CSV 和圖表）
    out_dir = base_dir / "outputs_ssl"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化訓練日誌記錄器
    csv_path = out_dir / "training_log_ssl.csv"
    logger = TrainingLogger(str(csv_path), configs["model_save_dir"])
    
    # 測試模式：直接生成隨機權重測試保存/載入功能（不進行實際訓練）
    if configs["test_mode"]:
        print(f"\n🧪 測試模式：直接生成隨機權重測試保存/載入功能")
        print(f"   ⚠️  假設訓練沒問題，僅測試保存/載入邏輯")
        
        # 跳過數據集載入，直接進入測試流程
        train_ds = None
        val_ds = None
    else:
        # 正常模式：載入真實數據集
        print(f"\n📥 載入數據集...")
        ds_labeled = FoamSemDataset(str(dataset_dir), img_size=configs["img_size"], augment=True, dataset_id=0)
        ds_pseudo = FoamSemDataset(str(unlabel_dir), img_size=configs["img_size"], augment=True, dataset_id=1)
        print(f"   正確 Label: {len(ds_labeled)} 張圖片")
        print(f"   Pseudo Label: {len(ds_pseudo)} 張圖片")
        
        # 合併並shuffle
        combined_ds = CombinedDataset(ds_labeled, ds_pseudo, shuffle=True, seed=configs["seed"])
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
    
    # 創建 DataLoader（測試模式下跳過）
    if configs["test_mode"]:
        dl = None
        vdl = None
    else:
        # 驗證時使用 batch_size >= 2 以避免 BatchNorm 錯誤（batch_size=1 時 BatchNorm 在訓練模式下會報錯）
        val_batch_size = max(2, configs["batch_size"]) if val_ds else None
        dl = DataLoader(train_ds, batch_size=configs["batch_size"], shuffle=True, pin_memory=True)
        vdl = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False) if val_ds else None
    
    # 創建模型
    print(f"\n🏗️  創建模型...")
    model = DeepLabV3(in_ch=1, out_ch=1, backbone='resnet50', pretrained=False).to(device)
    
    # 決定從哪裡載入權重
    start_epoch = 0
    resume_from_last = False
    
    if configs["resume_from"] == "last.pth":
        # 從 last.pth 恢復完整訓練狀態
        last_pth_path = Path(configs["model_save_dir"]) / "last.pth"
        if last_pth_path.exists():
            print(f"📥 從 last.pth 恢復訓練狀態: {last_pth_path}")
            resume_from_last = True
            checkpoint_path = last_pth_path
        else:
            print(f"⚠️  last.pth 不存在，改為從 pretrained_weight 載入")
            checkpoint_path = Path(configs["pretrained_weight"])
    elif configs["resume_from"] is not None:
        # 從指定路徑載入（僅權重）
        checkpoint_path = Path(configs["resume_from"])
        print(f"📥 從指定路徑載入權重: {checkpoint_path}")
    else:
        # 從 pretrained_weight 載入（僅權重）
        checkpoint_path = Path(configs["pretrained_weight"])
        print(f"📥 載入預訓練權重: {checkpoint_path}")
    
    # 載入權重
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # 處理不同的 checkpoint 格式
    # 注意：權重檔案只適用於 predict 的最簡 model 權重，而非完整的 checkpoint
    state_dict = None
    if isinstance(checkpoint, dict):
        all_keys = list(checkpoint.keys())
        print(f"   📋 Checkpoint 中的 key: {all_keys}")
        
        # 優先檢查 'model_state_dict'（train_helper.py 保存的格式）
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print(f"   ✅ 使用 'model_state_dict' key（標準格式）")
        # 其次檢查 'state_dict'
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print(f"   ✅ 使用 'state_dict' key")
        # 然後檢查 'model'（可能是 state_dict 或其他格式）
        elif 'model' in checkpoint:
            model_data = checkpoint['model']
            # 檢查 'model' 的內容類型
            if isinstance(model_data, dict):
                # 檢查是否是 state_dict 格式（key 中包含模型層的名稱）
                sample_keys = list(model_data.keys())[:3] if model_data else []
                # 如果 key 中包含模型相關字串，可能是 state_dict
                if any('deeplab' in str(k).lower() or 'backbone' in str(k).lower() or 'conv' in str(k).lower() or 'bn' in str(k).lower() or 'layer' in str(k).lower() for k in sample_keys):
                    state_dict = model_data
                    print(f"   ✅ 使用 'model' key (state_dict 格式)")
                else:
                    # 'model' 的內容不是 state_dict，可能是其他格式
                    print(f"   ⚠️  'model' key 的內容不是 state_dict 格式")
                    print(f"   ⚠️  'model' key 的內容類型: {type(model_data)}")
                    print(f"   ⚠️  'model' key 的內容 key 範例: {sample_keys}")
                    raise ValueError(f"'model' key 的內容不是有效的 state_dict。請檢查權重文件格式。")
            elif hasattr(model_data, 'state_dict'):
                # 如果是模型對象，提取 state_dict
                state_dict = model_data.state_dict()
                print(f"   ✅ 使用 'model' key (模型對象，已提取 state_dict)")
            else:
                # 無法識別的格式
                print(f"   ⚠️  'model' key 的內容類型: {type(model_data)}")
                raise ValueError(f"無法識別 'model' key 的內容格式: {type(model_data)}")
        else:
            # 檢查是否所有 key 都是模型權重（直接的 state_dict）
            # 如果 key 中包含 'deeplab' 或 'backbone' 等模型相關字串，可能是直接的 state_dict
            if any('deeplab' in str(k).lower() or 'backbone' in str(k).lower() or 'conv' in str(k).lower() for k in all_keys):
                state_dict = checkpoint
                print(f"   ✅ 檢測到直接的 state_dict（無包裝）")
            else:
                # 顯示所有可用的 key，幫助調試
                print(f"   ❌ 無法找到模型權重")
                print(f"   ⚠️  Checkpoint 包含的 key: {all_keys}")
                print(f"   💡 提示：權重文件應該包含 'model_state_dict' 或 'state_dict' 或 'model' key")
                raise ValueError(f"無法找到模型權重。Checkpoint 包含的 key: {all_keys}")
    else:
        # 如果不是 dict，可能是直接的 state_dict（最簡格式）
        state_dict = checkpoint
        print(f"   ✅ 使用直接的 state_dict（最簡格式，無包裝）")
    
    # 檢查 state_dict 和模型的 key
    if state_dict is not None:
        state_dict_keys = set(state_dict.keys())
        model_keys = set(model.state_dict().keys())
        
        print(f"   📋 權重文件中的 key 數量: {len(state_dict_keys)}")
        print(f"   📋 模型期望的 key 數量: {len(model_keys)}")
        
        # 顯示前幾個 key 作為範例
        sample_state_keys = list(state_dict_keys)[:3]
        sample_model_keys = list(model_keys)[:3]
        print(f"   📋 權重 key 範例: {sample_state_keys}")
        print(f"   📋 模型 key 範例: {sample_model_keys}")
        
        # 如果 key 數量差異很大，可能是格式問題
        if len(state_dict_keys) < 10:
            print(f"   ⚠️  警告：權重文件中的 key 數量過少，可能不是模型權重")
            print(f"   ⚠️  請檢查 checkpoint 格式，可能需要使用不同的 key 名稱")
        
        # 檢查是否有 key 名稱不匹配（例如缺少前綴）
        if state_dict_keys != model_keys:
            # 檢查是否需要移除或添加前綴
            state_dict_sample = list(state_dict_keys)[0] if state_dict_keys else ""
            model_sample = list(model_keys)[0] if model_keys else ""
            
            # 如果權重中的 key 有 'deeplab.' 前綴，但模型沒有（或相反）
            if 'deeplab.' in state_dict_sample and 'deeplab.' not in model_sample:
                print(f"   🔍 檢測到前綴不匹配，嘗試移除 'deeplab.' 前綴...")
                new_state_dict = {k.replace('deeplab.', '', 1) if k.startswith('deeplab.') else k: v 
                                 for k, v in state_dict.items()}
                state_dict = new_state_dict
            elif 'deeplab.' not in state_dict_sample and 'deeplab.' in model_sample:
                print(f"   🔍 檢測到前綴不匹配，嘗試添加 'deeplab.' 前綴...")
                new_state_dict = {'deeplab.' + k: v for k, v in state_dict.items()}
                state_dict = new_state_dict
        
        # 嘗試載入權重
        try:
            model.load_state_dict(state_dict, strict=True)
            print(f"   ✅ 權重載入完成（strict mode）")
        except RuntimeError as e:
            print(f"   ⚠️  Strict mode 載入失敗，嘗試非 strict mode...")
            try:
                # 非 strict mode：只載入匹配的 key
                missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
                if missing_keys:
                    print(f"   ⚠️  缺少的 key（{len(missing_keys)} 個）: {missing_keys[:10]}...")
                    print(f"   ⚠️  這意味著部分層的權重未載入，模型將使用隨機初始化")
                if unexpected_keys:
                    print(f"   ⚠️  意外的 key（{len(unexpected_keys)} 個）: {unexpected_keys[:10]}...")
                
                # 檢查載入的權重比例
                loaded_keys = model_keys - set(missing_keys)
                load_ratio = len(loaded_keys) / len(model_keys) if model_keys else 0
                print(f"   ✅ 權重載入完成（非 strict mode）")
                print(f"   📊 權重載入比例: {load_ratio:.1%} ({len(loaded_keys)}/{len(model_keys)})")
                
                if load_ratio < 0.5:
                    print(f"   ⚠️  警告：載入的權重比例過低，建議檢查 checkpoint 格式")
            except Exception as e2:
                print(f"   ❌ 權重載入失敗: {e2}")
                raise
    else:
        raise ValueError("無法從 checkpoint 中提取 state_dict")
    
    # 優化器和學習率調度器
    opt = torch.optim.AdamW(model.parameters(), lr=configs["lr"], weight_decay=configs["weight_decay"])
    
    # LR Scheduler
    if configs["use_scheduler"]:
        if configs["scheduler_type"] == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=configs["scheduler_T_max"], eta_min=1e-6
            )
            print(f"   📊 使用 CosineAnnealingLR (T_max={configs['scheduler_T_max']})")
        elif configs["scheduler_type"] == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                opt, step_size=configs["scheduler_step_size"], gamma=configs["scheduler_gamma"]
            )
            print(f"   📊 使用 StepLR (step_size={configs['scheduler_step_size']}, gamma={configs['scheduler_gamma']})")
        else:
            scheduler = None
    else:
        scheduler = None
    
    # 初始化最佳指標
    best_val_loss = float("inf")
    best_val_miou = 0.0
    
    # 初始化最佳指標
    best_val_loss = float("inf")
    best_val_miou = 0.0
    
    # 如果從 last.pth 恢復，載入訓練狀態
    if resume_from_last:
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch']
            print(f"   ✅ 恢復訓練狀態：從 epoch {checkpoint['epoch'] + 1} 開始")
        if 'optimizer_state_dict' in checkpoint:
            opt.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"   ✅ 恢復 optimizer 狀態")
        if 'scheduler_state_dict' in checkpoint and scheduler is not None:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print(f"   ✅ 恢復 scheduler 狀態")
        if 'best_val_loss' in checkpoint:
            best_val_loss = checkpoint['best_val_loss']
            print(f"   ✅ 恢復 best_val_loss: {best_val_loss:.6f}")
        if 'best_val_miou' in checkpoint:
            best_val_miou = checkpoint['best_val_miou']
            print(f"   ✅ 恢復 best_val_miou: {best_val_miou:.6f}")
    
    bce = nn.BCEWithLogitsLoss()
    
    # 確保模型保存目錄存在
    model_save_dir = Path(configs["model_save_dir"])
    model_save_dir.mkdir(parents=True, exist_ok=True)
    
    # 測試模式：直接生成隨機權重並測試保存/載入
    if configs["test_mode"]:
        print(f"\n🧪 測試模式：生成隨機權重並測試保存/載入功能")
        
        # 為模型生成隨機權重（模擬訓練後的狀態）
        print(f"   📝 生成隨機模型權重...")
        for param in model.parameters():
            param.data = torch.randn_like(param.data) * 0.1
        
        # 模擬訓練完成後的狀態
        print(f"   📝 模擬訓練狀態（隨機值）...")
        
        for epoch in range(1, configs["epochs"] + 1):
            # 生成隨機的 loss 和 miou 值
            tr_loss = float(torch.rand(1).item() * 0.5 + 0.1)  # 0.1 ~ 0.6
            val_loss = float(torch.rand(1).item() * 0.5 + 0.1)  # 0.1 ~ 0.6
            val_miou = float(torch.rand(1).item() * 0.3 + 0.5)  # 0.5 ~ 0.8
            
            # 更新最佳指標
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            if val_miou > best_val_miou:
                best_val_miou = val_miou
            
            # 記錄到 CSV
            logger.log(epoch, tr_loss, val_loss, val_miou)
            
            # 打印進度
            print(f'Epoch {epoch}/{configs["epochs"]} - train_loss {tr_loss:.4f} - val_loss {val_loss:.4f} - val_miou {val_miou:.6f}')
            
            # 每個 epoch 都保存權重文件（僅權重，用於預測）
            weight_filename = f"epoch_{epoch:03d}_val{val_loss:.6f}_miou{val_miou:.6f}.pth"
            weight_path = model_save_dir / weight_filename
            torch.save(model.state_dict(), weight_path)
            print(f"  💾 權重已保存: {weight_filename}")
            
            # 每個 epoch 結束後保存 last.pth（包含完整訓練狀態，用於恢復訓練）
            last_pth_path = model_save_dir / "last.pth"
            last_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': opt.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'train_loss': tr_loss,
                'val_loss': val_loss,
                'val_miou': val_miou,
                'best_val_loss': best_val_loss,
                'best_val_miou': best_val_miou,
                'configs': configs,  # 保存配置以便恢復
            }
            torch.save(last_checkpoint, last_pth_path)
            print(f"  💾 last.pth 已更新: {last_pth_path}")
            
            # 更新學習率（模擬）
            if scheduler is not None:
                scheduler.step()
        
        print(f"\n✅ 測試完成！")
        print(f"   📁 權重文件保存在: {model_save_dir}")
        print(f"   📁 last.pth 保存在: {model_save_dir / 'last.pth'}")
        print(f"\n💡 提示：可以設置 resume_from='last.pth' 來測試恢復訓練功能")
        return
    
    # 正常訓練模式
    print(f"\n🚀 開始訓練...")
    print(f"   Loss weights - 正確 Label: {configs['loss_weights'][0]}, Pseudo Label: {configs['loss_weights'][1]}")
    print(f"   平衡權重 - 正確 Label: {configs['label_balance_weight']}, Pseudo Label: {configs['pseudo_balance_weight']:.4f}")
    
    for epoch in range(start_epoch + 1, configs["epochs"] + 1):
        # 訓練階段
        model.train()
        running = 0.0
        pbar = tqdm(dl, desc=f'Epoch {epoch}/{configs["epochs"]}')
        for batch in pbar:
            img, msk, names, dataset_ids = batch
            img = img.to(device, non_blocking=True)
            msk = msk.to(device, non_blocking=True)
            dataset_ids = dataset_ids.to(device)  # (batch_size,)
            
            # 處理 BatchNorm 在 1x1 空間維度時的錯誤
            # 如果遇到錯誤，暫時使用 eval 模式進行前向傳播（不使用 no_grad，保持計算圖）
            try:
                logits = model(img)
            except ValueError as e:
                if "Expected more than 1 value per channel when training" in str(e):
                    # 暫時切換到 eval 模式進行前向傳播（不使用 no_grad，保持計算圖以便反向傳播）
                    model.eval()
                    logits = model(img)  # 不使用 no_grad，保持計算圖
                    model.train()
                    # 注意：這種情況下不會更新 BatchNorm 的統計量，但可以繼續訓練和反向傳播
                else:
                    raise
            
            # 根據dataset來源計算加權loss，並考慮平衡權重
            batch_loss = 0.0
            for i in range(img.size(0)):
                dataset_id = dataset_ids[i].item()
                pos_weight = configs["loss_weights"][dataset_id]
                
                # 平衡權重：正確 label 和 pseudo label 的數量差異
                if dataset_id == 0:
                    balance_weight = configs["label_balance_weight"]
                else:
                    balance_weight = configs["pseudo_balance_weight"]
                
                # 為每個樣本計算loss
                logit_i = logits[i:i+1]  # (1, C, H, W)
                msk_i = msk[i:i+1]  # (1, C, H, W)
                
                # Weighted BCE
                pos_weight_tensor = torch.tensor(pos_weight, device=device).view(1, 1, 1, 1)
                bce_i = weighted_bce_loss(logit_i, msk_i, pos_weight_tensor)
                
                # Dice loss
                dice_i = dice_loss(logit_i, msk_i)
                
                # 組合loss，並應用平衡權重
                loss_i = (0.5 * bce_i + 0.5 * dice_i) * balance_weight
                batch_loss += loss_i
            
            loss = batch_loss / img.size(0)
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            
            # 顯示當前學習率
            current_lr = opt.param_groups[0]['lr']
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{current_lr:.2e}")
            running += loss.item() * img.size(0)
        tr_loss = running / len(dl.dataset)
        
        # 更新學習率
        if scheduler is not None:
            scheduler.step()
            current_lr = opt.param_groups[0]['lr']
            if epoch % 5 == 0:
                print(f"   📊 當前學習率: {current_lr:.2e}")
        
        # 驗證階段
        if vdl:
            model.eval()
            vl = 0.0
            with torch.no_grad():
                for batch in vdl:
                    img, msk, names, dataset_ids = batch
                    img = img.to(device)
                    msk = msk.to(device)
                    dataset_ids = dataset_ids.to(device)
                    
                    logits = model(img)
                    
                    # 計算loss（驗證時也使用加權和平衡權重）
                    for i in range(img.size(0)):
                        dataset_id = dataset_ids[i].item()
                        pos_weight = configs["loss_weights"][dataset_id]
                        
                        # 平衡權重
                        if dataset_id == 0:
                            balance_weight = configs["label_balance_weight"]
                        else:
                            balance_weight = configs["pseudo_balance_weight"]
                        
                        logit_i = logits[i:i+1]
                        msk_i = msk[i:i+1]
                        
                        pos_weight_tensor = torch.tensor(pos_weight, device=device).view(1, 1, 1, 1)
                        bce_i = weighted_bce_loss(logit_i, msk_i, pos_weight_tensor)
                        dice_i = dice_loss(logit_i, msk_i)
                        loss_i = (0.5 * bce_i + 0.5 * dice_i) * balance_weight
                        vl += loss_i.item()
            val_loss = vl / len(vdl)
            
            # 計算 mIOU
            val_miou = compute_miou(model, vdl, device, thresh=configs["thresh"])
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
        print(f'Epoch {epoch}/{configs["epochs"]} - train_loss {tr_loss:.4f} - val_loss {val_loss:.4f} - val_miou {val_miou:.6f}')
        
        # 每個 epoch 都保存權重文件（僅權重，用於預測）
        weight_filename = f"epoch_{epoch:03d}_val{val_loss:.6f}_miou{val_miou:.6f}.pth"
        weight_path = model_save_dir / weight_filename
        torch.save(model.state_dict(), weight_path)
        print(f"  💾 權重已保存: {weight_filename}")
        
        # 每個 epoch 結束後保存 last.pth（包含完整訓練狀態，用於恢復訓練）
        last_pth_path = model_save_dir / "last.pth"
        last_checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
            'train_loss': tr_loss,
            'val_loss': val_loss,
            'val_miou': val_miou,
            'best_val_loss': best_val_loss,
            'best_val_miou': best_val_miou,
            'configs': configs,  # 保存配置以便恢復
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
