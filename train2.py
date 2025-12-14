"""
DeepLabV3 訓練腳本 - 本地執行版本
從 Colab notebook 轉換而來，適用於本地 Windows 環境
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
            print(f"   ✅ 保留 {len(self.names)} 個有效文件")
        
        if isinstance(img_size, int):
            self.img_size = (img_size, img_size)
        else:
            self.img_size = img_size  # (H, W)
        
        self.augment = augment
        self.dataset_id = dataset_id  # 記錄數據集來源

        # ----------- Strong augmentations -----------
        # 注意：augmentation時不強制resize，保持原始尺寸進行augmentation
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

            # 移除 RandomResizedCrop，因為我們要手動處理resize和padding

            A.GaussianBlur(p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),

        ], additional_targets={"mask": "mask"}, is_check_shapes=False)
        # --------------------------------------------

    def __len__(self): 
        return len(self.names)

    def _letterbox_padding(self, img: np.ndarray, target_h: int, target_w: int, is_mask: bool = False):
        """
        保持長寬比，將圖片resize後放在中心，其餘zero padding
        
        Args:
            img: (H, W) 或 (H, W, C) numpy array
            target_h: 目標高度
            target_w: 目標寬度
            is_mask: 是否為mask（使用nearest interpolation）
        
        Returns:
            padded_img: (target_h, target_w) 或 (target_h, target_w, C)
            metadata: dict with padding info
        """
        h, w = img.shape[:2]
        
        # 計算縮放比例（保持長寬比）
        scale = min(target_h / h, target_w / w)
        new_h = int(h * scale)
        new_w = int(w * scale)
        
        # Resize
        if is_mask:
            img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        else:
            img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # 計算padding（中心放置）
        pad_h = target_h - new_h
        pad_w = target_w - new_w
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        
        # Zero padding
        if len(img_resized.shape) == 2:
            # 單通道
            padded = np.pad(img_resized, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
        else:
            # 多通道
            padded = np.pad(img_resized, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode='constant', constant_values=0)
        
        metadata = {
            'original_size': (h, w),
            'resized_size': (new_h, new_w),
            'padding': (pad_top, pad_bottom, pad_left, pad_right)
        }
        
        return padded, metadata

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


def main():
    """主訓練函數"""
    # 配置參數
    configs = {
        "model_save_dir": "./models",  # 模型保存目錄
        # 影像大小推薦（根據篩選後的數據統計）:
        # Dataset 1: 最大 1280x1024, 最小 1024x943, 平均 1181.09 x 953.56
        # Dataset 2: 全部 1280x960
        # 建議使用接近最大尺寸或平均尺寸的比例
        # 選項1: 使用最大尺寸 (1024, 1280) - 完整保留細節
        # 選項2: 使用平均尺寸比例 (960, 1184) ≈ (960, 1180) - 平衡記憶體和細節
        # 選項3: 使用 3/4 縮放 (768, 960) - 節省記憶體
        "img_size": (512, 640),  # (H, W) 長方形輸入，根據統計資訊設定（最大1280x1024，使用最大寬度）
        "base_ch": 32,
        "epochs": 20,
        "batch_size": 4,
        "lr": 1e-4,
        "val_split": 0.2,
        "thresh": 0.5,  # 用於 mIOU 計算和二值化
        "seed": 42,
        "val_loss_thre": 0.35,
        "val_mIOU_thre": 0.65,
        # Loss weights for different datasets (根據篩選後的數據統計更新)
        # dataset 0 (datasets): 88張圖片, 前景比例 0.719574, W_1 = 0.39
        # dataset 1 (exdataset): 70張圖片, 前景比例 0.090194, W_1 = 10.09
        "loss_weights": {
            0: 0.39,   # dataset (前景比例高，降低前景權重)
            1: 10.09   # exdataset (前景比例低，提高前景權重)
        }
    }

    # 設定數據集路徑（本地環境）
    base_dir = Path(__file__).parent
    dataset_dir = base_dir / "ML_DL_final_utils_data" / "datasets"  # PNG格式
    exdataset_dir = base_dir / "ML_DL_final_utils_data" / "exdataset"  # TIF格式
    
    print("=" * 60)
    print("DeepLabV3 訓練腳本 - 本地執行版本")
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
    csv_path = out_dir / "training_log.csv"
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
    
    # 創建模型
    print(f"\n🏗️  創建模型...")
    model = DeepLabV3(in_ch=1, out_ch=1, backbone='resnet50', pretrained=True).to(device)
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
            with torch.no_grad():
                for batch in vdl:
                    img, msk, names, dataset_ids = batch
                    img = img.to(device)
                    msk = msk.to(device)
                    dataset_ids = dataset_ids.to(device)
                    
                    logits = model(img)
                    
                    # 計算loss（驗證時也使用加權）
                    for i in range(img.size(0)):
                        dataset_id = dataset_ids[i].item()
                        pos_weight = configs["loss_weights"][dataset_id]
                        
                        logit_i = logits[i:i+1]
                        msk_i = msk[i:i+1]
                        
                        pos_weight_tensor = torch.tensor(pos_weight, device=device).view(1, 1, 1, 1)
                        bce_i = weighted_bce_loss(logit_i, msk_i, pos_weight_tensor)
                        dice_i = dice_loss(logit_i, msk_i)
                        loss_i = 0.5 * bce_i + 0.5 * dice_i
                        vl += loss_i.item()
            val_loss = vl / len(vdl)
            
            # 計算 mIOU
            val_miou = compute_miou(model, vdl, device, thresh=configs["thresh"])
        else:
            val_loss = tr_loss
            val_miou = 0.0
        
        # 記錄到 CSV
        logger.log(epoch, tr_loss, val_loss, val_miou)
        
        # 打印進度
        if (epoch % 5 == 0) or (epoch == 1):
            print(f'Epoch {epoch}/{configs["epochs"]} - train_loss {tr_loss:.4f} - val_loss {val_loss:.4f} - val_miou {val_miou:.6f}')
        
        # 判斷是否保存模型
        # 條件：val_loss < best_val_loss 或 val_miou > best_val_miou
        should_save = False
        save_reason = []
        
        if val_loss < best_val_loss:
            improvement = best_val_loss - val_loss
            best_val_loss = val_loss
            if val_loss < configs["val_loss_thre"]:
                should_save = True
                save_reason.append(f"val_loss改善 {improvement:.6f}")
        
        if val_miou > best_val_miou:
            improvement = val_miou - best_val_miou
            best_val_miou = val_miou
            if val_miou > configs["val_mIOU_thre"]:
                should_save = True
                save_reason.append(f"val_miou改善 {improvement:.6f}")
        
        # 保存模型（只用於預測，只保存權重和指標）
        if should_save:
            model_path = logger.save_model(model, epoch, tr_loss, val_loss, val_miou)
            print(f"  💾 模型已保存: {model_path.name} ({', '.join(save_reason)})")
    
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
