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
from torch.utils.data import DataLoader, random_split
import albumentations as A
import cv2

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
class FoamSemDataset(torch.utils.data.Dataset):
    """Loads grayscale SEM images and binary masks (0 background, 1 pore)."""
    def __init__(self, root: str, img_size: int = 512, augment: bool=False):
        self.root = Path(root)
        self.img_dir = self.root / "images"
        self.mask_dir = self.root / "masks"

        assert self.img_dir.is_dir() and self.mask_dir.is_dir(), f"Expect data_dir/images & data_dir/masks. Found: {self.img_dir} and {self.mask_dir}"
        
        # 獲取所有圖片文件名
        all_names = sorted([p.name for p in self.img_dir.iterdir() if p.is_file()])
        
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
                size=(img_size, img_size),
                scale=(0.7, 1.0),
                ratio=(0.9, 1.1),
                p=0.6
            ),

            A.GaussianBlur(p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),

        ], additional_targets={"mask": "mask"})
        # --------------------------------------------

    def __len__(self): return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img = Image.open(self.img_dir / name).convert("L")
        mask = Image.open(self.mask_dir / name).convert("L")

        img = np.array(img, dtype=np.uint8)
        mask = (np.array(mask, dtype=np.uint8) > 127).astype(np.uint8)

        # 確保 image 和 mask 尺寸一致（在初始化時已檢查，這裡再次確認）
        if img.shape[:2] != mask.shape[:2]:
            raise ValueError(f"Image and mask size mismatch for {name}: img={img.shape[:2]}, mask={mask.shape[:2]}")
        
        # Resize 到目標尺寸（用於訓練）
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[:2] != (self.img_size, self.img_size):
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        # augmentation
        if self.augment:
            augmented = self.train_transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]

        # augmentation 後再次確保尺寸正確
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[:2] != (self.img_size, self.img_size):
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        img_t = torch.from_numpy(img).float().div_(255.0).unsqueeze(0)
        mask_t = torch.from_numpy(mask).float().unsqueeze(0)
        return img_t, mask_t, name

# ----------------------------
# Metrics / Losses
# ----------------------------
def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float=1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    num = 2.0 * (probs * targets).sum(dim=(2,3)) + eps
    den = (probs**2).sum(dim=(2,3)) + (targets**2).sum(dim=(2,3)) + eps
    dice = 1.0 - (num / den)
    return dice.mean()


def main():
    """主訓練函數"""
    # 配置參數
    configs = {
        "model_save_dir": "./models",  # 模型保存目錄
        "img_size": 512,
        "base_ch": 32,
        "epochs": 20,
        "batch_size": 4,
        "lr": 1e-4,
        "val_split": 0.15,
        "thresh": 0.5,  # 用於 mIOU 計算和二值化
        "seed": 2025,
        "val_loss_thre": 0.25,
        "val_mIOU_thre": 0.75
    }

    # 設定數據集路徑（本地環境）
    base_dir = Path(__file__).parent
    dataset_dir = base_dir / "ML_DL_final_utils_data" / "datasets"
    
    print("=" * 60)
    print("DeepLabV3 訓練腳本 - 本地執行版本")
    print("=" * 60)
    print(f"📁 數據集路徑: {dataset_dir}")
    print(f"📁 模型保存目錄: {configs['model_save_dir']}")
    
    # 檢查數據集是否存在
    if not dataset_dir.exists():
        raise FileNotFoundError(f"數據集目錄不存在: {dataset_dir}")
    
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
    
    # 載入數據集
    print(f"\n📥 載入數據集...")
    ds = FoamSemDataset(str(dataset_dir), img_size=configs["img_size"], augment=True)
    print(f"   總共 {len(ds)} 張圖片")
    
    # 分割訓練集和驗證集
    if configs["val_split"] > 0:
        n_total = len(ds)
        n_val = max(1, int(round(n_total * configs["val_split"])))
        n_train = n_total - n_val
        train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(configs["seed"]))
        print(f"   訓練集: {n_train} 張, 驗證集: {n_val} 張")
    else:
        train_ds, val_ds = ds, None
    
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
    best_val_loss = float("inf")
    best_val_miou = 0.0
    
    for epoch in range(1, configs["epochs"]+1):
        # 訓練階段
        model.train()
        running = 0.0
        pbar = tqdm(dl, desc=f'Epoch {epoch}/{configs["epochs"]}')
        for img, msk, _ in pbar:
            img = img.to(device, non_blocking=True)
            msk = msk.to(device, non_blocking=True)
            logits = model(img)
            loss = 0.5 * bce(logits, msk) + 0.5 * dice_loss(logits, msk)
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
                for img, msk, _ in vdl:
                    img = img.to(device)
                    msk = msk.to(device)
                    logits = model(img)
                    loss = 0.5 * bce(logits, msk) + 0.5 * dice_loss(logits, msk)
                    vl += loss.item()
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
