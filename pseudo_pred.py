"""
pseudo_pred.py - 對 unlabel images 進行 pseudo label 預測

使用方式：
    python pseudo_pred.py [--model_path MODEL_PATH] [--thresh THRESHOLD]

流程：
1. 載入訓練好的模型權重
2. 讀取 unlabel images
3. 對每張圖片進行預測（使用 threshold=0.85）
4. 將 binary mask 保存到指定目錄
"""

import os
import sys
import argparse
import importlib
import importlib.util
from pathlib import Path
from typing import List
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm

# ============================================================
# 配置區域 - 可在這裡直接設定路徑
# ============================================================
# 模型定義文件路徑
MODEL_DEF_PATH = "model(DeepLabV3).py"

# 模型權重文件路徑
MODEL_WEIGHT_PATH = "train0/model_epoch56_val0.184925(0.78381).pth"

# 模型目錄（當 MODEL_WEIGHT_PATH 為 None 時，從此目錄自動尋找最新模型）
MODEL_DIR = "models"

# 預設參數
DEFAULT_THRESH = 0.65  # pseudo label 使用的閾值

# Unlabel images 路徑
UNLABEL_IMAGE_DIR = r"C:\Users\USER\Desktop\test_image\images"
UNLABEL_MASK_DIR = r"C:\Users\USER\Desktop\test_image\masks"
# ============================================================

# 設置路徑
script_dir = Path(__file__).parent.absolute()

print("=" * 60)
print("Pseudo Label 預測腳本")
print("=" * 60)
print(f"📁 腳本目錄: {script_dir}")

# 導入模型定義
if MODEL_DEF_PATH:
    model_file = Path(MODEL_DEF_PATH)
    if not model_file.is_absolute():
        model_file = script_dir / model_file
    
    if not model_file.exists():
        print(f"❌ 錯誤：模型定義文件不存在: {model_file}")
        print(f"   請檢查配置區域中的 MODEL_DEF_PATH")
        sys.exit(1)
    
    print(f"📄 載入模型定義: {model_file}")
    spec = importlib.util.spec_from_file_location("model_deeplabv3", model_file)
    model_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_module)
    DeepLabV3 = model_module.DeepLabV3
    print("✅ 模型定義導入成功")
else:
    print("❌ 錯誤：未設定 MODEL_DEF_PATH")
    sys.exit(1)

# ----------------------------
# 工具函數
# ----------------------------

def list_images(img_dir: Path) -> List[Path]:
    """列出圖片文件"""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted([p for p in Path(img_dir).iterdir() if p.suffix.lower() in exts])

def find_latest_model(model_dir):
    """找到最新的 .pth 模型文件"""
    model_dir = Path(model_dir)
    if not model_dir.exists():
        return None
    
    # 查找所有 .pth 文件
    pth_files = list(model_dir.glob("*.pth"))
    if not pth_files:
        return None
    
    # 按修改時間排序，返回最新的
    latest = max(pth_files, key=lambda p: p.stat().st_mtime)
    return latest

def load_model(model_path, device='cpu'):
    """載入模型並返回模型實例（不包裝 preprocessor）"""
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    print(f"\n📥 載入模型從: {model_path}")
    ckpt = torch.load(model_path, map_location=device)
    
    # 顯示 checkpoint 資訊
    print("=" * 60)
    print("模型 Checkpoint 資訊:")
    if 'epoch' in ckpt:
        print(f"  Epoch: {ckpt.get('epoch', 'N/A')}")
    if 'val_loss' in ckpt:
        print(f"  Val Loss: {ckpt['val_loss']:.6f}")
    if 'train_loss' in ckpt:
        print(f"  Train Loss: {ckpt['train_loss']:.6f}")
    if 'val_miou' in ckpt:
        print(f"  Val mIOU: {ckpt['val_miou']:.6f}")
    
    # 讀取配置（如果有的話）
    if 'configs' in ckpt:
        configs = ckpt['configs']
        print(f"  模型配置:")
        if 'img_size' in configs:
            print(f"    img_size: {configs['img_size']}")
        backbone = configs.get('backbone', 'resnet50')
    else:
        backbone = 'resnet50'
        configs = {}
        print(f"  模型配置: 使用預設值 (backbone=resnet50)")
    
    print(f"  使用的 Backbone: {backbone}")
    print("=" * 60)
    
    # 創建模型（使用 checkpoint 中的配置）
    model = DeepLabV3(
        in_ch=1, 
        out_ch=1, 
        backbone=backbone, 
        pretrained=False  # 載入權重時不需要 pretrained
    ).to(device)
    
    # 載入模型權重（檢查鍵名）
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    elif 'model' in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
    else:
        raise KeyError("Checkpoint 中找不到 'model_state_dict' 或 'model' 鍵")
    
    model.eval()  # 設定為評估模式
    print("✅ 模型載入完成！（不使用 preprocessor）")
    return model

def predict_image(model, image_path: Path, device, thresh: float = 0.85):
    """
    對單張圖片進行預測
    
    Args:
        model: PyTorch 模型
        image_path: 圖片路徑
        device: 設備 (cuda/cpu)
        thresh: 二值化閾值
    
    Returns:
        mask: binary mask (numpy array, uint8, 0/255)
        original_size: 原始圖片尺寸 (W, H)
    """
    # 讀取圖片
    img = Image.open(image_path).convert("L")  # 轉為灰度圖
    original_size = img.size  # (W, H)
    
    # 轉換為 numpy array
    img_array = np.array(img, dtype=np.uint8)
    
    # 轉換為 tensor: [1, 1, H, W]，歸一化到 [0, 1]
    img_tensor = torch.from_numpy(img_array).float().div_(255.0).unsqueeze(0).unsqueeze(0)
    img_tensor = img_tensor.to(device)
    
    # 預測
    with torch.no_grad():
        logits = model(img_tensor)
        # 應用 sigmoid 得到機率
        probs = torch.sigmoid(logits)
        # 二值化
        mask_binary = (probs > thresh).float()
    
    # 轉換回 numpy: [1, 1, H, W] -> [H, W]
    mask_np = mask_binary[0, 0].cpu().numpy()
    
    # 轉換為 uint8 (0 或 255)
    mask_uint8 = (mask_np * 255).astype(np.uint8)
    
    return mask_uint8, original_size

def save_mask(mask: np.ndarray, save_path: Path):
    """保存 binary mask 為圖片"""
    mask_img = Image.fromarray(mask, mode='L')
    mask_img.save(save_path)

# ----------------------------
# 主函數
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description='對 unlabel images 進行 pseudo label 預測')
    parser.add_argument('--model_path', type=str, default=None,
                        help='模型文件路徑（.pth）。如果不指定，使用配置區域中的 MODEL_WEIGHT_PATH 或自動尋找')
    parser.add_argument('--model_dir', type=str, default=None,
                        help='模型目錄（用於自動尋找最新模型）。如果不指定，使用配置區域中的 MODEL_DIR')
    parser.add_argument('--thresh', type=float, default=None,
                        help=f'二值化閾值（預設: {DEFAULT_THRESH}）')
    
    args = parser.parse_args()
    
    # 確定模型路徑（命令行參數優先於配置）
    if args.model_path:
        # 使用命令行參數
        model_path = Path(args.model_path)
        if not model_path.is_absolute():
            model_path = script_dir / model_path
    elif MODEL_WEIGHT_PATH:
        # 使用配置區域中的路徑
        model_path = Path(MODEL_WEIGHT_PATH)
        if not model_path.is_absolute():
            model_path = script_dir / model_path
    else:
        # 自動尋找最新模型
        if args.model_dir:
            model_dir = Path(args.model_dir)
        else:
            model_dir = Path(MODEL_DIR)
        
        if not model_dir.is_absolute():
            model_dir = script_dir / model_dir
        
        print(f"\n🔍 在 {model_dir} 中尋找最新模型...")
        model_path = find_latest_model(model_dir)
        
        if model_path is None:
            print(f"❌ 錯誤：在 {model_dir} 中找不到 .pth 模型文件")
            print(f"   請在配置區域設定 MODEL_WEIGHT_PATH 或使用 --model_path 指定模型路徑")
            sys.exit(1)
        
        print(f"✅ 找到最新模型: {model_path.name}")
    
    # 檢查模型文件是否存在
    if not model_path.exists():
        print(f"❌ 錯誤：模型文件不存在: {model_path}")
        print(f"   請檢查配置區域中的 MODEL_WEIGHT_PATH 或使用 --model_path 指定正確的路徑")
        sys.exit(1)
    
    print(f"📦 使用模型權重: {model_path.name}")
    
    # 確定閾值（命令行參數優先於配置）
    thresh = args.thresh if args.thresh is not None else DEFAULT_THRESH
    
    # 檢查設備
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥️  使用設備: {device}")
    if torch.cuda.is_available():
        print(f"   GPU 名稱: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA 版本: {torch.version.cuda}")
    
    # 載入模型
    try:
        model = load_model(model_path, device=device)
    except Exception as e:
        print(f"❌ 模型載入失敗: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 確定 unlabel images 和 masks 目錄
    unlabel_image_dir = Path(UNLABEL_IMAGE_DIR)
    unlabel_mask_dir = Path(UNLABEL_MASK_DIR)
    
    if not unlabel_image_dir.is_absolute():
        unlabel_image_dir = script_dir / unlabel_image_dir
    
    if not unlabel_mask_dir.is_absolute():
        unlabel_mask_dir = script_dir / unlabel_mask_dir
    
    # 檢查 unlabel images 目錄
    if not unlabel_image_dir.exists():
        print(f"❌ 錯誤：unlabel images 目錄不存在: {unlabel_image_dir}")
        sys.exit(1)
    
    # 創建 masks 目錄
    unlabel_mask_dir.mkdir(parents=True, exist_ok=True)
    
    # 列出所有圖片
    image_files = list_images(unlabel_image_dir)
    
    if not image_files:
        print(f"⚠️  警告：在 {unlabel_image_dir} 中找不到圖片文件")
        sys.exit(1)
    
    print(f"\n📊 找到 {len(image_files)} 張 unlabel images")
    print(f"📁 圖片目錄: {unlabel_image_dir}")
    print(f"📁 Mask 保存目錄: {unlabel_mask_dir}")
    print(f"🎯 使用閾值: {thresh}")
    print("=" * 60)
    
    # 統計資訊
    success_count = 0
    size_mismatch_count = 0
    
    # 對每張圖片進行預測
    try:
        for img_path in tqdm(image_files, desc="預測中"):
            try:
                # 預測
                mask, original_size = predict_image(model, img_path, device, thresh=thresh)
                
                # 檢查 size 是否相同
                mask_size = (mask.shape[1], mask.shape[0])  # (W, H)
                if mask_size != original_size:
                    print(f"\n⚠️  警告：{img_path.name} 的 mask size ({mask_size}) 與 image size ({original_size}) 不同")
                    size_mismatch_count += 1
                    # 調整 mask size 以匹配 image size
                    mask_pil = Image.fromarray(mask, mode='L')
                    mask_pil = mask_pil.resize(original_size, Image.NEAREST)
                    mask = np.array(mask_pil)
                
                # 保存 mask（保持相同的檔案名稱和類型）
                mask_path = unlabel_mask_dir / img_path.name
                save_mask(mask, mask_path)
                success_count += 1
                
            except Exception as e:
                print(f"\n❌ 處理 {img_path.name} 時發生錯誤: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n" + "=" * 60)
        print("✅ Pseudo label 預測完成！")
        print(f"   成功處理: {success_count}/{len(image_files)} 張圖片")
        if size_mismatch_count > 0:
            print(f"   ⚠️  Size 不匹配（已調整）: {size_mismatch_count} 張")
        print(f"   Mask 保存目錄: {unlabel_mask_dir}")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  使用者中斷")
        print(f"   已處理: {success_count}/{len(image_files)} 張圖片")
    except Exception as e:
        print(f"\n❌ 預測過程發生錯誤: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
