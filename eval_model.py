"""
cmd執行以下：
source /mnt/c/Users/USER/Desktop/ML_final/venv_wsl/bin/activate
cd /mnt/c/Users/USER/Desktop/ML_final
python eval_model.py
deactivate

eval_model.py - 在 WSL Ubuntu 環境下載入訓練好的模型並生成 submission.csv

使用方式：
    python eval_model.py [--model_path MODEL_PATH] [--thresh THRESHOLD]

流程：
1. 自動找到最新的 .pth 模型文件（或使用指定的路徑）
2. 載入模型權重
3. 使用 Linux 版本的 evaluator 執行評估
4. 生成 submission.csv
"""

import os
import sys
import csv
import argparse
import importlib
import importlib.util
from pathlib import Path
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

# ============================================================
# 配置區域 - 可在這裡直接設定路徑
# ============================================================
# 模型定義文件路徑（相對於腳本目錄，或絕對路徑）
# 範例：
#   MODEL_DEF_PATH = "model(DeepLabV3).py"  # 相對路徑
#   MODEL_DEF_PATH = "/mnt/c/Users/USER/Desktop/ML_final/model(DeepLabV3).py"  # 絕對路徑
MODEL_DEF_PATH = "model(DeepLabV3).py"

# 模型權重文件路徑（相對於腳本目錄，或絕對路徑，或 None 表示自動尋找）
# 範例：
#   MODEL_WEIGHT_PATH = "models/16_0.199553_0.772898.pth"  # 相對路徑
#   MODEL_WEIGHT_PATH = "/mnt/c/Users/USER/Desktop/ML_final/models/16_0.199553_0.772898.pth"  # 絕對路徑
#   MODEL_WEIGHT_PATH = None  # 自動尋找最新模型
MODEL_WEIGHT_PATH = "./train0/model_epoch56_val0.184925(0.78381).pth"

# 模型目錄（當 MODEL_WEIGHT_PATH 為 None 時，從此目錄自動尋找最新模型）
MODEL_DIR = "models"

# 模型 backbone 類型（'resnet50' 或 'resnet101'，None 表示自動從 checkpoint 檢測）
# 優先順序：命令行參數 > 此配置項 > checkpoint 中的配置 > 默認值 'resnet50'
BACKBONE = 'resnet50'  # 例如: "resnet50" 或 "resnet101" 或 None（自動檢測）

# evaluator 文件路徑（相對於腳本目錄，或絕對路徑）
EVALUATOR_PATH = "ML_DL_final_utils_data/utils/evaluator.cpython-312-x86_64-linux-gnu.so"

# 預設參數
# DEFAULT_THRESH 可以是單個 float 或長度為 12 的 list（每張圖片使用不同的 threshold）
# 如果是 list，長度必須為 12，對應 12 張測試圖片
#                   1     2     3     4     5    6     7      8     9    10    11    12
DEFAULT_THRESH = [0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33]  # 或 [0.35, 0.35, 0.35, ...] (12個元素)
DEFAULT_OUTPUT = "submission_e56_thr33.csv"

# 預測結果文件名前綴（用於保存 images 和 masks）
# 例如 "test_image_" 會得到 test_image_0001.png, test_image_0002.png, ...
PREDICTION_FILENAME_PREFIX = "test_image_"  # 如果為 None，使用預設 "pred_"

# Preprocessor/Postprocessor 配置
RESIZE_SIZE = None  # resize image size = (H, W)，如果是None表示無需resize（應與訓練時一致）
KEEP_ASPECT_RATIO = False  # 是否保持長寬比，如果需要padding則使用zero padding（應與訓練時一致）
APPLY_NORMALIZATION = False  # 是否在 preprocessor 中進行 ImageNet 標準化 (mean=0.485, std=0.229)

# 預測結果保存配置
SAVE_PREDICTION_MASK = True  # 是否保存預測的 mask
SAVE_PREDICTION_IMAGE = True  # 是否保存預測的原始 image
PREDICTION_SAVE_DIR = "ML_DL_final_utils_data/best_predict"  # 預測結果保存目錄（None表示使用預設目錄 ./predictions）
# ============================================================

# 設置路徑
script_dir = Path(__file__).parent.absolute()
base_dir = script_dir

# 添加 utils 路徑到 sys.path（用於查找圖片）
utils_base = base_dir / "ML_DL_final_utils_data"
sys.path.insert(0, str(utils_base))

# 切換到 utils 目錄（evaluator 需要）
os.chdir(str(utils_base))

print("=" * 60)
print("模型評估腳本 - WSL Ubuntu 版本")
print("=" * 60)
print(f"📁 工作目錄: {os.getcwd()}")
print(f"📁 腳本目錄: {script_dir}")

# 導入模型定義（從配置的路徑）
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
    # 檢查是否有 DeepLabV3WithPreprocessor（可能不存在，用 getattr）
    DeepLabV3WithPreprocessor = getattr(model_module, 'DeepLabV3WithPreprocessor', None)
    print("✅ 模型定義導入成功")
else:
    print("❌ 錯誤：未設定 MODEL_DEF_PATH")
    sys.exit(1)

# ----------------------------
# 從 utils.py 複製的函數
# ----------------------------

def _ensure_binary01(arr: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    """將 mask 轉為 {0,1} uint8；支援 bool / uint8 / float、2D 或 (H,W,1)。"""
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        return (arr > 0).astype(np.uint8)
    # float or others → 用門檻
    return (arr.astype(np.float32) >= thresh).astype(np.uint8)

def _rle_encode_row_major(mask01: np.ndarray) -> str:
    """將 2D 二值遮罩以 row-major（C order）、1-indexed RLE 編碼成字串。空遮罩回傳空字串。"""
    flat = mask01.reshape(-1, order="C")
    pos = np.where(flat == 1)[0]
    if pos.size == 0:
        return ""
    runs = []
    prev = -2
    for p in pos:
        if p > prev + 1:
            runs.append(p + 1)  # 1-indexed start
            runs.append(0)
        runs[-1] += 1
        prev = p
    return " ".join(map(str, runs))

def npz_to_submission_csv(npz_path: str, out_csv: str = "submission.csv", thresh = 0.5) -> str:
    """
    讀取 submission.npz（各 key 為一張預測 mask），輸出 Kaggle 版 submission.csv（id,rle）。
    
    Args:
        npz_path: NPZ 文件路徑
        out_csv: 輸出 CSV 文件路徑
        thresh: 二值化閾值，可以是 float 或長度為 12 的 list（每張圖片使用不同的 threshold）
    """
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ not found: {npz_path}")
    data = np.load(npz_path)
    keys = sorted(list(data.files))  # 排序僅為穩定；Kaggle 會依 id 對齊

    # 處理 threshold：如果是 list，每張圖片使用對應的 threshold
    if isinstance(thresh, (list, tuple)):
        if len(thresh) != len(keys):
            raise ValueError(f"如果 thresh 是 list，長度必須為 {len(keys)}（圖片數量），但得到 {len(thresh)}")
        thresh_list = list(thresh)
    else:
        # 單個 threshold，所有圖片使用相同值
        thresh_list = [thresh] * len(keys)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "rle"])
        for i, k in enumerate(keys):
            arr = data[k]
            # 使用對應的 threshold
            mask01 = _ensure_binary01(arr, thresh=thresh_list[i])
            rle = _rle_encode_row_major(mask01)
            w.writerow([k, rle])
            if isinstance(thresh, (list, tuple)):
                print(f"  圖片 {i+1:02d} ({k}): threshold = {thresh_list[i]:.4f}")
    print(f"[npz_to_submission_csv] Saved → {out_csv} ({len(keys)} items)")
    return str(out_csv)

def list_images(img_dir: Path) -> List[Path]:
    """列出圖片文件"""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted([p for p in Path(img_dir).iterdir() if p.suffix.lower() in exts])

def load_evaluator(evaluator_path: str):
    """
    載入指定的 evaluator 模組
    
    Args:
        evaluator_path: evaluator.so 文件的完整路徑
        
    Returns:
        evaluator 模組
    """
    evaluator_path = Path(evaluator_path)
    
    if not evaluator_path.exists():
        raise FileNotFoundError(f"Evaluator 文件不存在: {evaluator_path}")
    
    # 將 evaluator 目錄加入 sys.path
    evaluator_dir = evaluator_path.parent
    sys.path.insert(0, str(evaluator_dir))
    
    # 載入 evaluator 模組
    evaluator_name = evaluator_path.stem.split(".")[0]  # evaluator
    print(f"[INFO] Loading evaluator: {evaluator_path.name}")
    
    try:
        evaluator = importlib.import_module(evaluator_name)
        return evaluator
    except Exception as e:
        raise ImportError(f"無法載入 evaluator 模組: {e}")

def print_image_sizes(unlabel_dir: Path):
    """
    打印所有待評估圖片的尺寸
    
    Args:
        unlabel_dir: 包含未標記圖片的目錄
    """
    image_files = list_images(unlabel_dir)
    
    if not image_files:
        print(f"⚠️  警告：在 {unlabel_dir} 中找不到圖片文件")
        return
    
    print(f"\n📊 待評估圖片資訊（共 {len(image_files)} 張）:")
    print("=" * 60)
    print(f"{'文件名':<30} {'尺寸 (H×W)':<15} {'文件大小':<10}")
    print("=" * 60)
    
    for img_path in image_files:
        try:
            img = Image.open(img_path)
            size = img.size  # (W, H)
            file_size = img_path.stat().st_size / 1024  # KB
            print(f"{img_path.name:<30} {size[1]}×{size[0]:<14} {file_size:.1f} KB")
        except Exception as e:
            print(f"{img_path.name:<30} 讀取失敗: {e}")
    
    print("=" * 60)

def run_mode_eval(model, out_path: str, thresh, evaluator_path: str, unlabel_dir: Path = None):
    """
    EVAL：只呼叫「已編譯 evaluator 模組」產生 submission.npz。
    - 不讀外部 eval npz
    - 不碰 ground truth
    - 完全保留原本評分邏輯（你之前編譯好的 evaluator）
    
    Args:
        model: PyTorch 模型（已包裝 preprocessor）
        out_path: 輸出 CSV 文件路徑
        thresh: 二值化閾值（可以是 float 或長度為 12 的 list）
        evaluator_path: evaluator.so 文件路徑
        unlabel_dir: 未標記圖片目錄（已不使用，保留以保持相容性）
    """
    print("[EVAL] using compiled evaluator to build submission...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    npz_path = out_path.replace(".csv", ".npz")
    
    # 處理 threshold：如果是 list，需要為每張圖片使用不同的 threshold
    if isinstance(thresh, (list, tuple)):
        if len(thresh) != 12:
            raise ValueError(f"如果 thresh 是 list，長度必須為 12，但得到 {len(thresh)}")
        print(f"\n📊 使用每張圖片不同的 threshold:")
        for i, t in enumerate(thresh):
            print(f"   圖片 {i+1:02d}: {t:.4f}")
        # evaluator 可能只接受單個 threshold，我們使用平均值作為初始值
        # 實際的 threshold 會在 npz_to_submission_csv 中按圖片應用
        thresh_for_evaluator = sum(thresh) / len(thresh)
        print(f"   使用平均 threshold ({thresh_for_evaluator:.4f}) 調用 evaluator")
    else:
        thresh_for_evaluator = thresh
        print(f"\n🚀 開始使用 evaluator 進行預測...")
        print(f"   模型設備: {device}")
        print(f"   閾值: {thresh}")
    
    # 載入 evaluator
    evaluator = load_evaluator(evaluator_path)
    
    # 調用 evaluator.main（使用單個 threshold）
    evaluator.main(model, npz_path, device, thresh_for_evaluator)
    
    # 轉換為 CSV（支持每張圖片不同的 threshold）
    npz_to_submission_csv(npz_path, out_path, thresh=thresh)
    os.remove(npz_path)
    print(f"[EVAL] done. Save file to {out_path}")

# ----------------------------
# 模型載入函數
# ----------------------------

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

def load_model(model_path, device='cpu', backbone=None):
    """
    載入模型並返回模型實例
    
    Args:
        model_path: 模型文件路徑
        device: 設備
        backbone: 模型 backbone 類型（'resnet50' 或 'resnet101'），None 表示自動檢測
                  優先順序：參數 > checkpoint 配置 > 默認值 'resnet50'
    """
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    print(f"\n📥 載入模型從: {model_path}")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    
    # 判斷 checkpoint 格式
    is_state_dict_only = False
    if isinstance(ckpt, dict):
        # 檢查是否包含模型權重相關的 key
        has_model_key = 'model_state_dict' in ckpt or 'model' in ckpt or 'state_dict' in ckpt
        # 檢查是否包含模型層的名稱（直接保存的 state_dict）
        sample_keys = list(ckpt.keys())[:3] if ckpt else []
        has_model_layers = any('deeplab' in str(k).lower() or 'backbone' in str(k).lower() or 'conv' in str(k).lower() or 'bn' in str(k).lower() or 'layer' in str(k).lower() for k in sample_keys)
        
        if not has_model_key and has_model_layers:
            # 這是直接保存的 state_dict（SSL 訓練的權重文件格式）
            is_state_dict_only = True
            print("   📋 檢測到直接保存的 state_dict 格式（SSL 訓練權重）")
    else:
        # 如果不是 dict，可能是直接的 state_dict
        is_state_dict_only = True
        print("   📋 檢測到直接的 state_dict 格式（SSL 訓練權重）")
    
    # 顯示 checkpoint 資訊（如果不是直接的 state_dict）
    if not is_state_dict_only:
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
            # 如果參數中沒有指定 backbone，從 checkpoint 讀取
            if backbone is None:
                backbone = configs.get('backbone', 'resnet50')
        else:
            configs = {}
            # 如果參數中沒有指定 backbone，使用默認值
            if backbone is None:
                backbone = 'resnet50'
            print(f"  模型配置: 使用預設值 (backbone={backbone})")
        
        print(f"  使用的 Backbone: {backbone}")
        print("=" * 60)
    else:
        # 直接 state_dict 格式，使用預設配置
        configs = {}
        # 如果參數中沒有指定 backbone，使用默認值
        if backbone is None:
            backbone = 'resnet50'
        print("=" * 60)
        print("模型 Checkpoint 資訊:")
        print(f"  模型配置: 使用預設值 (backbone={backbone})")
        print(f"  使用的 Backbone: {backbone}")
        print("=" * 60)
    
    # 創建模型（使用 checkpoint 中的配置）
    model = DeepLabV3(
        in_ch=1, 
        out_ch=1, 
        backbone=backbone, 
        pretrained=False  # 載入權重時不需要 pretrained
    ).to(device)
    
    # 載入模型權重（處理不同的格式）
    if is_state_dict_only:
        # 直接保存的 state_dict（SSL 訓練的權重文件）
        state_dict = ckpt if not isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state_dict, strict=True)
        print("   ✅ 權重載入完成（直接 state_dict 格式）")
    elif 'model_state_dict' in ckpt:
        # 標準格式（train_helper.py 保存的格式）
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        print("   ✅ 權重載入完成（model_state_dict 格式）")
    elif 'state_dict' in ckpt:
        # 使用 state_dict key
        model.load_state_dict(ckpt["state_dict"], strict=True)
        print("   ✅ 權重載入完成（state_dict 格式）")
    elif 'model' in ckpt:
        # 使用 model key
        model.load_state_dict(ckpt["model"], strict=True)
        print("   ✅ 權重載入完成（model 格式）")
    else:
        # 檢查是否所有 key 都是模型層的名稱（可能是直接的 state_dict）
        sample_keys = list(ckpt.keys())[:5] if isinstance(ckpt, dict) else []
        if any('deeplab' in str(k).lower() or 'backbone' in str(k).lower() for k in sample_keys):
            model.load_state_dict(ckpt, strict=True)
            print("   ✅ 權重載入完成（檢測到直接的 state_dict）")
        else:
            raise KeyError(f"Checkpoint 中找不到模型權重。可用的 key: {list(ckpt.keys())[:10] if isinstance(ckpt, dict) else 'N/A'}")
    
    model.eval()  # 設定為評估模式
    
    # 包裝模型以包含 preprocessor
    if DeepLabV3WithPreprocessor is not None:
        # 確定保存目錄（當前工作目錄已切換到 ML_DL_final_utils_data）
        current_dir = Path.cwd()
        save_dir = current_dir / "test_image"
        
        # 確定預測結果保存目錄
        if PREDICTION_SAVE_DIR is None:
            prediction_save_dir = script_dir / "predictions"
        else:
            prediction_save_dir = Path(PREDICTION_SAVE_DIR)
            if not prediction_save_dir.is_absolute():
                # 先嘗試相對於 script_dir，如果不存在則嘗試相對於當前工作目錄
                candidate1 = script_dir / prediction_save_dir
                candidate2 = current_dir / prediction_save_dir
                if candidate1.exists() or not candidate2.exists():
                    prediction_save_dir = candidate1
                else:
                    prediction_save_dir = candidate2
        
        print(f"[load_model] 預測結果保存目錄設置:")
        print(f"  - PREDICTION_SAVE_DIR: {PREDICTION_SAVE_DIR}")
        print(f"  - 解析後路徑: {prediction_save_dir}")
        print(f"  - 絕對路徑: {prediction_save_dir.resolve()}")
        
        # 使用配置區域的參數
        wrapped_model = DeepLabV3WithPreprocessor(
            model,
            resize_size=RESIZE_SIZE,
            keep_aspect_ratio=KEEP_ASPECT_RATIO,
            apply_normalization=APPLY_NORMALIZATION,
            save_prediction_mask=SAVE_PREDICTION_MASK,
            save_prediction_image=SAVE_PREDICTION_IMAGE,
            prediction_save_dir=str(prediction_save_dir),
            prediction_filename_prefix=PREDICTION_FILENAME_PREFIX
        )
        wrapped_model.eval()
        print("✅ 模型載入完成！（已包裝 preprocessor）")
        return wrapped_model
    else:
        print("⚠️  警告：DeepLabV3WithPreprocessor 不存在，使用原始模型")
        print("✅ 模型載入完成！")
        return model

# ----------------------------
# 主函數
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description='載入訓練好的模型並生成 submission.csv')
    parser.add_argument('--model_path', type=str, default=None,
                        help='模型文件路徑（.pth）。如果不指定，使用配置區域中的 MODEL_WEIGHT_PATH 或自動尋找')
    parser.add_argument('--model_dir', type=str, default=None,
                        help='模型目錄（用於自動尋找最新模型）。如果不指定，使用配置區域中的 MODEL_DIR')
    parser.add_argument('--thresh', type=str, default=None,
                        help=f'二值化閾值（預設: {DEFAULT_THRESH}）。可以是單個數字或逗號分隔的12個數字（例如: "0.35,0.4,0.3,..."）')
    parser.add_argument('--output', type=str, default=None,
                        help=f'輸出文件路徑（預設: {DEFAULT_OUTPUT}）')
    parser.add_argument('--evaluator_path', type=str, default=None,
                        help='evaluator.so 文件路徑。如果不指定，使用配置區域中的 EVALUATOR_PATH')
    parser.add_argument('--backbone', type=str, default=None, choices=['resnet50', 'resnet101'],
                        help='模型 backbone 類型（resnet50 或 resnet101）。如果不指定，會自動從 checkpoint 檢測，如果檢測不到則使用默認值 resnet50')
    
    args = parser.parse_args()
    
    # 確定 evaluator 路徑（命令行參數優先於配置）
    if args.evaluator_path:
        evaluator_path = Path(args.evaluator_path)
    else:
        evaluator_path = Path(EVALUATOR_PATH)
    
    if not evaluator_path.is_absolute():
        evaluator_path = script_dir / evaluator_path
    
    if not evaluator_path.exists():
        print(f"❌ 錯誤：evaluator 文件不存在: {evaluator_path}")
        print(f"   請檢查配置區域中的 EVALUATOR_PATH 或使用 --evaluator_path 指定正確的路徑")
        sys.exit(1)
    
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
    
    # 確定閾值和輸出文件（命令行參數優先於配置）
    if args.thresh is not None:
        # 解析命令行參數（可能是單個數字或逗號分隔的列表）
        try:
            thresh_parts = [float(x.strip()) for x in args.thresh.split(',')]
            if len(thresh_parts) == 1:
                thresh = thresh_parts[0]
            elif len(thresh_parts) == 12:
                thresh = thresh_parts
            else:
                raise ValueError(f"threshold 必須是單個數字或12個數字，但得到 {len(thresh_parts)} 個")
        except ValueError as e:
            print(f"❌ 錯誤：無法解析 --thresh 參數: {e}")
            sys.exit(1)
    else:
        thresh = DEFAULT_THRESH
    
    # 驗證 DEFAULT_THRESH 格式
    if isinstance(thresh, (list, tuple)):
        if len(thresh) != 12:
            print(f"❌ 錯誤：如果 DEFAULT_THRESH 是 list，長度必須為 12，但得到 {len(thresh)}")
            sys.exit(1)
        print(f"📊 使用每張圖片不同的 threshold（共 {len(thresh)} 個）")
    else:
        print(f"📊 使用統一的 threshold: {thresh}")
    
    output = args.output if args.output is not None else DEFAULT_OUTPUT
    
    # 確定 backbone（優先順序：命令行參數 > 配置區域 > None（自動檢測））
    if args.backbone:
        backbone = args.backbone
        print(f"📊 使用指定的 backbone: {backbone}")
    elif BACKBONE:
        backbone = BACKBONE
        print(f"📊 使用配置區域的 backbone: {backbone}")
    else:
        backbone = None  # 自動從 checkpoint 檢測
        print(f"📊 將自動從 checkpoint 檢測 backbone（如果檢測不到則使用默認值 resnet50）")
    
    # 檢查設備
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥️  使用設備: {device}")
    if torch.cuda.is_available():
        print(f"   GPU 名稱: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA 版本: {torch.version.cuda}")
    
    # 載入模型
    try:
        model = load_model(model_path, device=device, backbone=backbone)
    except Exception as e:
        print(f"❌ 模型載入失敗: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 執行評估並生成 submission.csv
    try:
        print(f"\n🚀 開始評估並生成 {output}...")
        print(f"   使用閾值: {thresh}")
        run_mode_eval(model, output, thresh=thresh, 
                     evaluator_path=str(evaluator_path), unlabel_dir=None)
        print(f"\n✅ 評估完成，{output} 已產生！")
        print(f"   文件位置: {Path(output).absolute()}")
    except Exception as e:
        print(f"❌ 評估失敗: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
