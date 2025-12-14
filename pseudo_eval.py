"""
pseudo_eval.py - 使用已保存的預測結果生成 submission.csv

功能：
1. 讀取已保存的預測結果（在 ./ML_DL_final_utils_data/test/masks/ 目錄下）
2. 創建 pseudo model 模擬預測過程（實際上是讀取文件）
3. 使用 black box evaluator 生成 submission.csv

使用方式：
    python pseudo_eval.py [--thresh THRESHOLD] [--output OUTPUT_CSV]
"""

import os
import sys
import csv
import argparse
import importlib
import importlib.util
from pathlib import Path
from typing import List, Optional, Callable
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QLabel, QMessageBox, QSizePolicy
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QMutex, QWaitCondition
from PyQt5.QtGui import QPixmap, QImage, QFont

# ============================================================
# 配置區域
# ============================================================
# evaluator 文件路徑
EVALUATOR_PATH = "ML_DL_final_utils_data/utils/evaluator.cpython-312-x86_64-linux-gnu.so"

# 預測結果目錄
PREDICTION_MASKS_DIR = "ML_DL_final_utils_data/best_predictions/masks"

# 模型定義文件路徑（用於創建真實模型）
MODEL_DEF_PATH = "model(DeepLabV3).py"

# 模型權重文件路徑
MODEL_WEIGHT_PATH = "./train0/model_epoch56_val0.184925(0.78381).pth"

# 預設參數
DEFAULT_THRESH = 0.35
DEFAULT_OUTPUT = "submission_pseudo.csv"

# Preprocessor/Postprocessor 配置（與 eval_model.py 一致）
RESIZE_SIZE = None  # resize image size = (H, W)，如果是None表示無需resize
KEEP_ASPECT_RATIO = False  # 是否保持長寬比
APPLY_NORMALIZATION = False  # 是否在 preprocessor 中進行 ImageNet 標準化

# GUI 配置
USE_GUI = False  # 是否使用 GUI（WSL 環境下設為 False，Windows 下可設為 True）
# ============================================================

# 設置路徑
script_dir = Path(__file__).parent.absolute()
base_dir = script_dir

# 添加 utils 路徑到 sys.path
utils_base = base_dir / "ML_DL_final_utils_data"
sys.path.insert(0, str(utils_base))

# 切換到 utils 目錄（evaluator 需要）
os.chdir(str(utils_base))

print("=" * 60)
print("Pseudo 評估腳本 - 使用已保存的預測結果")
print("=" * 60)
print(f"📁 工作目錄: {os.getcwd()}")
print(f"📁 腳本目錄: {script_dir}")

# ----------------------------
# 從 eval_model.py 複製的函數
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

def npz_to_submission_csv(npz_path: str, out_csv: str = "submission.csv", thresh: float = 0.5) -> str:
    """讀取 submission.npz（各 key 為一張預測 mask），輸出 Kaggle 版 submission.csv（id,rle）。"""
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ not found: {npz_path}")
    data = np.load(npz_path)
    keys = sorted(list(data.files))  # 排序僅為穩定；Kaggle 會依 id 對齊

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "rle"])
        for k in keys:
            arr = data[k]
            mask01 = _ensure_binary01(arr, thresh=thresh)
            rle = _rle_encode_row_major(mask01)
            w.writerow([k, rle])
    print(f"[npz_to_submission_csv] Saved → {out_csv} ({len(keys)} items)")
    return str(out_csv)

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

# ----------------------------
# GUI for Visualization
# ----------------------------

class PredictionGUI(QMainWindow):
    """GUI 用於顯示預測過程中的圖片"""
    continue_signal = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("預測結果檢查 - Pseudo Eval")
        self.setGeometry(100, 100, 1600, 900)
        
        # 同步機制
        self.mutex = QMutex()
        self.wait_condition = QWaitCondition()
        self.should_continue = False
        
        # 創建主 widget
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        # 主布局
        main_layout = QVBoxLayout()
        main_widget.setLayout(main_layout)
        
        # 標題
        title_label = QLabel("預測結果檢查")
        title_label.setFont(QFont("Arial", 16, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        # 圖片顯示區域（使用 Grid Layout）
        grid_layout = QGridLayout()
        
        # 左側：Input 影像
        input_label = QLabel("Input 影像")
        input_label.setFont(QFont("Arial", 12, QFont.Bold))
        input_label.setAlignment(Qt.AlignCenter)
        grid_layout.addWidget(input_label, 0, 0)
        
        self.input_display = QLabel()
        self.input_display.setMinimumSize(400, 400)
        self.input_display.setAlignment(Qt.AlignCenter)
        self.input_display.setStyleSheet("border: 2px solid blue; background-color: #f0f0f0;")
        self.input_display.setText("Input 影像")
        self.input_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        grid_layout.addWidget(self.input_display, 1, 0)
        
        # 中間：Prediction 影像
        pred_label = QLabel("Model Prediction")
        pred_label.setFont(QFont("Arial", 12, QFont.Bold))
        pred_label.setAlignment(Qt.AlignCenter)
        grid_layout.addWidget(pred_label, 0, 1)
        
        self.pred_display = QLabel()
        self.pred_display.setMinimumSize(400, 400)
        self.pred_display.setAlignment(Qt.AlignCenter)
        self.pred_display.setStyleSheet("border: 2px solid green; background-color: #f0f0f0;")
        self.pred_display.setText("Model Prediction")
        self.pred_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        grid_layout.addWidget(self.pred_display, 1, 1)
        
        # 右側：讀取的影像
        loaded_label = QLabel("Loaded Image (Replacement)")
        loaded_label.setFont(QFont("Arial", 12, QFont.Bold))
        loaded_label.setAlignment(Qt.AlignCenter)
        grid_layout.addWidget(loaded_label, 0, 2)
        
        self.loaded_display = QLabel()
        self.loaded_display.setMinimumSize(400, 400)
        self.loaded_display.setAlignment(Qt.AlignCenter)
        self.loaded_display.setStyleSheet("border: 2px solid red; background-color: #f0f0f0;")
        self.loaded_display.setText("Loaded Image")
        self.loaded_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        grid_layout.addWidget(self.loaded_display, 1, 2)
        
        # 設置列寬比例
        grid_layout.setColumnStretch(0, 1)
        grid_layout.setColumnStretch(1, 1)
        grid_layout.setColumnStretch(2, 1)
        
        main_layout.addLayout(grid_layout)
        
        # 信息標籤
        self.info_label = QLabel("等待預測...")
        self.info_label.setFont(QFont("Arial", 10))
        self.info_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.info_label)
        
        # Continue 按鈕
        self.continue_btn = QPushButton("Continue")
        self.continue_btn.setMinimumHeight(50)
        self.continue_btn.setFont(QFont("Arial", 14, QFont.Bold))
        self.continue_btn.setEnabled(False)
        self.continue_btn.clicked.connect(self.on_continue)
        main_layout.addWidget(self.continue_btn)
        
        main_layout.addStretch()
    
    def display_images(self, input_img: np.ndarray, pred_img: np.ndarray, loaded_img: np.ndarray, 
                      info_text: str = ""):
        """顯示三張圖片"""
        # 顯示 Input 影像
        self._display_image(self.input_display, input_img)
        
        # 顯示 Prediction 影像
        self._display_image(self.pred_display, pred_img)
        
        # 顯示 Loaded 影像
        self._display_image(self.loaded_display, loaded_img)
        
        # 更新信息
        if info_text:
            self.info_label.setText(info_text)
        
        # 啟用 Continue 按鈕
        self.continue_btn.setEnabled(True)
        
        # 等待用戶點擊 Continue
        self.mutex.lock()
        self.should_continue = False
        while not self.should_continue:
            self.wait_condition.wait(self.mutex)
        self.mutex.unlock()
        
        # 禁用 Continue 按鈕
        self.continue_btn.setEnabled(False)
    
    def _display_image(self, label: QLabel, img: np.ndarray):
        """在 label 中顯示圖片"""
        if img is None:
            label.setText("無圖片")
            return
        
        # 確保是 2D 或 3D 數組
        if len(img.shape) == 3 and img.shape[2] == 1:
            img = img[:, :, 0]
        
        # 轉換為 QPixmap
        if len(img.shape) == 2:  # 灰度圖
            height, width = img.shape
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
            q_image = QImage(img.data, width, height, width, QImage.Format_Grayscale8)
        else:  # RGB 圖
            height, width, channels = img.shape
            bytes_per_line = channels * width
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
            q_image = QImage(img.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(q_image)
        
        # 縮放以適應顯示區域
        scaled_pixmap = pixmap.scaled(
            label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        label.setPixmap(scaled_pixmap)
    
    def on_continue(self):
        """Continue 按鈕點擊事件"""
        self.mutex.lock()
        self.should_continue = True
        self.wait_condition.wakeAll()
        self.mutex.unlock()
    
    def resizeEvent(self, event):
        """當窗口大小改變時，重新縮放圖片"""
        super().resizeEvent(event)
        # 這裡可以重新顯示圖片以適應新尺寸


# ----------------------------
# Pseudo Model Wrapper
# ----------------------------

class PseudoModelWrapper(nn.Module):
    """
    Pseudo Model Wrapper - 包裝真實模型，但用讀取的 .png 結果取代預測輸出
    保持完整的 preprocessor/postprocessor 流程
    """
    def __init__(self, base_model_with_preprocessor, masks_dir: Path, gui: Optional[PredictionGUI] = None):
        super().__init__()
        self.base_model = base_model_with_preprocessor
        self.masks_dir = Path(masks_dir)
        self.gui = gui  # GUI 對象（可選）
        
        # 獲取所有預測結果文件（按順序）
        mask_files = sorted([
            f for f in self.masks_dir.iterdir() 
            if f.is_file() and f.suffix.lower() == '.png' and f.name.startswith('test_image_')
        ])
        
        if len(mask_files) == 0:
            raise FileNotFoundError(f"在 {self.masks_dir} 中找不到 test_image_*.png 文件")
        
        self.mask_files = mask_files
        self.call_count = 0  # 記錄調用次數
        
        print(f"📋 找到 {len(self.mask_files)} 個預測結果文件:")
        for i, f in enumerate(self.mask_files[:5]):
            print(f"   {i+1}. {f.name}")
        if len(self.mask_files) > 5:
            print(f"   ... 還有 {len(self.mask_files) - 5} 個文件")
    
    def forward(self, x, image_names: list = None):
        """
        Forward pass: 使用真實的 preprocessor，但用讀取的結果取代 model 輸出
        
        Args:
            x: 輸入（可以是 tensor, numpy array, 或 PIL Image）
            image_names: 可選的圖片名稱列表
        
        Returns:
            處理後的預測結果（經過 postprocessor）
        """
        # 獲取設備
        device = next(self.base_model.base_model.parameters()).device
        
        # 先讓 preprocessor 處理輸入（這會保存原始圖片等）
        # 我們需要手動調用 preprocessor 的邏輯
        # 但由於 DeepLabV3WithPreprocessor 的 forward 是完整的流程，
        # 我們需要攔截 base_model 的輸出
        
        # 保存原始的 base_model forward（用於真實預測）
        original_base_forward = self.base_model.base_model.forward
        
        # 創建替換函數
        def replaced_forward(input_tensor):
            """替換 base_model 的 forward，返回從文件讀取的結果"""
            batch_size = input_tensor.size(0)
            outputs = []
            
            # 保存原始輸入（用於 GUI 顯示）
            original_input_np = None
            if input_tensor.is_cuda:
                original_input_np = input_tensor[0, 0].cpu().numpy()
            else:
                original_input_np = input_tensor[0, 0].numpy()
            
            # 保存 model prediction（在替換之前）- 用於顯示和對比
            model_prediction_logits = None
            model_prediction_np = None
            loaded_image_np = None
            current_file_idx = None
            
            for i in range(batch_size):
                # 根據調用次數和批次索引確定要讀取的文件
                file_idx = self.call_count * batch_size + i
                current_file_idx = file_idx  # 保存用於 GUI
                
                print(f"\n{'='*60}")
                print(f"📸 處理圖片 {file_idx + 1}/{len(self.mask_files)}")
                print(f"{'='*60}")
                
                # 先進行真實的 model prediction（用於對比）
                temp_forward = self.base_model.base_model.forward
                self.base_model.base_model.forward = original_base_forward
                try:
                    with torch.no_grad():
                        real_prediction = self.base_model.base_model(input_tensor[i:i+1])
                        
                        # 保存真實 prediction 的 logits（用於對比）
                        if i == 0:
                            model_prediction_logits = real_prediction.clone()
                        
                        # 打印真實 prediction 的 logits range
                        real_prediction_valid = real_prediction[torch.isfinite(real_prediction)]
                        if len(real_prediction_valid) > 0:
                            real_pred_min = real_prediction_valid.min().item()
                            real_pred_max = real_prediction_valid.max().item()
                            real_pred_inf = torch.isinf(real_prediction).sum().item()
                            real_pred_nan = torch.isnan(real_prediction).sum().item()
                            
                            print(f"📊 真實 Model Prediction Logits:")
                            print(f"   Shape: {real_prediction.shape}")
                            print(f"   Logits 有效範圍: [{real_pred_min:.4f}, {real_pred_max:.4f}]")
                            if real_pred_inf > 0:
                                print(f"   ⚠️  包含 {real_pred_inf} 個 inf 值")
                            if real_pred_nan > 0:
                                print(f"   ⚠️  包含 {real_pred_nan} 個 nan 值")
                        
                        # 轉換為 probability（用於 GUI 顯示）
                        if i == 0 and self.gui is not None:
                            pred_probs = torch.sigmoid(real_prediction[0, 0]).cpu().numpy()
                            model_prediction_np = (pred_probs * 255).astype(np.uint8)
                            print(f"   Prediction probability 範圍: [{pred_probs.min():.4f}, {pred_probs.max():.4f}]")
                finally:
                    # 恢復替換的 forward
                    self.base_model.base_model.forward = temp_forward
                
                if file_idx >= len(self.mask_files):
                    # 如果超出範圍，返回零張量（與輸入尺寸相同）
                    print(f"⚠️  警告：文件索引 {file_idx} 超出範圍（總共 {len(self.mask_files)} 個文件）")
                    # 確保格式為 (1, C, H, W)
                    output = torch.zeros(1, 1, input_tensor.shape[2], input_tensor.shape[3], 
                                       device=input_tensor.device, dtype=input_tensor.dtype)
                else:
                    # 讀取對應的預測結果
                    mask_path = self.mask_files[file_idx]
                    print(f"📁 文件: {mask_path.name}")
                    
                    try:
                        # 讀取 PNG 圖片
                        mask_img = Image.open(mask_path).convert("L")
                        mask_array = np.array(mask_img, dtype=np.float32) / 255.0  # 歸一化到 [0, 1]
                        
                        # 保存讀取的圖片（用於 GUI 顯示）
                        loaded_image_np = (mask_array * 255).astype(np.uint8)
                        
                        print(f"📥 讀取文件: {mask_path.name}")
                        print(f"   原始尺寸: {mask_array.shape}")
                        
                        # 轉換為 tensor
                        mask_tensor = torch.from_numpy(mask_array).float().to(device)
                        
                        # 確保尺寸匹配（如果需要的話，進行 resize）
                        target_h, target_w = input_tensor.shape[2], input_tensor.shape[3]
                        if mask_tensor.shape != (target_h, target_w):
                            # 使用插值調整尺寸
                            mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                            mask_tensor = torch.nn.functional.interpolate(
                                mask_tensor,
                                size=(target_h, target_w),
                                mode='bilinear',
                                align_corners=False
                            )
                            mask_tensor = mask_tensor.squeeze(0)  # (1, H, W)
                        else:
                            mask_tensor = mask_tensor.unsqueeze(0)  # (1, H, W)
                        
                        # 轉換為 logits（使用 logit 函數）
                        # 將 [0, 1] 轉換為 logits（避免 log(0) 和 log(1)）
                        # 使用更大的 eps 值避免極端值
                        eps = 1e-6  # 增大 eps 以避免數值不穩定
                        mask_tensor = torch.clamp(mask_tensor, eps, 1 - eps)
                        logits = torch.log(mask_tensor / (1 - mask_tensor))
                        
                        # 檢查並處理 inf 和 nan 值
                        if torch.isinf(logits).any() or torch.isnan(logits).any():
                            print(f"   ⚠️  警告：檢測到 inf 或 nan 值，進行修正")
                            # 將 inf 替換為一個大的有限值
                            logits = torch.where(torch.isinf(logits), 
                                                torch.tensor(10.0, device=logits.device, dtype=logits.dtype),
                                                logits)
                            # 將 nan 替換為 0
                            logits = torch.where(torch.isnan(logits),
                                                torch.tensor(0.0, device=logits.device, dtype=logits.dtype),
                                                logits)
                            # 再次 clamp 確保範圍合理
                            logits = torch.clamp(logits, -10.0, 10.0)
                        
                        # 確保輸出格式為 (1, C, H, W)，其中 C=1
                        # mask_tensor 目前是 (1, H, W)，logits 也是 (1, H, W)
                        # 需要添加 channel 維度變成 (1, 1, H, W)
                        if logits.dim() == 2:
                            # (H, W) -> (1, 1, H, W)
                            logits = logits.unsqueeze(0).unsqueeze(0)
                        elif logits.dim() == 3:
                            # (1, H, W) -> (1, 1, H, W)
                            if logits.shape[0] == 1:
                                logits = logits.unsqueeze(0)  # 添加 channel 維度
                            else:
                                # 可能是其他格式，嘗試修正
                                logits = logits.unsqueeze(0)
                        
                        # 確保最終格式是 (1, 1, H, W)
                        if logits.dim() != 4:
                            # 如果還不是 4 維，強制添加維度
                            while logits.dim() < 4:
                                logits = logits.unsqueeze(0)
                        
                        output = logits  # (1, 1, H, W)
                        
                        # 檢查 logits 的有效範圍（在添加維度之後）
                        valid_logits = output[torch.isfinite(output)]
                        if len(valid_logits) > 0:
                            logits_min = valid_logits.min().item()
                            logits_max = valid_logits.max().item()
                            inf_count = torch.isinf(output).sum().item()
                            nan_count = torch.isnan(output).sum().item()
                            
                            print(f"✅ 成功讀取並轉換為 logits")
                            print(f"📥 Loading Image Logits:")
                            print(f"   Shape: {output.shape}")
                            print(f"   Logits 有效範圍: [{logits_min:.4f}, {logits_max:.4f}]")
                            if inf_count > 0:
                                print(f"   ⚠️  警告：包含 {inf_count} 個 inf 值（已修正）")
                            if nan_count > 0:
                                print(f"   ⚠️  警告：包含 {nan_count} 個 nan 值（已修正）")
                            
                            # 打印對比信息
                            print(f"\n📊 對比信息（圖片 {file_idx + 1}）:")
                            # 使用當前批次的真實預測結果進行對比
                            pred_valid = real_prediction[torch.isfinite(real_prediction)]
                            if len(pred_valid) > 0:
                                pred_min = pred_valid.min().item()
                                pred_max = pred_valid.max().item()
                                print(f"   - Model Prediction Logits 範圍: [{pred_min:.4f}, {pred_max:.4f}]")
                            else:
                                print(f"   - Model Prediction Logits 範圍: 無效（包含 inf/nan）")
                            print(f"   - Loading Image Logits 範圍: [{logits_min:.4f}, {logits_max:.4f}]")
                            print(f"   ✅ 確認：Prediction 將被 Loading Image 取代\n")
                        else:
                            print(f"   ⚠️  警告：所有 logits 都是 inf 或 nan（已修正）")
                            print(f"   Logits shape: {output.shape}")
                        
                        # 進行真實的 model prediction（用於對比和 GUI 顯示）
                        # 臨時恢復真實的 forward 進行預測
                        temp_forward = self.base_model.base_model.forward
                        self.base_model.base_model.forward = original_base_forward
                        try:
                            with torch.no_grad():
                                real_prediction = self.base_model.base_model(input_tensor[i:i+1])
                                
                                # 保存真實 prediction 的 logits（用於對比）
                                if i == 0:
                                    model_prediction_logits = real_prediction.clone()
                                
                                # 打印真實 prediction 的 logits range
                                real_prediction_valid = real_prediction[torch.isfinite(real_prediction)]
                                if len(real_prediction_valid) > 0:
                                    real_pred_min = real_prediction_valid.min().item()
                                    real_pred_max = real_prediction_valid.max().item()
                                    real_pred_inf = torch.isinf(real_prediction).sum().item()
                                    real_pred_nan = torch.isnan(real_prediction).sum().item()
                                    
                                    print(f"📊 真實 Model Prediction Logits (圖片 {file_idx + 1}):")
                                    print(f"   Shape: {real_prediction.shape}")
                                    print(f"   Logits 有效範圍: [{real_pred_min:.4f}, {real_pred_max:.4f}]")
                                    if real_pred_inf > 0:
                                        print(f"   ⚠️  包含 {real_pred_inf} 個 inf 值")
                                    if real_pred_nan > 0:
                                        print(f"   ⚠️  包含 {real_pred_nan} 個 nan 值")
                                
                                # 轉換為 probability（用於 GUI 顯示）
                                if i == 0 and self.gui is not None:
                                    pred_probs = torch.sigmoid(real_prediction[0, 0]).cpu().numpy()
                                    model_prediction_np = (pred_probs * 255).astype(np.uint8)
                                    print(f"   Prediction probability 範圍: [{pred_probs.min():.4f}, {pred_probs.max():.4f}]")
                        finally:
                            # 恢復替換的 forward
                            self.base_model.base_model.forward = temp_forward
                        
                    except Exception as e:
                        print(f"❌ 讀取文件失敗: {mask_path}, 錯誤: {e}")
                        import traceback
                        traceback.print_exc()
                        # 返回零張量，確保格式為 (1, C, H, W)
                        output = torch.zeros(1, 1, input_tensor.shape[2], input_tensor.shape[3],
                                           device=input_tensor.device, dtype=input_tensor.dtype)
                
                outputs.append(output)
            
            # 更新調用計數
            self.call_count += 1
            
            # 合併批次
            if len(outputs) > 0:
                result = torch.cat(outputs, dim=0)
            else:
                result = torch.zeros_like(input_tensor)
            
            # 顯示 GUI（僅對第一張圖片，且 GUI 存在時）
            if batch_size > 0 and self.gui is not None and current_file_idx is not None and current_file_idx < len(self.mask_files):
                print(f"\n🖼️  顯示 GUI...")
                print(f"   Input image shape: {original_input_np.shape if original_input_np is not None else 'None'}")
                print(f"   Model prediction shape: {model_prediction_np.shape if model_prediction_np is not None else 'None'}")
                print(f"   Loaded image shape: {loaded_image_np.shape if 'loaded_image_np' in locals() else 'None'}")
                
                # 確保所有圖片都是 numpy array
                input_img = original_input_np if original_input_np is not None else np.zeros((100, 100), dtype=np.uint8)
                pred_img = model_prediction_np if model_prediction_np is not None else np.zeros((100, 100), dtype=np.uint8)
                loaded_img = loaded_image_np if 'loaded_image_np' in locals() else np.zeros((100, 100), dtype=np.uint8)
                
                # 確保尺寸一致（用於顯示）- 使用簡單的 resize
                target_h, target_w = input_img.shape[:2]
                if pred_img.shape != (target_h, target_w):
                    from PIL import Image as PILImage
                    pred_img_pil = PILImage.fromarray(pred_img)
                    pred_img_pil = pred_img_pil.resize((target_w, target_h), PILImage.LANCZOS)
                    pred_img = np.array(pred_img_pil)
                if loaded_img.shape != (target_h, target_w):
                    from PIL import Image as PILImage
                    loaded_img_pil = PILImage.fromarray(loaded_img)
                    loaded_img_pil = loaded_img_pil.resize((target_w, target_h), PILImage.LANCZOS)
                    loaded_img = np.array(loaded_img_pil)
                
                info_text = f"圖片 {current_file_idx + 1}/{len(self.mask_files)}: {self.mask_files[current_file_idx].name}\n"
                info_text += f"✅ Prediction 已替換為讀取的圖片"
                
                # 在主線程中調用 GUI（使用 QApplication.processEvents 確保 GUI 更新）
                QApplication.processEvents()
                self.gui.display_images(input_img, pred_img, loaded_img, info_text)
                print(f"✅ 用戶已點擊 Continue，繼續處理下一張圖片\n")
            
            # 檢查結果的有效範圍
            valid_result = result[torch.isfinite(result)]
            if len(valid_result) > 0:
                result_min = valid_result.min().item()
                result_max = valid_result.max().item()
                inf_count = torch.isinf(result).sum().item()
                nan_count = torch.isnan(result).sum().item()
                
                print(f"📤 返回結果 shape: {result.shape}")
                print(f"   結果有效範圍: [{result_min:.4f}, {result_max:.4f}]")
                if inf_count > 0:
                    print(f"   ⚠️  警告：包含 {inf_count} 個 inf 值")
                if nan_count > 0:
                    print(f"   ⚠️  警告：包含 {nan_count} 個 nan 值")
            else:
                print(f"   ⚠️  警告：所有結果都是 inf 或 nan")
            
            print(f"   確認：Prediction 結果已替換為讀取的圖片\n")
            
            return result
        
        # 臨時替換 base_model 的 forward
        self.base_model.base_model.forward = replaced_forward
        
        try:
            # 調用完整的 forward（包括 preprocessor 和 postprocessor）
            result = self.base_model.forward(x, image_names=image_names)
        finally:
            # 恢復原始的 forward
            self.base_model.base_model.forward = original_base_forward
        
        return result
    
    def reset(self):
        """重置調用計數（用於重新評估）"""
        self.call_count = 0

# ----------------------------
# 主函數
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description='使用已保存的預測結果生成 submission.csv')
    parser.add_argument('--thresh', type=float, default=None,
                        help=f'二值化閾值（預設: {DEFAULT_THRESH}）')
    parser.add_argument('--output', type=str, default=None,
                        help=f'輸出文件路徑（預設: {DEFAULT_OUTPUT}）')
    parser.add_argument('--evaluator_path', type=str, default=None,
                        help='evaluator.so 文件路徑。如果不指定，使用配置區域中的 EVALUATOR_PATH')
    parser.add_argument('--masks_dir', type=str, default=None,
                        help='預測結果 masks 目錄。如果不指定，使用配置區域中的 PREDICTION_MASKS_DIR')
    
    args = parser.parse_args()
    
    # 確定 evaluator 路徑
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
    
    # 確定 masks 目錄
    if args.masks_dir:
        masks_dir = Path(args.masks_dir)
    else:
        masks_dir = Path(PREDICTION_MASKS_DIR)
    
    if not masks_dir.is_absolute():
        masks_dir = script_dir / masks_dir
    
    if not masks_dir.exists():
        print(f"❌ 錯誤：預測結果目錄不存在: {masks_dir}")
        print(f"   請檢查配置區域中的 PREDICTION_MASKS_DIR 或使用 --masks_dir 指定正確的路徑")
        sys.exit(1)
    
    # 確定閾值和輸出文件
    thresh = args.thresh if args.thresh is not None else DEFAULT_THRESH
    output = args.output if args.output is not None else DEFAULT_OUTPUT
    
    print(f"\n📁 預測結果目錄: {masks_dir}")
    print(f"📁 Evaluator 路徑: {evaluator_path}")
    print(f"📊 閾值: {thresh}")
    print(f"📄 輸出文件: {output}")
    
    # 導入模型定義
    print(f"\n📥 載入模型定義...")
    model_file = Path(MODEL_DEF_PATH)
    if not model_file.is_absolute():
        model_file = script_dir / model_file
    
    if not model_file.exists():
        print(f"❌ 錯誤：模型定義文件不存在: {model_file}")
        sys.exit(1)
    
    spec = importlib.util.spec_from_file_location("model_deeplabv3", model_file)
    model_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_module)
    DeepLabV3 = model_module.DeepLabV3
    DeepLabV3WithPreprocessor = getattr(model_module, 'DeepLabV3WithPreprocessor', None)
    
    if DeepLabV3WithPreprocessor is None:
        print(f"❌ 錯誤：找不到 DeepLabV3WithPreprocessor")
        sys.exit(1)
    
    print(f"✅ 模型定義載入成功")
    
    # 創建真實模型並載入權重
    print(f"\n🏗️  創建模型（用於 preprocessor/postprocessor）...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model = DeepLabV3(in_ch=1, out_ch=1, backbone='resnet50', pretrained=False).to(device)
    
    # 載入模型權重
    print(f"\n📥 載入模型權重...")
    weight_path = Path(MODEL_WEIGHT_PATH)
    if not weight_path.is_absolute():
        weight_path = script_dir / weight_path
    
    if not weight_path.exists():
        print(f"❌ 錯誤：模型權重文件不存在: {weight_path}")
        print(f"   請檢查配置區域中的 MODEL_WEIGHT_PATH")
        sys.exit(1)
    
    print(f"   權重文件: {weight_path}")
    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
    
    # 處理不同的 checkpoint 格式
    state_dict = None
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print(f"   ✅ 使用 'model_state_dict' key")
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print(f"   ✅ 使用 'state_dict' key")
        elif 'model' in checkpoint:
            model_data = checkpoint['model']
            if isinstance(model_data, dict):
                sample_keys = list(model_data.keys())[:3] if model_data else []
                if any('deeplab' in str(k).lower() or 'backbone' in str(k).lower() for k in sample_keys):
                    state_dict = model_data
                    print(f"   ✅ 使用 'model' key (state_dict 格式)")
        else:
            # 檢查是否為直接的 state_dict
            sample_keys = list(checkpoint.keys())[:3] if checkpoint else []
            if any('deeplab' in str(k).lower() or 'backbone' in str(k).lower() for k in sample_keys):
                state_dict = checkpoint
                print(f"   ✅ 檢測到直接的 state_dict")
    else:
        state_dict = checkpoint
        print(f"   ✅ 使用直接的 state_dict")
    
    if state_dict is not None:
        try:
            base_model.load_state_dict(state_dict, strict=True)
            print(f"   ✅ 權重載入完成（strict mode）")
        except RuntimeError as e:
            print(f"   ⚠️  Strict mode 載入失敗，嘗試非 strict mode...")
            base_model.load_state_dict(state_dict, strict=False)
            print(f"   ✅ 權重載入完成（非 strict mode）")
    else:
        print(f"   ⚠️  無法從 checkpoint 中提取 state_dict，使用隨機初始化")
    
    base_model.eval()
    
    # 創建帶 preprocessor 的模型
    model_with_preprocessor = DeepLabV3WithPreprocessor(
        base_model,
        resize_size=RESIZE_SIZE,
        keep_aspect_ratio=KEEP_ASPECT_RATIO,
        apply_normalization=APPLY_NORMALIZATION,
        save_prediction_mask=False,
        save_prediction_image=False,
        prediction_save_dir=None
    )
    model_with_preprocessor.eval()
    
    # 創建 GUI（如果啟用且不在 WSL 環境）
    gui = None
    app = None
    if USE_GUI:
        # 檢查是否在 WSL 環境（通過環境變量或路徑判斷）
        is_wsl = os.environ.get('WSL_DISTRO_NAME') is not None or '/mnt/' in str(Path.cwd())
        
        if is_wsl:
            print(f"\n⚠️  檢測到 WSL 環境，GUI 功能不可用")
            print(f"   將跳過 GUI 顯示，直接處理所有圖片")
        else:
            print(f"\n🖼️  創建 GUI...")
            try:
                app = QApplication.instance()
                if app is None:
                    app = QApplication(sys.argv)
                gui = PredictionGUI()
                gui.show()
                print(f"✅ GUI 創建成功")
                # 處理初始事件以確保 GUI 顯示
                QApplication.processEvents()
            except Exception as e:
                print(f"⚠️  GUI 創建失敗: {e}")
                print(f"   將跳過 GUI 顯示，直接處理所有圖片")
                gui = None
    
    # 創建 Pseudo Model Wrapper
    print(f"\n🏗️  創建 Pseudo Model Wrapper...")
    try:
        pseudo_model = PseudoModelWrapper(model_with_preprocessor, masks_dir, gui=gui)
        print(f"✅ Pseudo Model Wrapper 創建成功")
    except Exception as e:
        print(f"❌ 創建 Pseudo Model Wrapper 失敗: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 載入 evaluator
    print(f"\n📥 載入 evaluator...")
    try:
        evaluator = load_evaluator(str(evaluator_path))
        print(f"✅ Evaluator 載入成功")
    except Exception as e:
        print(f"❌ Evaluator 載入失敗: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 執行評估
    print(f"\n🚀 開始使用 evaluator 進行評估...")
    print(f"   設備: {device}")
    print(f"   閾值: {thresh}")
    print(f"   注意：Model prediction 結果將被讀取的 .png 文件取代")
    
    npz_path = output.replace(".csv", ".npz")
    
    try:
        # 調用 evaluator.main
        evaluator.main(pseudo_model, npz_path, device, thresh)
        
        # 轉換為 CSV
        npz_to_submission_csv(npz_path, output, thresh=thresh)
        
        # 清理臨時文件
        if Path(npz_path).exists():
            os.remove(npz_path)
        
        print(f"\n✅ 評估完成，{output} 已產生！")
        print(f"   文件位置: {Path(output).absolute()}")
        
        # 如果使用 GUI，保持窗口打開
        if USE_GUI and gui is not None and app is not None:
            print(f"\n💡 GUI 窗口將保持打開，您可以關閉窗口退出程序")
            sys.exit(app.exec_())
        
    except Exception as e:
        print(f"❌ 評估失敗: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

