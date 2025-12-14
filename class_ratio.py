# -*- coding: utf-8 -*-
"""
Created on Sat Dec  6 20:56:06 2025

@author: huang
"""
import os
import cv2
import numpy as np
from scipy import stats

def analyze_mask_ratios_with_stats(folder_path):
    """
    打開資料夾中的所有二值影像，統計每張圖片 0 和 1 像素的比例，
    並計算這些比例的平均值、標準差、中位數和變異係數。
    """
    IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    
    # 儲存每張圖片的前景 (1) 比例
    foreground_ratios = [] 
    
    # 總像素計數
    total_pixels = 0
    total_foreground_pixels = 0
    total_file_count = 0
    
    print(f"--- 開始處理資料夾: {folder_path} ---")

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(IMAGE_EXTENSIONS):
            image_path = os.path.join(folder_path, filename)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            
            if image is None or image.ndim != 2:
                print(f"無法讀取或格式錯誤的圖片: {filename}")
                continue
            
            total_file_count += 1
            current_total_pixels = image.size
            current_foreground_pixels = np.count_nonzero(image)
            
            total_pixels += current_total_pixels
            total_foreground_pixels += current_foreground_pixels

            # 計算單張圖片的前景 (1) 比例
            ratio_one = current_foreground_pixels / current_total_pixels
            foreground_ratios.append(ratio_one)

    if total_file_count == 0:
        print("資料夾中沒有找到可讀取的圖片。")
        return None
    
    # 將比例列表轉換為 NumPy 陣列方便計算
    ratios_array = np.array(foreground_ratios)
    
    # --- 1. 整體統計 (Total Pixel Count Based) ---
    global_ratio_one = total_foreground_pixels / total_pixels
    global_ratio_zero = 1.0 - global_ratio_one
    
    # --- 2. 分佈統計 (Per-Image Based) ---
    
    # 算術平均數 (Mean)
    mean_ratio = np.mean(ratios_array)
    # 標準差 (Standard Deviation)
    std_dev_ratio = np.std(ratios_array)
    # 中位數 (Median)
    median_ratio = np.median(ratios_array)
    # 變異係數 (Coefficient of Variation)
    # 需檢查平均數是否為 0，避免除以零
    cv_ratio = std_dev_ratio / mean_ratio if mean_ratio != 0 else 0
    
    
    print("--- 統計結果 ---")
    print(f"總圖片數: {total_file_count} 張")
    print("-" * 30)
    
    ## 整體像素統計（用於Loss權重設定）
    print("### 1. 總體像素比例 (用於 Loss Weighting)")
    print(f"  - 前景 (1) 總體比例: **{global_ratio_one:.6f}** (P_1)")
    print(f"  - 背景 (0) 總體比例: **{global_ratio_zero:.6f}** (P_0)")
    print(f"  -> 建議權重 W_1 (W_0=1): **{global_ratio_zero/global_ratio_one:.2f}**")
    
    print("-" * 30)

    ## 單張圖片比例分佈統計（用於評估變異性）
    print("### 2. 每張圖片前景比例分佈統計 (用於評估穩定性)")
    print(f"  - 平均前景比例 (Mean):   **{mean_ratio:.6f}**")
    print(f"  - 標準差 (Std Dev):      **{std_dev_ratio:.6f}**")
    print(f"  - 中位數 (Median):       **{median_ratio:.6f}**")
    print(f"  - 變異係數 (CV):         **{cv_ratio:.4f}**")
    
    return {
        "global_ratio_zero": global_ratio_zero,
        "global_ratio_one": global_ratio_one,
        "mean_ratio_one": mean_ratio,
        "std_dev_ratio_one": std_dev_ratio,
        "median_ratio_one": median_ratio,
        "cv_ratio_one": cv_ratio
    }

# --- 使用範例 ---
# mask_folder = r'C:\Users\USER\Desktop\ML_final\ML_DL_final_utils_data\datasets\masks' 
mask_folder = r'C:\Users\USER\Desktop\ML_final\ML_DL_final_utils_data\unlabel_images\masks' 

stats_result = analyze_mask_ratios_with_stats(mask_folder)

if stats_result:
    print("\n--- 總結分析 ---")
    if stats_result['std_dev_ratio_one'] > 0.1:
        print("💡 警告：前景比例的標準差較大 (> 0.1)，圖片間的不平衡程度差異顯著，訓練時應考慮使用更穩健的損失函數（如 Focal Loss 或 Dice Loss）。")
    else:
        print("✅ 前景比例的標準差較小，資料集的一致性較高。")
        

# --- 開始處理資料夾: C:\Users\USER\Desktop\ML_final\ML_DL_final_utils_data\datasets\masks ---
# --- 統計結果 ---
# 總圖片數: 88 張
# ------------------------------
# ### 1. 總體像素比例 (用於 Loss Weighting)
#   - 前景 (1) 總體比例: **0.719574** (P_1)
#   - 背景 (0) 總體比例: **0.280426** (P_0)
#   -> 建議權重 W_1 (W_0=1): **0.39**
# ------------------------------
# ### 2. 每張圖片前景比例分佈統計 (用於評估穩定性)
#   - 平均前景比例 (Mean):   **0.712084**
#   - 標準差 (Std Dev):      **0.178050**
#   - 中位數 (Median):       **0.767111**
#   - 變異係數 (CV):         **0.2500**

# --- 總結分析 ---
# 💡 警告：前景比例的標準差較大 (> 0.1)，圖片間的不平衡程度差異顯著，訓練時應考慮使用更穩健的損失函數（如 Focal Loss 或 Dice Loss）。

# --- 開始處理資料夾: C:\Users\USER\Desktop\ML_final\ML_DL_final_utils_data\exdataset\masks ---
# --- 統計結果 ---
# 總圖片數: 70 張
# ------------------------------
# ### 1. 總體像素比例 (用於 Loss Weighting)
#   - 前景 (1) 總體比例: **0.090194** (P_1)
#   - 背景 (0) 總體比例: **0.909806** (P_0)
#   -> 建議權重 W_1 (W_0=1): **10.09**
# ------------------------------
# ### 2. 每張圖片前景比例分佈統計 (用於評估穩定性)
#   - 平均前景比例 (Mean):   **0.090194**
#   - 標準差 (Std Dev):      **0.084261**
#   - 中位數 (Median):       **0.067714**
#   - 變異係數 (CV):         **0.9342**

# --- 總結分析 ---
# ✅ 前景比例的標準差較小，資料集的一致性較高。