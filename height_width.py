# -*- coding: utf-8 -*-
"""
Created on Sat Dec  6 15:44:44 2025

@author: huang
"""

import os
import numpy as np
from PIL import Image

folder = r'C:\Users\USER\Desktop\ML_final\ML_DL_final_utils_data\datasets\masks' 
# folder = r'C:\Users\USER\Desktop\ML_final\ML_DL_final_utils_data\exdataset\masks' 

size_typ = {}
widths = []
heights = []

max_w, max_h = 0, 0
min_w, min_h = float("inf"), float("inf")

max_img = None
min_img = None

allowed_ext = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

for filename in os.listdir(folder):
    if not filename.lower().endswith(allowed_ext):
        continue
    
    img_path = os.path.join(folder, filename)

    try:
        with Image.open(img_path) as img:
            w, h = img.size
    except:
        print(f"⚠ 無法讀取: {filename}")
        continue
    
    key = f"{w}-{h}"
    
    if key not in size_typ:
        size_typ[key] = 1
    else:
        size_typ[key] += 1
        
    # 記錄尺寸
    widths.append(w)
    heights.append(h)

    # 更新最大
    if w * h > max_w * max_h:
        max_w, max_h = w, h
        max_img = filename

    # 更新最小
    if w * h < min_w * min_h:
        min_w, min_h = w, h
        min_img = filename

# 轉成 numpy 計算統計值
widths = np.array(widths)
heights = np.array(heights)

print("===== 結果 =====")

print(f"📌 最大圖片: {max_img}, size = {max_w} x {max_h}")
print(f"📌 最小圖片: {min_img}, size = {min_w} x {min_h}")

print("\n===== 統計資訊 =====")
print(f"平均寬度: {widths.mean():.2f}")
print(f"平均高度: {heights.mean():.2f}")

print(f"寬度標準差: {widths.std():.2f}")
print(f"高度標準差: {heights.std():.2f}")

print(f"總影像數量: {len(widths)}")
print(size_typ)

# ===== 結果 =====
# 📌 最大圖片: 06.png, size = 1280 x 1024
# 📌 最小圖片: 01.png, size = 1024 x 943

# ===== 統計資訊 =====
# 平均寬度: 1181.09
# 平均高度: 953.56
# 寬度標準差: 124.65
# 高度標準差: 42.16
# 總影像數量: 88
# {'1024-943': 34, '1280-1024': 15, '1280-895': 3, '1280-892': 1, '1280-901': 2, '1280-960': 28, '1280-847': 4, '1280-844': 1}

# ===== 結果 =====
# 📌 最大圖片: mask_400W.tif, size = 1280 x 960
# 📌 最小圖片: mask_400W.tif, size = 1280 x 960

# ===== 統計資訊 =====
# 平均寬度: 1280.00
# 平均高度: 960.00
# 寬度標準差: 0.00
# 高度標準差: 0.00
# 總影像數量: 70
# {'1280-960': 70}