"""
檢查數據集中 images 和 masks 的對應關係
檢查文件數量、尺寸、文件名匹配等
"""

import os
from pathlib import Path
from PIL import Image
import numpy as np
from collections import defaultdict

def check_dataset(base_dir: str, dataset_name: str = ""):
    """
    檢查數據集的 images 和 masks 目錄
    
    Args:
        base_dir: 數據集根目錄（包含 images 和 masks 子目錄）
        dataset_name: 數據集名稱（用於顯示）
    """
    base_path = Path(base_dir)
    img_dir = base_path / "images"
    mask_dir = base_path / "masks"
    
    print("=" * 80)
    if dataset_name:
        print(f"檢查數據集: {dataset_name}")
    print(f"📁 根目錄: {base_path}")
    print(f"📁 Images 目錄: {img_dir}")
    print(f"📁 Masks 目錄: {mask_dir}")
    print("=" * 80)
    
    # 檢查目錄是否存在
    if not img_dir.exists():
        print(f"❌ Images 目錄不存在: {img_dir}")
        return
    if not mask_dir.exists():
        print(f"❌ Masks 目錄不存在: {mask_dir}")
        return
    
    # 獲取所有圖片文件（支持 PNG 和 TIF）
    img_files = sorted([f for f in img_dir.iterdir() 
                       if f.is_file() and f.suffix.lower() in ['.png', '.tif', '.tiff']])
    mask_files = sorted([f for f in mask_dir.iterdir() 
                        if f.is_file() and f.suffix.lower() in ['.png', '.tif', '.tiff']])
    
    print(f"\n📊 文件統計:")
    print(f"   Images: {len(img_files)} 個文件")
    print(f"   Masks: {len(mask_files)} 個文件")
    
    # 檢查文件對應關係
    print(f"\n🔍 檢查文件對應關係...")
    
    missing_masks = []
    missing_images = []
    size_mismatches = []
    matched_pairs = []
    
    # 檢查每個 image 是否有對應的 mask
    for img_file in img_files:
        img_name = img_file.name
        mask_path = mask_dir / img_name
        
        # 如果直接匹配不存在，嘗試轉換前綴（img_ <-> mask_）
        if not mask_path.exists():
            if img_name.startswith("img_"):
                mask_name = img_name.replace("img_", "mask_", 1)
                mask_path = mask_dir / mask_name
            elif img_name.startswith("mask_"):
                mask_name = img_name.replace("mask_", "img_", 1)
                mask_path = mask_dir / mask_name
        
        if mask_path.exists():
            matched_pairs.append((img_file, mask_path))
            
            # 檢查尺寸是否一致
            try:
                img = Image.open(img_file)
                mask = Image.open(mask_path)
                
                if img.size != mask.size:
                    size_mismatches.append({
                        'image': img_name,
                        'image_size': img.size,
                        'mask_size': mask.size
                    })
            except Exception as e:
                print(f"   ⚠️  無法讀取 {img_name} 或對應的 mask: {e}")
        else:
            missing_masks.append(img_name)
    
    # 檢查每個 mask 是否有對應的 image
    for mask_file in mask_files:
        mask_name = mask_file.name
        img_path = img_dir / mask_name
        
        # 如果直接匹配不存在，嘗試轉換前綴
        if not img_path.exists():
            if mask_name.startswith("mask_"):
                img_name = mask_name.replace("mask_", "img_", 1)
                img_path = img_dir / img_name
            elif mask_name.startswith("img_"):
                img_name = mask_name.replace("img_", "mask_", 1)
                img_path = img_dir / img_name
        
        if not img_path.exists():
            missing_images.append(mask_name)
    
    # 顯示結果
    print(f"\n✅ 匹配成功的對: {len(matched_pairs)}")
    
    if missing_masks:
        print(f"\n❌ 缺少 mask 的 images ({len(missing_masks)} 個):")
        for name in missing_masks[:10]:  # 只顯示前10個
            print(f"   - {name}")
        if len(missing_masks) > 10:
            print(f"   ... 還有 {len(missing_masks) - 10} 個")
    
    if missing_images:
        print(f"\n❌ 缺少 image 的 masks ({len(missing_images)} 個):")
        for name in missing_images[:10]:  # 只顯示前10個
            print(f"   - {name}")
        if len(missing_images) > 10:
            print(f"   ... 還有 {len(missing_images) - 10} 個")
    
    if size_mismatches:
        print(f"\n⚠️  尺寸不一致的對 ({len(size_mismatches)} 個):")
        for item in size_mismatches[:10]:  # 只顯示前10個
            print(f"   - {item['image']}: image={item['image_size']}, mask={item['mask_size']}")
        if len(size_mismatches) > 10:
            print(f"   ... 還有 {len(size_mismatches) - 10} 個")
    
    # 統計圖片尺寸
    print(f"\n📐 圖片尺寸統計:")
    img_sizes = defaultdict(int)
    mask_sizes = defaultdict(int)
    
    for img_file, mask_file in matched_pairs:
        try:
            img = Image.open(img_file)
            mask = Image.open(mask_file)
            img_sizes[img.size] += 1
            mask_sizes[mask.size] += 1
        except:
            pass
    
    if img_sizes:
        print(f"   Images 尺寸分佈:")
        for size, count in sorted(img_sizes.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"     {size[0]}×{size[1]}: {count} 張")
        if len(img_sizes) > 10:
            print(f"     ... 還有 {len(img_sizes) - 10} 種尺寸")
    
    if mask_sizes:
        print(f"   Masks 尺寸分佈:")
        for size, count in sorted(mask_sizes.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"     {size[0]}×{size[1]}: {count} 張")
        if len(mask_sizes) > 10:
            print(f"     ... 還有 {len(mask_sizes) - 10} 種尺寸")
    
    # 檢查 mask 的二值化情況
    print(f"\n🎯 檢查 mask 的二值化情況（隨機抽樣5個）...")
    import random
    sample_pairs = random.sample(matched_pairs, min(5, len(matched_pairs)))
    
    for img_file, mask_file in sample_pairs:
        try:
            mask = Image.open(mask_file).convert("L")
            mask_array = np.array(mask)
            unique_values = np.unique(mask_array)
            print(f"   {mask_file.name}: 唯一值 = {unique_values.tolist()}, "
                  f"範圍 = [{mask_array.min()}, {mask_array.max()}]")
        except Exception as e:
            print(f"   {mask_file.name}: 讀取失敗 - {e}")
    
    print("\n" + "=" * 80)
    return {
        'total_images': len(img_files),
        'total_masks': len(mask_files),
        'matched_pairs': len(matched_pairs),
        'missing_masks': len(missing_masks),
        'missing_images': len(missing_images),
        'size_mismatches': len(size_mismatches)
    }


def main():
    """主函數"""
    import sys
    
    # 設定數據集路徑
    base_dir = Path(__file__).parent
    
    # 檢查兩個數據集
    datasets = [
        ("ML_DL_final_utils_data/datasets", "Dataset 1 (PNG)"),
        ("ML_DL_final_utils_data/exdataset", "Dataset 2 (TIF)")
    ]
    
    results = []
    for dataset_path, dataset_name in datasets:
        full_path = base_dir / dataset_path
        if full_path.exists():
            result = check_dataset(str(full_path), dataset_name)
            if result:
                results.append((dataset_name, result))
        else:
            print(f"\n⚠️  數據集不存在: {full_path}")
    
    # 總結
    if results:
        print("\n" + "=" * 80)
        print("📊 總結:")
        print("=" * 80)
        for dataset_name, result in results:
            print(f"\n{dataset_name}:")
            print(f"  - Images: {result['total_images']}")
            print(f"  - Masks: {result['total_masks']}")
            print(f"  - 匹配成功: {result['matched_pairs']}")
            if result['missing_masks'] > 0:
                print(f"  - ⚠️  缺少 masks: {result['missing_masks']}")
            if result['missing_images'] > 0:
                print(f"  - ⚠️  缺少 images: {result['missing_images']}")
            if result['size_mismatches'] > 0:
                print(f"  - ⚠️  尺寸不一致: {result['size_mismatches']}")


if __name__ == "__main__":
    main()

