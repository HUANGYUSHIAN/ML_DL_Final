"""
刪除不符合條件的圖片和 mask 文件
- 刪除 images 和 masks 尺寸不一致的文件
- 刪除只有 images 或只有 masks 的文件（不是同時擁有的）
"""

import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm

def delete_invalid_files(base_dir: str, dataset_name: str = "", dry_run: bool = True):
    """
    刪除不符合條件的文件
    
    Args:
        base_dir: 數據集根目錄（包含 images 和 masks 子目錄）
        dataset_name: 數據集名稱（用於顯示）
        dry_run: 如果為 True，只顯示會刪除的文件，不實際刪除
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
    if dry_run:
        print("⚠️  模式: DRY RUN（只顯示，不實際刪除）")
    else:
        print("🗑️  模式: 實際刪除")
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
    print(f"\n🔍 檢查文件...")
    
    files_to_delete_img = []
    files_to_delete_mask = []
    size_mismatch_count = 0
    missing_pair_count = 0
    
    # 檢查每個 image 是否有對應的 mask，以及尺寸是否一致
    for img_file in tqdm(img_files, desc="檢查 images"):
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
        
        if not mask_path.exists():
            # 沒有對應的 mask，標記刪除 image
            files_to_delete_img.append(img_file)
            missing_pair_count += 1
        else:
            # 有對應的 mask，檢查尺寸是否一致
            try:
                img = Image.open(img_file)
                mask = Image.open(mask_path)
                
                if img.size != mask.size:
                    # 尺寸不一致，標記刪除兩者
                    files_to_delete_img.append(img_file)
                    files_to_delete_mask.append(mask_path)
                    size_mismatch_count += 1
            except Exception as e:
                # 無法讀取，標記刪除
                print(f"   ⚠️  無法讀取 {img_name}: {e}")
                files_to_delete_img.append(img_file)
                if mask_path.exists():
                    files_to_delete_mask.append(mask_path)
    
    # 檢查每個 mask 是否有對應的 image
    for mask_file in tqdm(mask_files, desc="檢查 masks"):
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
            # 沒有對應的 image，標記刪除 mask
            if mask_file not in files_to_delete_mask:
                files_to_delete_mask.append(mask_file)
                missing_pair_count += 1
    
    # 去重
    files_to_delete_img = list(set(files_to_delete_img))
    files_to_delete_mask = list(set(files_to_delete_mask))
    
    # 顯示結果
    print(f"\n📋 檢查結果:")
    print(f"   - 尺寸不一致的文件對: {size_mismatch_count}")
    print(f"   - 缺少配對的文件: {missing_pair_count}")
    print(f"   - 將刪除的 images: {len(files_to_delete_img)}")
    print(f"   - 將刪除的 masks: {len(files_to_delete_mask)}")
    
    if len(files_to_delete_img) == 0 and len(files_to_delete_mask) == 0:
        print("\n✅ 沒有需要刪除的文件！")
        return
    
    # 顯示將要刪除的文件（前10個）
    if files_to_delete_img:
        print(f"\n🗑️  將刪除的 Images ({len(files_to_delete_img)} 個):")
        for f in files_to_delete_img[:10]:
            print(f"   - {f.name}")
        if len(files_to_delete_img) > 10:
            print(f"   ... 還有 {len(files_to_delete_img) - 10} 個")
    
    if files_to_delete_mask:
        print(f"\n🗑️  將刪除的 Masks ({len(files_to_delete_mask)} 個):")
        for f in files_to_delete_mask[:10]:
            print(f"   - {f.name}")
        if len(files_to_delete_mask) > 10:
            print(f"   ... 還有 {len(files_to_delete_mask) - 10} 個")
    
    # 執行刪除
    if not dry_run:
        print(f"\n🗑️  開始刪除文件...")
        deleted_img = 0
        deleted_mask = 0
        
        for f in tqdm(files_to_delete_img, desc="刪除 images"):
            try:
                f.unlink()
                deleted_img += 1
            except Exception as e:
                print(f"   ❌ 刪除失敗 {f.name}: {e}")
        
        for f in tqdm(files_to_delete_mask, desc="刪除 masks"):
            try:
                f.unlink()
                deleted_mask += 1
            except Exception as e:
                print(f"   ❌ 刪除失敗 {f.name}: {e}")
        
        print(f"\n✅ 刪除完成:")
        print(f"   - 已刪除 images: {deleted_img}/{len(files_to_delete_img)}")
        print(f"   - 已刪除 masks: {deleted_mask}/{len(files_to_delete_mask)}")
    else:
        print(f"\n💡 提示: 這是 DRY RUN 模式，沒有實際刪除文件")
        print(f"   如果要實際刪除，請設置 dry_run=False")


def main():
    """主函數"""
    import argparse
    
    parser = argparse.ArgumentParser(description='刪除不符合條件的圖片和 mask 文件')
    parser.add_argument('--dataset', type=str, default=None,
                        help='數據集路徑（相對於腳本目錄）')
    parser.add_argument('--exdataset', type=str, default=None,
                        help='擴展數據集路徑（相對於腳本目錄）')
    parser.add_argument('--all', action='store_true',
                        help='檢查所有數據集（datasets 和 exdataset）')
    parser.add_argument('--execute', action='store_true',
                        help='實際執行刪除（默認為 dry run）')
    
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent
    
    # 確定要檢查的數據集
    datasets_to_check = []
    
    if args.all:
        # 檢查所有數據集
        datasets_to_check = [
            (base_dir / "ML_DL_final_utils_data" / "datasets", "Dataset 1 (PNG)"),
            (base_dir / "ML_DL_final_utils_data" / "exdataset", "Dataset 2 (TIF)")
        ]
    elif args.dataset:
        datasets_to_check.append((Path(args.dataset), "Custom Dataset"))
    elif args.exdataset:
        datasets_to_check.append((Path(args.exdataset), "Custom ExDataset"))
    else:
        # 默認檢查所有數據集
        datasets_to_check = [
            (base_dir / "ML_DL_final_utils_data" / "datasets", "Dataset 1 (PNG)"),
            (base_dir / "ML_DL_final_utils_data" / "exdataset", "Dataset 2 (TIF)")
        ]
    
    dry_run = not args.execute
    
    # 檢查每個數據集
    for dataset_path, dataset_name in datasets_to_check:
        if dataset_path.exists():
            delete_invalid_files(str(dataset_path), dataset_name, dry_run=dry_run)
            print("\n")
        else:
            print(f"\n⚠️  數據集不存在: {dataset_path}")
    
    if dry_run:
        print("\n" + "=" * 80)
        print("💡 提示: 這是 DRY RUN 模式，沒有實際刪除文件")
        print("   如果要實際刪除，請使用 --execute 參數")
        print("=" * 80)


if __name__ == "__main__":
    main()

