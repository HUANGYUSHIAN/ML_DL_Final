"""
check_label.py - PyQt5 GUI 用於檢查和刪除 label 圖片

功能：
1. 瀏覽資料夾（包含 /images 和 /masks）
2. 顯示圖片、mask 和標記邊界的圖片
3. 可以切換上一張/下一張
4. 可以刪除不合理的圖片和 mask
"""

import sys
import os
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QLabel, QFileDialog, QMessageBox
)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QPixmap, QImage, QFont


class CheckLabelWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Label 檢查工具")
        self.setGeometry(100, 100, 1400, 900)
        
        # 資料夾路徑
        self.folder_path: Optional[Path] = None
        self.images_dir: Optional[Path] = None
        self.masks_dir: Optional[Path] = None
        
        # 圖片列表和當前索引
        self.image_files: List[Path] = []
        self.current_index: int = -1
        
        # 初始化 UI
        self.init_ui()
    
    def init_ui(self):
        """初始化 UI"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)
        
        # 上方按鈕區域
        button_layout = QHBoxLayout()
        
        # Browse 按鈕
        self.browse_btn = QPushButton("Browse")
        self.browse_btn.setMinimumHeight(40)
        self.browse_btn.setFont(QFont("Arial", 12))
        self.browse_btn.clicked.connect(self.browse_folder)
        button_layout.addWidget(self.browse_btn)
        
        # Prev 按鈕
        self.prev_btn = QPushButton("Prev")
        self.prev_btn.setMinimumHeight(40)
        self.prev_btn.setFont(QFont("Arial", 12))
        self.prev_btn.clicked.connect(self.show_prev)
        self.prev_btn.setEnabled(False)
        button_layout.addWidget(self.prev_btn)
        
        # Next 按鈕
        self.next_btn = QPushButton("Next")
        self.next_btn.setMinimumHeight(40)
        self.next_btn.setFont(QFont("Arial", 12))
        self.next_btn.clicked.connect(self.show_next)
        self.next_btn.setEnabled(False)
        button_layout.addWidget(self.next_btn)
        
        # Delete 按鈕
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setMinimumHeight(40)
        self.delete_btn.setFont(QFont("Arial", 12))
        self.delete_btn.setStyleSheet("background-color: #ff4444; color: white;")
        self.delete_btn.clicked.connect(self.delete_current)
        self.delete_btn.setEnabled(False)
        button_layout.addWidget(self.delete_btn)
        
        # Delete 狀態標籤
        self.delete_status_label = QLabel("")
        self.delete_status_label.setMinimumHeight(40)
        self.delete_status_label.setFont(QFont("Arial", 11))
        self.delete_status_label.setStyleSheet("color: #ff4444;")
        self.delete_status_label.setAlignment(Qt.AlignCenter)
        button_layout.addWidget(self.delete_status_label)
        
        # Output 按鈕
        self.output_btn = QPushButton("Output")
        self.output_btn.setMinimumHeight(40)
        self.output_btn.setFont(QFont("Arial", 12))
        self.output_btn.setStyleSheet("background-color: #44ff44; color: white;")
        self.output_btn.clicked.connect(self.output_current)
        self.output_btn.setEnabled(False)
        button_layout.addWidget(self.output_btn)
        
        # Output 狀態標籤
        self.output_status_label = QLabel("")
        self.output_status_label.setMinimumHeight(40)
        self.output_status_label.setFont(QFont("Arial", 11))
        self.output_status_label.setStyleSheet("color: #44ff44;")
        self.output_status_label.setAlignment(Qt.AlignCenter)
        button_layout.addWidget(self.output_status_label)
        
        button_layout.addStretch()
        main_layout.addLayout(button_layout)
        
        # 下方圖片顯示區域（使用 Grid Layout）
        image_layout = QGridLayout()
        
        # 左側：原始圖片
        self.image_label = QLabel("原始圖片")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px solid #333; background-color: #f0f0f0;")
        self.image_label.setMinimumSize(400, 400)
        image_layout.addWidget(self.image_label, 0, 0)
        
        # 中央：Mask
        self.mask_label = QLabel("Mask")
        self.mask_label.setAlignment(Qt.AlignCenter)
        self.mask_label.setStyleSheet("border: 2px solid #333; background-color: #f0f0f0;")
        self.mask_label.setMinimumSize(400, 400)
        image_layout.addWidget(self.mask_label, 0, 1)
        
        # 右側：標記邊界的圖片
        self.contour_label = QLabel("標記邊界")
        self.contour_label.setAlignment(Qt.AlignCenter)
        self.contour_label.setStyleSheet("border: 2px solid #333; background-color: #f0f0f0;")
        self.contour_label.setMinimumSize(400, 400)
        image_layout.addWidget(self.contour_label, 0, 2)
        
        main_layout.addLayout(image_layout)
        
        # 狀態標籤（顯示當前圖片資訊）
        self.status_label = QLabel("請選擇包含 /images 和 /masks 的資料夾")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setFont(QFont("Arial", 10))
        self.status_label.setStyleSheet("padding: 10px; background-color: #e0e0e0;")
        main_layout.addWidget(self.status_label)
    
    def browse_folder(self):
        """瀏覽資料夾"""
        folder = QFileDialog.getExistingDirectory(self, "選擇包含 /images 和 /masks 的資料夾")
        
        if not folder:
            return
        
        folder_path = Path(folder)
        images_dir = folder_path / "images"
        masks_dir = folder_path / "masks"
        
        # 檢查資料夾是否存在
        if not images_dir.exists():
            QMessageBox.warning(self, "錯誤", f"找不到 images 資料夾: {images_dir}")
            return
        
        if not masks_dir.exists():
            QMessageBox.warning(self, "錯誤", f"找不到 masks 資料夾: {masks_dir}")
            return
        
        self.folder_path = folder_path
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        
        # 列出所有圖片文件
        self.load_image_list()
        
        if len(self.image_files) == 0:
            QMessageBox.warning(self, "警告", "在 images 資料夾中找不到圖片文件")
            return
        
        # 顯示第一張圖片
        self.current_index = 0
        self.show_current_image()
    
    def load_image_list(self):
        """載入圖片列表"""
        self.image_files = []
        
        if not self.images_dir:
            return
        
        # 支援的圖片格式
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        
        # 列出所有圖片文件
        for img_path in sorted(self.images_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in exts:
                # 檢查對應的 mask 是否存在
                mask_path = self.masks_dir / img_path.name
                if mask_path.exists():
                    self.image_files.append(img_path)
    
    def show_current_image(self):
        """顯示當前圖片"""
        if self.current_index < 0 or self.current_index >= len(self.image_files):
            return
        
        img_path = self.image_files[self.current_index]
        mask_path = self.masks_dir / img_path.name
        
        # 檢查文件是否存在
        if not img_path.exists() or not mask_path.exists():
            QMessageBox.warning(self, "錯誤", f"找不到文件: {img_path.name}")
            return
        
        try:
            # 載入原始圖片
            img = Image.open(img_path).convert("RGB")
            img_array = np.array(img)
            
            # 載入 mask
            mask = Image.open(mask_path).convert("L")
            mask_array = np.array(mask)
            
            # 顯示原始圖片
            self.display_image(self.image_label, img_array)
            
            # 顯示 mask（轉為 RGB 以便顯示）
            mask_rgb = np.stack([mask_array, mask_array, mask_array], axis=-1)
            self.display_image(self.mask_label, mask_rgb)
            
            # 顯示標記邊界的圖片
            contour_img = self.draw_contours(img_array.copy(), mask_array)
            self.display_image(self.contour_label, contour_img)
            
            # 更新狀態
            self.status_label.setText(
                f"圖片 {self.current_index + 1}/{len(self.image_files)}: {img_path.name}"
            )
            
            # 更新按鈕狀態
            self.prev_btn.setEnabled(self.current_index > 0)
            self.next_btn.setEnabled(self.current_index < len(self.image_files) - 1)
            self.delete_btn.setEnabled(True)
            self.output_btn.setEnabled(True)
            self.delete_status_label.setText("")
            self.output_status_label.setText("")
            
        except Exception as e:
            QMessageBox.critical(self, "錯誤", f"載入圖片失敗: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def draw_contours(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        在圖片上標記 mask 的邊界（黃色線條）
        標記所有黑白交界處，無論距離多遠
        
        Args:
            img: 原始圖片 (H, W, 3)
            mask: binary mask (H, W)
        
        Returns:
            標記邊界的圖片
        """
        # 確保 mask 是 binary
        if mask.max() > 1:
            mask_binary = (mask > 127).astype(np.uint8) * 255
        else:
            mask_binary = (mask * 255).astype(np.uint8)
        
        # 使用邊緣檢測來標記所有黑白交界處
        # 方法1: 使用形態學梯度來找到所有邊界
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(mask_binary, kernel, iterations=1)
        eroded = cv2.erode(mask_binary, kernel, iterations=1)
        edges = dilated - eroded  # 邊界區域
        
        # 方法2: 同時使用 Canny 邊緣檢測作為補充，確保所有邊界都被標記
        canny_edges = cv2.Canny(mask_binary, 50, 150)
        
        # 合併兩種邊緣檢測結果
        all_edges = cv2.bitwise_or(edges, canny_edges)
        
        # 在圖片上畫黃色邊界線
        contour_img = img.copy()
        
        # 將邊界區域標記為黃色
        # 找到所有邊界像素的位置
        edge_pixels = np.where(all_edges > 0)
        
        # 在這些位置畫黃色線條（使用較粗的線條以確保可見）
        for y, x in zip(edge_pixels[0], edge_pixels[1]):
            # 畫一個小圓點或使用線條
            cv2.circle(contour_img, (x, y), 1, (255, 255, 0), -1)  # 黃色，實心圓點
        
        # 同時使用 findContours 來畫更粗的邊界線（確保所有輪廓都被標記）
        contours, _ = cv2.findContours(
            mask_binary, 
            cv2.RETR_TREE,  # 使用 TREE 模式獲取所有層級的輪廓（包括內部輪廓）
            cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(contour_img, contours, -1, (255, 255, 0), 2)  # 黃色，線寬 2
        
        return contour_img
    
    def display_image(self, label: QLabel, img_array: np.ndarray):
        """
        在 QLabel 中顯示圖片
        
        Args:
            label: QLabel 元件
            img_array: 圖片陣列 (H, W, 3) 或 (H, W)
        """
        # 確保是 uint8
        if img_array.dtype != np.uint8:
            img_array = (img_array * 255).astype(np.uint8) if img_array.max() <= 1.0 else img_array.astype(np.uint8)
        
        # 轉換為 QImage
        if len(img_array.shape) == 2:
            # 灰度圖
            height, width = img_array.shape
            q_image = QImage(img_array.data, width, height, width, QImage.Format_Grayscale8)
        else:
            # RGB 圖
            height, width, channel = img_array.shape
            bytes_per_line = 3 * width
            q_image = QImage(img_array.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        # 轉換為 QPixmap 並縮放以適應 label
        pixmap = QPixmap.fromImage(q_image)
        
        # 縮放以適應 label 大小（保持長寬比）
        label_size = label.size()
        scaled_pixmap = pixmap.scaled(
            label_size.width() - 10, 
            label_size.height() - 10,
            Qt.KeepAspectRatio, 
            Qt.SmoothTransformation
        )
        
        label.setPixmap(scaled_pixmap)
    
    def show_prev(self):
        """顯示上一張圖片"""
        if self.current_index > 0:
            self.current_index -= 1
            self.show_current_image()
    
    def show_next(self):
        """顯示下一張圖片"""
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.show_current_image()
    
    def delete_current(self):
        """刪除當前圖片和 mask"""
        if self.current_index < 0 or self.current_index >= len(self.image_files):
            return
        
        img_path = self.image_files[self.current_index]
        mask_path = self.masks_dir / img_path.name
        
        # 確認刪除
        reply = QMessageBox.question(
            self,
            "確認刪除",
            f"確定要刪除以下文件嗎？\n\n圖片: {img_path.name}\nMask: {mask_path.name}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply != QMessageBox.Yes:
            return
        
        filename = img_path.name
        
        try:
            # 刪除文件
            if img_path.exists():
                img_path.unlink()
            if mask_path.exists():
                mask_path.unlink()
            
            # 從列表中移除
            self.image_files.pop(self.current_index)
            
            # 更新索引
            if self.current_index >= len(self.image_files):
                self.current_index = len(self.image_files) - 1
            
            # 顯示刪除成功訊息
            self.delete_status_label.setText(f"已刪除 {filename}")
            
            # 如果還有圖片，顯示下一張（或上一張）
            if len(self.image_files) > 0:
                if self.current_index < 0:
                    self.current_index = 0
                self.show_current_image()
            else:
                # 沒有圖片了，清空顯示
                self.image_label.clear()
                self.mask_label.clear()
                self.contour_label.clear()
                self.status_label.setText("沒有圖片了")
                self.prev_btn.setEnabled(False)
                self.next_btn.setEnabled(False)
                self.delete_btn.setEnabled(False)
                QMessageBox.information(self, "完成", "所有圖片已刪除")
        
        except Exception as e:
            QMessageBox.critical(self, "錯誤", f"刪除文件失敗: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def output_current(self):
        """輸出當前圖片：生成包含原始圖片、mask 和辨識結果的組合圖表"""
        if self.current_index < 0 or self.current_index >= len(self.image_files):
            return
        
        img_path = self.image_files[self.current_index]
        mask_path = self.masks_dir / img_path.name
        
        # 檢查文件是否存在
        if not img_path.exists() or not mask_path.exists():
            QMessageBox.warning(self, "錯誤", f"找不到文件: {img_path.name}")
            return
        
        try:
            # 載入原始圖片
            img = Image.open(img_path)
            img_array = np.array(img)
            
            # 載入 mask
            mask = Image.open(mask_path).convert("L")
            mask_array = np.array(mask)
            
            # 確保圖片和 mask 尺寸一致
            if img_array.shape[:2] != mask_array.shape[:2]:
                QMessageBox.warning(self, "錯誤", f"圖片和 mask 尺寸不一致: {img_array.shape[:2]} vs {mask_array.shape[:2]}")
                return
            
            # 確保 img_array 是 RGB 格式（用於 draw_contours）
            if len(img_array.shape) == 2:
                # 灰度圖轉換為 RGB
                img_rgb = np.stack([img_array, img_array, img_array], axis=-1)
            else:
                img_rgb = img_array.copy()
            
            # 使用與 GUI 右側欄位完全相同的方法：在原始圖片上標記黃色邊界
            contour_img = self.draw_contours(img_rgb, mask_array)
            
            # 轉換為 PIL Image
            if len(img_array.shape) == 2:
                img_pil = Image.fromarray(img_array, mode='L').convert("RGB")
            else:
                img_pil = Image.fromarray(img_array, mode='RGB')
            mask_pil = Image.fromarray(mask_array, mode='L').convert("RGB")
            result_pil = Image.fromarray(contour_img, mode='RGB')
            
            # 確保三張圖片尺寸一致（取最大尺寸）
            max_width = max(img_pil.width, mask_pil.width, result_pil.width)
            max_height = max(img_pil.height, mask_pil.height, result_pil.height)
            
            # 調整圖片尺寸（保持長寬比，使用白色填充）
            def resize_with_padding(pil_img, target_w, target_h):
                """調整圖片尺寸，保持長寬比，使用白色填充"""
                img_w, img_h = pil_img.size
                scale = min(target_w / img_w, target_h / img_h)
                new_w = int(img_w * scale)
                new_h = int(img_h * scale)
                resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                
                # 創建白色背景
                padded = Image.new("RGB", (target_w, target_h), (255, 255, 255))
                # 將調整後的圖片放在中央
                offset_x = (target_w - new_w) // 2
                offset_y = (target_h - new_h) // 2
                padded.paste(resized, (offset_x, offset_y))
                return padded
            
            img_pil = resize_with_padding(img_pil, max_width, max_height)
            mask_pil = resize_with_padding(mask_pil, max_width, max_height)
            result_pil = resize_with_padding(result_pil, max_width, max_height)
            
            # 水平拼接三張圖片
            total_width = img_pil.width + mask_pil.width + result_pil.width
            total_height = max(img_pil.height, mask_pil.height, result_pil.height)
            
            # 創建組合圖片（白色背景）
            combined_img = Image.new("RGB", (total_width, total_height), (255, 255, 255))
            combined_img.paste(img_pil, (0, 0))
            combined_img.paste(mask_pil, (img_pil.width, 0))
            combined_img.paste(result_pil, (img_pil.width + mask_pil.width, 0))
            
            # 添加標題和標籤
            draw = ImageDraw.Draw(combined_img)
            
            # 嘗試使用較大字體，如果失敗則使用默認字體
            try:
                # 嘗試使用系統字體
                font_size = 40
                try:
                    font = ImageFont.truetype("arial.ttf", font_size)
                except:
                    try:
                        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
                    except:
                        font = ImageFont.load_default()
            except:
                font = ImageFont.load_default()
            
            # 標題（頂部中央）
            title = img_path.name
            title_bbox = draw.textbbox((0, 0), title, font=font)
            title_width = title_bbox[2] - title_bbox[0]
            title_x = (total_width - title_width) // 2
            title_y = 10
            draw.text((title_x, title_y), title, fill=(0, 0, 0), font=font)
            
            # 標籤（每張圖片下方）
            label_y = total_height - 50
            label_font_size = 30
            try:
                try:
                    label_font = ImageFont.truetype("arial.ttf", label_font_size)
                except:
                    try:
                        label_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", label_font_size)
                    except:
                        label_font = ImageFont.load_default()
            except:
                label_font = ImageFont.load_default()
            
            # 左側標籤：原始圖片
            label1 = "原始圖片"
            label1_bbox = draw.textbbox((0, 0), label1, font=label_font)
            label1_width = label1_bbox[2] - label1_bbox[0]
            label1_x = img_pil.width // 2 - label1_width // 2
            draw.text((label1_x, label_y), label1, fill=(0, 0, 0), font=label_font)
            
            # 中間標籤：Mask
            label2 = "Mask"
            label2_bbox = draw.textbbox((0, 0), label2, font=label_font)
            label2_width = label2_bbox[2] - label2_bbox[0]
            label2_x = img_pil.width + mask_pil.width // 2 - label2_width // 2
            draw.text((label2_x, label_y), label2, fill=(0, 0, 0), font=label_font)
            
            # 右側標籤：辨識結果
            label3 = "辨識結果"
            label3_bbox = draw.textbbox((0, 0), label3, font=label_font)
            label3_width = label3_bbox[2] - label3_bbox[0]
            label3_x = img_pil.width + mask_pil.width + result_pil.width // 2 - label3_width // 2
            draw.text((label3_x, label_y), label3, fill=(0, 0, 0), font=label_font)
            
            # 生成輸出文件名：mask<原始檔名>.<原始檔案類型>
            original_name = img_path.stem  # 不含副檔名的檔名
            original_ext = img_path.suffix  # 副檔名（包含 .）
            output_filename = f"mask{original_name}{original_ext}"
            
            # 保存到當前目錄（./）
            output_path = Path(".") / output_filename
            combined_img.save(output_path)
            
            # 顯示成功訊息
            self.output_status_label.setText(f"已輸出: {output_filename}")
            QMessageBox.information(self, "成功", f"組合圖片已保存到:\n{output_path.absolute()}")
            
        except Exception as e:
            QMessageBox.critical(self, "錯誤", f"輸出圖片失敗: {str(e)}")
            import traceback
            traceback.print_exc()


def main():
    app = QApplication(sys.argv)
    window = CheckLabelWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

