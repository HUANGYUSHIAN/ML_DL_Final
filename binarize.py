"""
二值化工具 - PyQt5 GUI
功能：
- 選擇圖片文件
- 使用滑桿調整二值化閾值 (1-254)
- 實時預覽原圖和處理後的圖片
- 保存處理後的圖片
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QLabel, QSlider, QFileDialog, QMessageBox, QSizePolicy
)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QPixmap, QImage, QFont


class BinarizeWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("圖片二值化工具")
        self.setGeometry(100, 100, 1200, 800)
        
        # 存儲當前圖片和處理後的圖片
        self.original_image = None
        self.processed_image = None
        self.current_image_path = None
        
        # 創建主 widget
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        # 主布局（垂直）
        main_layout = QVBoxLayout()
        main_widget.setLayout(main_layout)
        
        # ========== 控制區域 ==========
        control_layout = QHBoxLayout()
        
        # Browser 按鈕
        self.browse_btn = QPushButton("選擇圖片")
        self.browse_btn.setMinimumHeight(40)
        self.browse_btn.setFont(QFont("Arial", 12))
        self.browse_btn.clicked.connect(self.browse_image)
        control_layout.addWidget(self.browse_btn)
        
        # 閾值標籤
        self.threshold_label = QLabel("閾值: 127")
        self.threshold_label.setMinimumWidth(100)
        self.threshold_label.setFont(QFont("Arial", 12))
        self.threshold_label.setAlignment(Qt.AlignCenter)
        control_layout.addWidget(self.threshold_label)
        
        # 滑桿
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setMinimum(1)
        self.threshold_slider.setMaximum(254)
        self.threshold_slider.setValue(127)
        self.threshold_slider.setTickPosition(QSlider.TicksBelow)
        self.threshold_slider.setTickInterval(50)
        self.threshold_slider.valueChanged.connect(self.on_threshold_changed)
        control_layout.addWidget(self.threshold_slider)
        
        # Save 按鈕
        self.save_btn = QPushButton("保存圖片")
        self.save_btn.setMinimumHeight(40)
        self.save_btn.setFont(QFont("Arial", 12))
        self.save_btn.setEnabled(False)  # 初始狀態禁用
        self.save_btn.clicked.connect(self.save_image)
        control_layout.addWidget(self.save_btn)
        
        main_layout.addLayout(control_layout)
        
        # ========== 圖片顯示區域（使用 Grid Layout） ==========
        grid_layout = QGridLayout()
        
        # 左側：原圖
        original_label_text = QLabel("原圖")
        original_label_text.setFont(QFont("Arial", 14, QFont.Bold))
        original_label_text.setAlignment(Qt.AlignCenter)
        grid_layout.addWidget(original_label_text, 0, 0)
        
        self.original_display = QLabel()
        self.original_display.setMinimumSize(500, 400)
        self.original_display.setAlignment(Qt.AlignCenter)
        self.original_display.setStyleSheet("border: 2px solid gray; background-color: #f0f0f0;")
        self.original_display.setText("請選擇圖片")
        self.original_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        grid_layout.addWidget(self.original_display, 1, 0)
        
        # 右側：處理後的圖片
        processed_label_text = QLabel("處理後的圖片")
        processed_label_text.setFont(QFont("Arial", 14, QFont.Bold))
        processed_label_text.setAlignment(Qt.AlignCenter)
        grid_layout.addWidget(processed_label_text, 0, 1)
        
        self.processed_display = QLabel()
        self.processed_display.setMinimumSize(500, 400)
        self.processed_display.setAlignment(Qt.AlignCenter)
        self.processed_display.setStyleSheet("border: 2px solid gray; background-color: #f0f0f0;")
        self.processed_display.setText("處理後的圖片將顯示在這裡")
        self.processed_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        grid_layout.addWidget(self.processed_display, 1, 1)
        
        # 設置列寬比例
        grid_layout.setColumnStretch(0, 1)
        grid_layout.setColumnStretch(1, 1)
        
        main_layout.addLayout(grid_layout)
        
        # 添加一些間距
        main_layout.addStretch()
    
    def browse_image(self):
        """選擇圖片文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "選擇圖片",
            "",
            "圖片文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;所有文件 (*.*)"
        )
        
        if file_path:
            try:
                # 載入圖片
                self.current_image_path = file_path
                img = Image.open(file_path)
                
                # 轉換為 RGB（如果是 RGBA 或其他格式）
                if img.mode != 'RGB' and img.mode != 'L':
                    img = img.convert('RGB')
                
                # 保存原始圖片
                self.original_image = np.array(img)
                
                # 顯示原圖
                self.display_original_image()
                
                # 處理圖片（使用當前閾值）
                self.process_image()
                
                # 啟用保存按鈕
                self.save_btn.setEnabled(True)
                
            except Exception as e:
                QMessageBox.critical(self, "錯誤", f"無法載入圖片: {str(e)}")
                import traceback
                traceback.print_exc()
    
    def display_original_image(self):
        """顯示原圖"""
        if self.original_image is None:
            return
        
        # 轉換為 QPixmap
        if len(self.original_image.shape) == 2:  # 灰度圖
            height, width = self.original_image.shape
            q_image = QImage(self.original_image.data, width, height, width, QImage.Format_Grayscale8)
        else:  # RGB 圖
            height, width, channels = self.original_image.shape
            bytes_per_line = channels * width
            q_image = QImage(self.original_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(q_image)
        
        # 縮放以適應顯示區域
        scaled_pixmap = pixmap.scaled(
            self.original_display.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.original_display.setPixmap(scaled_pixmap)
    
    def on_threshold_changed(self, value):
        """當閾值改變時更新顯示"""
        self.threshold_label.setText(f"閾值: {value}")
        if self.original_image is not None:
            self.process_image()
    
    def process_image(self):
        """處理圖片（二值化）"""
        if self.original_image is None:
            return
        
        # 獲取當前閾值
        threshold = self.threshold_slider.value()
        
        # 轉換為灰度圖（如果原圖是彩色）
        if len(self.original_image.shape) == 3:
            gray = np.mean(self.original_image, axis=2).astype(np.uint8)
        else:
            gray = self.original_image.copy()
        
        # 二值化
        binary = np.where(gray >= threshold, 255, 0).astype(np.uint8)
        
        # 保存處理後的圖片
        self.processed_image = binary
        
        # 顯示處理後的圖片
        self.display_processed_image()
    
    def display_processed_image(self):
        """顯示處理後的圖片"""
        if self.processed_image is None:
            return
        
        # 轉換為 QPixmap
        height, width = self.processed_image.shape
        q_image = QImage(self.processed_image.data, width, height, width, QImage.Format_Grayscale8)
        pixmap = QPixmap.fromImage(q_image)
        
        # 縮放以適應顯示區域
        scaled_pixmap = pixmap.scaled(
            self.processed_display.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.processed_display.setPixmap(scaled_pixmap)
    
    def save_image(self):
        """保存處理後的圖片"""
        if self.processed_image is None:
            QMessageBox.warning(self, "警告", "沒有可保存的圖片")
            return
        
        # 獲取保存路徑
        if self.current_image_path:
            default_path = Path(self.current_image_path)
            default_name = default_path.stem + "_binary" + default_path.suffix
            default_dir = str(default_path.parent)
        else:
            default_name = "binary_image.png"
            default_dir = ""
        
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存圖片",
            str(Path(default_dir) / default_name),
            "PNG 文件 (*.png);;JPEG 文件 (*.jpg);;所有文件 (*.*)"
        )
        
        if file_path:
            try:
                # 保存圖片
                img = Image.fromarray(self.processed_image, mode='L')
                img.save(file_path)
                QMessageBox.information(self, "成功", f"圖片已保存至:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "錯誤", f"保存圖片失敗: {str(e)}")
                import traceback
                traceback.print_exc()
    
    def resizeEvent(self, event):
        """當窗口大小改變時，重新縮放圖片"""
        super().resizeEvent(event)
        if self.original_image is not None:
            self.display_original_image()
        if self.processed_image is not None:
            self.display_processed_image()


def main():
    app = QApplication(sys.argv)
    window = BinarizeWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

