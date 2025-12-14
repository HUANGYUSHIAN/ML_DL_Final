"""
train_helper.py - 訓練輔助功能
包含 CSV 記錄、圖表繪製等功能
"""
import sys
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import make_interp_spline
from typing import List, Tuple

# 添加 ML_DL_final_utils_data 路徑到 sys.path
base_path = Path(__file__).parent / "ML_DL_final_utils_data"
sys.path.insert(0, str(base_path))
from utils.utils import iou_score

def compute_miou(model, dataloader, device, thresh=0.5):
    """
    計算驗證集的平均 IoU (mIOU)
    
    Args:
        model: PyTorch 模型
        dataloader: 驗證集 DataLoader
        device: 設備
        thresh: 二值化閾值
        
    Returns:
        平均 IoU 值
    """
    model.eval()
    ious = []
    
    with torch.no_grad():
        for batch in dataloader:
            # 處理不同的數據格式
            if len(batch) == 3:
                img, mask, _ = batch
            elif len(batch) == 4:
                img, mask, _, _ = batch  # (img, mask, name, dataset_id)
            else:
                raise ValueError(f"Unexpected batch format: {len(batch)} elements")
            
            img = img.to(device)
            mask = mask.to(device)
            
            # 前向傳播
            logits = model(img)
            probs = torch.sigmoid(logits)
            
            # 轉換為 numpy 並二值化
            pred = (probs.cpu().numpy() > thresh).astype(np.uint8)
            gt = mask.cpu().numpy().astype(np.uint8)
            
            # 計算每個樣本的 IoU
            for i in range(pred.shape[0]):
                pred_i = pred[i, 0]  # [H, W]
                gt_i = gt[i, 0]      # [H, W]
                iou = iou_score(pred_i, gt_i)
                ious.append(iou)
    
    # 返回平均 IoU
    return np.mean(ious) if ious else 0.0

class TrainingLogger:
    """訓練日誌記錄器"""
    
    def __init__(self, csv_path: str, model_save_dir: str):
        """
        初始化訓練日誌記錄器
        
        Args:
            csv_path: CSV 文件保存路徑
            model_save_dir: 模型保存目錄
        """
        self.csv_path = Path(csv_path)
        self.model_save_dir = Path(model_save_dir)
        
        # 確保目錄存在
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化記錄列表
        self.records = []
        
        # 創建 CSV 文件並寫入標題
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_miou'])
    
    def log(self, epoch: int, train_loss: float, val_loss: float, val_miou: float):
        """
        記錄一個 epoch 的訓練結果
        
        Args:
            epoch: epoch 編號
            train_loss: 訓練損失
            val_loss: 驗證損失
            val_miou: 驗證 mIOU
        """
        self.records.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_miou': val_miou
        })
        
        # 追加到 CSV 文件
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, val_loss, val_miou])
    
    def save_model(self, model, epoch: int, train_loss: float, val_loss: float, val_miou: float):
        """
        保存模型權重
        
        Args:
            model: PyTorch 模型
            epoch: epoch 編號
            train_loss: 訓練損失
            val_loss: 驗證損失
            val_miou: 驗證 mIOU
            
        Returns:
            保存的文件路徑
        """
        # 文件名格式: <epoch>_<val_loss>_<mIOU>.pth (全部數字)
        # 使用固定小數位數確保文件名一致
        filename = f"{epoch}_{val_loss:.6f}_{val_miou:.6f}.pth"
        filepath = self.model_save_dir / filename
        
        # 只保存權重和必要的資訊（用於預測）
        torch.save({
            'model_state_dict': model.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_miou': val_miou,
        }, filepath)
        
        return filepath
    
    def plot_training_curves(self, output_path: str = None):
        """
        繪製訓練曲線圖
        - 左側 Y 軸：train_loss 和 val_loss
        - 右側 Y 軸：val_miou
        - X 軸：epoch
        - 使用平滑曲線（趨勢擬合）
        
        Args:
            output_path: 輸出圖片路徑，如果為 None 則保存到 CSV 同目錄
        """
        if len(self.records) == 0:
            print("⚠️ 沒有記錄可繪製")
            return
        
        epochs = [r['epoch'] for r in self.records]
        train_losses = [r['train_loss'] for r in self.records]
        val_losses = [r['val_loss'] for r in self.records]
        val_mious = [r['val_miou'] for r in self.records]
        
        # 創建圖形和雙 Y 軸
        fig, ax1 = plt.subplots(figsize=(14, 8))
        
        # 左側 Y 軸：Loss
        color1 = 'tab:blue'
        color2 = 'tab:red'
        ax1.set_xlabel('Epoch', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Loss', fontsize=14, fontweight='bold', color='black')
        
        # 平滑曲線（使用樣條插值）
        if len(epochs) > 3:
            # 創建更密集的點用於平滑
            epochs_smooth = np.linspace(min(epochs), max(epochs), 300)
            
            # 訓練損失平滑
            spline_train = make_interp_spline(epochs, train_losses, k=min(3, len(epochs)-1))
            train_losses_smooth = spline_train(epochs_smooth)
            
            # 驗證損失平滑
            spline_val = make_interp_spline(epochs, val_losses, k=min(3, len(epochs)-1))
            val_losses_smooth = spline_val(epochs_smooth)
            
            # 繪製平滑曲線
            ax1.plot(epochs_smooth, train_losses_smooth, color=color1, linewidth=2.5, 
                    label='Training Loss', alpha=0.8)
            ax1.plot(epochs_smooth, val_losses_smooth, color=color2, linewidth=2.5, 
                    label='Validation Loss', alpha=0.8)
            
            # 繪製原始數據點（較小）
            ax1.scatter(epochs, train_losses, color=color1, s=30, alpha=0.5, zorder=5)
            ax1.scatter(epochs, val_losses, color=color2, s=30, alpha=0.5, zorder=5)
        else:
            # 數據點太少，直接繪製
            ax1.plot(epochs, train_losses, color=color1, linewidth=2.5, 
                    marker='o', label='Training Loss', markersize=6)
            ax1.plot(epochs, val_losses, color=color2, linewidth=2.5, 
                    marker='s', label='Validation Loss', markersize=6)
        
        ax1.tick_params(axis='y', labelcolor='black')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(loc='upper left', fontsize=12)
        
        # 右側 Y 軸：mIOU
        ax2 = ax1.twinx()
        color3 = 'tab:green'
        ax2.set_ylabel('mIOU', fontsize=14, fontweight='bold', color=color3)
        
        # mIOU 平滑曲線
        if len(epochs) > 3:
            spline_miou = make_interp_spline(epochs, val_mious, k=min(3, len(epochs)-1))
            val_mious_smooth = spline_miou(epochs_smooth)
            
            ax2.plot(epochs_smooth, val_mious_smooth, color=color3, linewidth=2.5, 
                    label='Validation mIOU', alpha=0.8, linestyle='--')
            ax2.scatter(epochs, val_mious, color=color3, s=30, alpha=0.5, zorder=5)
        else:
            ax2.plot(epochs, val_mious, color=color3, linewidth=2.5, 
                    marker='^', label='Validation mIOU', markersize=6, linestyle='--')
        
        ax2.tick_params(axis='y', labelcolor=color3)
        ax2.legend(loc='upper right', fontsize=12)
        
        # 設置標題
        plt.title('Training Progress: Loss and mIOU', fontsize=16, fontweight='bold', pad=20)
        
        # 調整佈局
        fig.tight_layout()
        
        # 保存圖片
        if output_path is None:
            output_path = self.csv_path.parent / "training_curves.png"
        else:
            output_path = Path(output_path)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ 訓練曲線圖已保存至: {output_path}")
    
    def get_best_metrics(self) -> Tuple[int, float, float, float]:
        """
        獲取最佳指標
        
        Returns:
            (best_epoch, best_train_loss, best_val_loss, best_val_miou)
        """
        if len(self.records) == 0:
            return None, None, None, None
        
        # 最佳 val_loss（最小）
        best_val_loss_idx = min(range(len(self.records)), 
                                key=lambda i: self.records[i]['val_loss'])
        best_val_loss_record = self.records[best_val_loss_idx]
        
        # 最佳 val_miou（最大）
        best_val_miou_idx = max(range(len(self.records)), 
                               key=lambda i: self.records[i]['val_miou'])
        best_val_miou_record = self.records[best_val_miou_idx]
        
        return (
            best_val_loss_record['epoch'],
            best_val_loss_record['train_loss'],
            best_val_loss_record['val_loss'],
            best_val_miou_record['val_miou']
        )

