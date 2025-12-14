# DeepLabV3 競賽技巧總結與方法比較分析

## 本次競賽使用到的技巧總結

### 1. **模型架構選擇**

#### 1.1 主模型：DeepLabV3
- **選擇原因**：DeepLabV3 是語義分割任務的經典架構，具有強大的特徵提取能力
- **Backbone 選擇**：
  - **ResNet-50**：較輕量，訓練速度快，適合快速迭代
  - **ResNet-101**：更深層，特徵提取能力更強，但訓練時間更長
- **輸入/輸出**：1-channel grayscale 輸入 → 1-channel binary segmentation 輸出
- **關鍵修改**：
  - 修改第一層 Conv2d 從 3-channel 改為 1-channel（將 ImageNet pretrained 權重平均）
  - 修改輸出層從 21-class 改為 1-channel binary segmentation
  - 移除 aux_classifier（僅保留主要輸出）

#### 1.2 Transfer Learning 策略
- **ImageNet Pretrained Weights**：使用 COCO pretrained DeepLabV3 權重作為初始化
- **分層學習率**：
  - 淺層（conv1, layer1）：凍結（lr=0.0）或極小學習率
  - 中層（layer2, layer3）：較小學習率（1e-5）
  - 深層（layer4）：中等學習率（1e-4）
  - Head（ASPP + Classifier）：較大學習率（1e-3）

### 2. **數據處理技巧**

#### 2.1 數據增強（Data Augmentation）
- **基礎幾何變換**：
  - `HorizontalFlip` (p=0.5)：水平翻轉
  - `VerticalFlip` (p=0.5)：垂直翻轉
  - `RandomRotate90` (p=0.5)：90° 倍數旋轉
- **進階幾何變換**：
  - `ShiftScaleRotate`：同時進行平移、縮放、旋轉（shift_limit=0.05-0.15, scale_limit=0.08-0.20, rotate_limit=25-45°）
  - `RandomResizedCrop`：隨機裁剪並縮放（scale=0.6-1.0, ratio=0.8-1.2）
  - `Affine`：仿射變換（平移、旋轉、縮放、剪切）
  - `GridDistortion`：網格扭曲變形（模擬輕微形變）
  - `ElasticTransform`：彈性變形（模擬樣品形變）
- **像素級增強**：
  - `RandomBrightnessContrast`：亮度與對比度調整（模擬不同曝光條件）
  - `CLAHE`：自適應直方圖均衡化（模擬不同對比度增強）
  - `GaussianBlur`：高斯模糊（模擬不同聚焦條件）
  - `GaussNoise`：高斯噪聲（模擬不同儀器噪聲水平）

#### 2.2 數據預處理策略
- **Resize 策略**：
  - **直接 Resize**：強制 resize 到固定尺寸（如 512×512 或 720×720），簡單但可能造成形變
  - **Letterbox Padding**：保持 aspect ratio，使用 zero padding 或 mirror padding 填充
  - **Smart Crop/Padding**：根據影像尺寸動態選擇 crop 或 padding
- **標準化策略**：
  - **0-1 歸一化**：`img / 255.0`（最常用，適合 SEM 灰階影像）
  - **ImageNet 標準化**：`(img - mean) / std`（mean=0.485, std=0.229），但可能不適合 SEM 影像
- **多數據集處理**：
  - 合併多個數據集（datasets + exdataset）
  - 根據數據集來源使用加權 loss 平衡前景比例差異
  - 使用 dataset_id 標記數據來源

### 3. **訓練技巧**

#### 3.1 Loss Function
- **組合 Loss**：BCE + Dice Loss (0.5:0.5)
  - **BCE (Binary Cross Entropy)**：標準二分類損失
  - **Dice Loss**：專門針對分割任務，處理類別不平衡問題
- **加權 Loss**：
  - 根據數據集來源調整前景權重（pos_weight）
  - 根據前景比例計算權重：`W_1 = (1 - foreground_ratio) / foreground_ratio`

#### 3.2 優化器與學習率
- **優化器**：AdamW（weight decay=1e-4 或 1e-3）
- **學習率調度**：
  - **CosineAnnealingLR**：餘弦退火，平滑降低學習率
  - **StepLR**：階梯式降低學習率
- **初始學習率**：1e-4（從頭訓練）或 5e-5（fine-tuning）

#### 3.3 正則化與過擬合控制
- **Weight Decay**：1e-4（標準）或 1e-3（較強正則化）
- **Early Stopping**：
  - 基於 mIOU 改善（patience=15）
  - 基於 val_loss 改善
  - 設置最小改善閾值（min_delta）

#### 3.4 訓練策略
- **Validation Split**：0.15-0.2（15-20% 作為驗證集）
- **Batch Size**：4-8（根據 GPU 記憶體調整）
- **Epochs**：20-100（根據 early stopping 動態調整）
- **恢復訓練**：
  - 保存完整 checkpoint（包含 optimizer, scheduler 狀態）
  - 支持從 `last.pth` 恢復訓練

### 4. **模型保存與評估策略**

#### 4.1 模型保存策略
- **完整 Checkpoint**：保存 model, optimizer, scheduler, epoch, best_val 等（用於恢復訓練，約 450MB）
- **僅權重版本**：只保存 `model.state_dict()`（用於推理，約 150MB）
- **多版本保存**：
  - 保存所有 val_loss 改善的模型
  - 限制保存數量（MAX_SAVED_MODELS=10-30）
  - 自動刪除最舊的模型以釋放空間

#### 4.2 評估指標
- **Validation Loss**：BCE + Dice Loss
- **mIOU (mean Intersection over Union)**：主要評估指標
- **關鍵發現**：val_loss 最低 ≠ mIOU 最高，需要實際測試多個 checkpoint

### 5. **進階技巧嘗試**

#### 5.1 Semi-Supervised Learning (SSL)
- 使用 pseudo label 擴充訓練數據
- 合併正確 label 和 pseudo label 數據集
- 使用平衡權重處理數據量差異

#### 5.2 多數據集訓練
- 合併不同來源的數據集
- 使用加權 loss 平衡前景比例差異
- 考慮數據分布一致性

#### 5.3 不同輸入尺寸
- **512×512**：標準尺寸，訓練速度快
- **720×720**：更高解析度，保留更多細節
- **長方形輸入**：(512, 640) 等，適應不同影像比例

### 6. **關鍵經驗教訓**

1. **Augmentation 強度平衡**：過強可能破壞語義結構，過弱無法模擬 domain shift
2. **數據分布一致性**：validation set 與 test set 分布差異會導致性能落差
3. **Loss 與指標不一致**：val_loss 和 mIOU 可能不一致，需要實際測試
4. **標準化策略**：ImageNet 標準化可能不適合 SEM 灰階影像
5. **Pseudo Label 品質**：品質不佳的 pseudo label 反而會降低性能
6. **數據量重要性**：88 張數據可能不足以充分學習多樣性

---

## 方法差異總結

## 方法差異總結

### 1. **Aug1 (mIOU: 0.75400)**
採用最激進的 data augmentation 策略，包含多種複雜幾何變換：
- **幾何變換**：`ShiftScaleRotate` (shift_limit=0.15, scale_limit=0.20, rotate_limit=45°)
- **進階變換**：`Affine`、`GridDistortion`、`ElasticTransform` 等非線性變形
- **裁剪策略**：`RandomResizedCrop` (scale=0.6-1.0, ratio=0.8-1.2)
- **特點**：模擬 SEM 影像的各種拍攝角度、距離變化與樣品形變

### 2. **Aug2 (mIOU: 0.75006)**
與 Aug1 類似，但 augmentation 參數可能略有調整，整體策略相近。

### 3. **Aug3 (mIOU: 0.70865)**
**降低 augmentation 強度**以避免過度變換：
- `ShiftScaleRotate`: scale_limit 降至 0.08，rotate_limit 降至 25°
- `RandomResizedCrop`: scale 從 (0.7, 1.0) 提高到 (0.75, 1.0)，減少裁剪範圍
- `GaussianBlur` 和 `GaussNoise` 概率降至 0.2
- **失敗原因**：過度保守的 augmentation 可能導致泛化能力不足，無法有效模擬 test set 的 domain shift

### 4. **Crop (mIOU: 0.75431)**
採用 **smart crop/padding** 策略，保持 aspect ratio：
- 使用 `smart_crop_or_pad` 函數，根據影像尺寸動態選擇 crop 或 mirror padding
- 訓練時使用 random crop，驗證時使用 center crop
- **特點**：避免強制 resize 造成的形變，保持原始影像比例

### 5. **Trans (mIOU: 0.80→0.69)**
採用 **transfer learning** 與分層學習率策略：
- **Transfer Learning**：使用 ImageNet pretrained weights，凍結淺層 (conv1, layer1)
- **分層學習率**：淺層 0.0（凍結）、中層 1e-5、深層 1e-4、head 1e-3
- **正則化**：`weight_decay=1e-3`（較強）
- **Early Stopping**：patience=15，基於 mIOU 改善
- **強化 Augmentation**：`RandomBrightnessContrast`、`CLAHE`、`ElasticTransform` 等
- **失敗原因**：可能因過度正則化或 validation set 與 test set 分布差異導致泛化能力下降

## 可能失敗原因分析

1. **Aug3**：Augmentation 強度不足，無法有效模擬 test set 的 domain shift，導致泛化能力差
2. **Trans**：雖然使用 transfer learning 與強正則化，但可能因 validation set 與 black box test set 分布不一致，導致 validation 表現好但 test 表現差（0.80→0.69 的落差）
3. **Aug1/Aug2**：激進的 augmentation 可能破壞影像的語義結構，特別是 `ElasticTransform` 和 `GridDistortion` 對 SEM 泡泡影像可能過於強烈
4. **Crop**：保持 aspect ratio 的策略較為保守，可能無法充分利用數據增強提升泛化能力

## 本地訓練腳本嘗試（train1.py, train2.py, train3_SSL.py）

### 6. **train1.py - 基礎訓練腳本**
嘗試的改進方法：
- **標準 Augmentation**：HorizontalFlip, VerticalFlip, RandomRotate90, ShiftScaleRotate, RandomResizedCrop, GaussianBlur, GaussNoise
- **單一數據集訓練**：僅使用 `datasets` 目錄（88 張 PNG 圖片）
- **ImageNet Pretrained**：使用 ResNet-50 backbone 的 ImageNet pretrained weights
- **標準 Loss**：BCE + Dice loss (0.5:0.5)
- **失敗原因**：數據量過少（僅 88 張），無法充分學習 SEM 泡泡的多樣性，容易過擬合

### 7. **train2.py - 多數據集合併訓練**
嘗試的改進方法：
- **合併兩個數據集**：`datasets` (88 張 PNG) + `exdataset` (70 張 TIF)
- **保持 Aspect Ratio**：使用 `letterbox_padding` 保持原始長寬比，避免強制 resize 造成形變
- **ImageNet 標準化**：使用 ImageNet mean/std (mean=0.485, std=0.229) 進行標準化
- **加權 Loss**：根據數據集來源使用不同權重（dataset: 0.39, exdataset: 10.09），平衡前景比例差異
- **長方形輸入**：支持 (512, 640) 長方形輸入，適應不同影像比例
- **失敗原因**：
  1. ImageNet 標準化可能不適合 SEM 灰階影像（ImageNet 是 RGB 三通道的統計值）
  2. 兩個數據集的前景比例差異極大（0.72 vs 0.09），即使使用加權 loss 仍難以平衡
  3. letterbox padding 引入的 zero padding 區域可能干擾模型學習邊界特徵

### 8. **train3_SSL.py - Semi-Supervised Learning**
嘗試的改進方法：
- **Semi-Supervised Learning**：合併正確 label (88 張) 和 pseudo label (213 張) 進行訓練
- **預訓練權重**：從最佳模型載入權重進行 fine-tuning
- **恢復訓練機制**：支持從 `last.pth` 恢復完整訓練狀態（optimizer, scheduler 等）
- **加權 Loss + 平衡權重**：根據數據集來源調整 loss weight，並考慮數據量差異（label: 1.0, pseudo: 0.413）
- **LR Scheduler**：使用 CosineAnnealingLR 或 StepLR 動態調整學習率
- **不使用 ImageNet 標準化**：僅使用 `div_(255.0)` 歸一化到 [0,1]
- **失敗原因**：
  1. Pseudo label 的品質可能不佳，引入大量噪聲標籤反而降低模型性能
  2. 正確 label 和 pseudo label 的數據分布可能不一致，強行合併可能導致模型混淆
  3. 平衡權重設置（0.413）可能過低，無法充分利用 pseudo label 的數據量優勢
  4. Fine-tuning 的學習率（5e-5）可能過小，無法有效適應新數據

## 可能失敗原因分析

1. **Aug3**：Augmentation 強度不足，無法有效模擬 test set 的 domain shift，導致泛化能力差
2. **Trans**：雖然使用 transfer learning 與強正則化，但可能因 validation set 與 black box test set 分布不一致，導致 validation 表現好但 test 表現差（0.80→0.69 的落差）
3. **Aug1/Aug2**：激進的 augmentation 可能破壞影像的語義結構，特別是 `ElasticTransform` 和 `GridDistortion` 對 SEM 泡泡影像可能過於強烈
4. **Crop**：保持 aspect ratio 的策略較為保守，可能無法充分利用數據增強提升泛化能力
5. **train1**：數據量過少（88 張），無法充分學習 SEM 泡泡的多樣性
6. **train2**：ImageNet 標準化不適合 SEM 灰階影像，兩個數據集分布差異過大難以平衡
7. **train3_SSL**：Pseudo label 品質可能不佳，引入噪聲標籤反而降低性能

## 建議

平衡 augmentation 強度與影像語義保持，考慮使用 `Aug1` 的幾何變換但降低非線性變形強度，或採用 `Trans` 的 transfer learning 策略但調整正則化強度與 validation set 劃分策略。對於多數據集訓練，應先分析數據分布一致性，避免強行合併差異過大的數據集。Pseudo label 的使用需要嚴格品質控制，避免引入過多噪聲。

