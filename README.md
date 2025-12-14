# DeepLabV3 SEM 泡泡分割競賽專案

本專案使用 DeepLabV3 模型進行 SEM（掃描電子顯微鏡）影像中的泡泡分割任務。

## 📋 目錄

- [環境要求](#環境要求)
- [專案結構](#專案結構)
- [檔案功能說明](#檔案功能說明)
- [使用流程](#使用流程)
- [快速開始](#快速開始)

## 🔧 環境要求

### Python 版本
- Python 3.8+

### 主要依賴套件
```bash
torch>=1.10.0
torchvision>=0.11.0
albumentations>=1.0.0
opencv-python>=4.5.0
numpy>=1.20.0
Pillow>=8.0.0
tqdm>=4.60.0
matplotlib>=3.3.0
PyQt5>=5.15.0  # 僅用於 check_label.py
scipy>=1.7.0
```

### 安裝依賴
```bash
pip install torch torchvision albumentations opencv-python numpy Pillow tqdm matplotlib PyQt5 scipy
```

## 📁 專案結構

```
ML_final/
├── ML_DL_final_utils_data/          # 數據集和工具目錄
│   ├── datasets/                    # 訓練數據集（images + masks）
│   ├── exdataset/                   # 擴展數據集
│   ├── unlabel_images/              # 無標籤圖片（用於 pseudo label）
│   └── utils/                       # 工具函數（包含 evaluator）
├── train0/                          # 訓練結果目錄
│   └── *.pth                        # 訓練好的模型權重
├── models/                          # 模型保存目錄
├── outputs/                         # 訓練輸出（CSV、圖表）
├── model(DeepLabV3).py             # DeepLabV3 模型定義
├── train_helper.py                 # 訓練輔助函數
├── train1.py                       # 基礎訓練腳本
├── train2.py                       # 多數據集合併訓練
├── train3_SSL.py                  # Semi-Supervised Learning 訓練
├── train4_SSL.py                  # SSL 訓練（進階版本）
├── eval_model.py                   # 模型評估與生成 submission.csv
├── pseudo_pred.py                  # 生成 pseudo label
├── pseudo_eval.py                  # 評估 pseudo label 品質
├── check_label.py                  # GUI 工具：檢查和刪除 label
├── class_ratio.py                  # 統計前景/背景比例
├── height_width.py                 # 統計圖片尺寸
├── check_equal.py                  # 檢查圖片和 mask 尺寸是否一致
├── binarize.py                     # 將 mask 二值化
├── delete.py                       # 批量刪除工具
└── README.md                       # 本文件
```

## 📄 檔案功能說明

### 🏗️ 模型定義

#### `model(DeepLabV3).py`
- **功能**：定義 DeepLabV3 模型架構
- **主要類別**：`DeepLabV3`
- **特點**：
  - 支持 ResNet-50/101 backbone
  - 1-channel grayscale 輸入 → 1-channel binary segmentation 輸出
  - 支持 ImageNet pretrained weights
  - 可選的分層學習率設置

### 🚀 訓練腳本

#### `train1.py` - 基礎訓練腳本
- **功能**：單一數據集訓練
- **使用場景**：快速測試模型或小數據集訓練
- **特點**：
  - 使用 `datasets` 目錄（88 張 PNG 圖片）
  - 標準 augmentation
  - ImageNet pretrained weights
  - 自動保存訓練日誌和模型

**使用方式**：
```bash
python train1.py
```

#### `train2.py` - 多數據集合併訓練
- **功能**：合併多個數據集進行訓練
- **使用場景**：需要利用多個來源的數據
- **特點**：
  - 合併 `datasets` (88 張 PNG) + `exdataset` (70 張 TIF)
  - 保持 aspect ratio（letterbox padding）
  - ImageNet 標準化
  - 根據數據集來源使用加權 loss
  - 支持長方形輸入（如 512×640）

**使用方式**：
```bash
python train2.py
```

#### `train3_SSL.py` - Semi-Supervised Learning
- **功能**：使用 pseudo label 進行半監督學習
- **使用場景**：有大量無標籤數據時擴充訓練集
- **特點**：
  - 合併正確 label (88 張) 和 pseudo label (213 張)
  - 從預訓練模型載入權重進行 fine-tuning
  - 支持恢復訓練（從 `last.pth`）
  - LR scheduler（CosineAnnealingLR 或 StepLR）
  - 加權 loss + 平衡權重

**使用方式**：
```bash
python train3_SSL.py
```

#### `train4_SSL.py` - SSL 訓練（進階版本）
- **功能**：train3_SSL.py 的進階版本
- **使用場景**：需要更複雜的 SSL 策略時

**使用方式**：
```bash
python train4_SSL.py
```

### 🛠️ 訓練輔助工具

#### `train_helper.py`
- **功能**：訓練過程中的輔助功能
- **主要功能**：
  - `TrainingLogger`：記錄訓練過程到 CSV
  - `compute_miou`：計算驗證集的 mIOU
  - `plot_training_curves`：繪製訓練曲線圖
  - 模型保存與載入

### 📊 評估與預測

#### `eval_model.py`
- **功能**：載入訓練好的模型並生成 `submission.csv`
- **使用場景**：模型訓練完成後進行最終評估
- **特點**：
  - 自動尋找最新模型或指定模型路徑
  - 使用 Linux 版本的 evaluator 執行評估
  - 生成符合競賽格式的 submission.csv
- **注意**：需要在 WSL Ubuntu 環境下執行

**使用方式**：
```bash
# 在 WSL Ubuntu 環境下
source venv_wsl/bin/activate
python eval_model.py [--model_path MODEL_PATH] [--thresh THRESHOLD]
```

**參數**：
- `--model_path`：模型權重文件路徑（可選，預設自動尋找）
- `--thresh`：二值化閾值（預設 0.5）

#### `pseudo_pred.py`
- **功能**：對無標籤圖片生成 pseudo label
- **使用場景**：需要擴充訓練數據時
- **特點**：
  - 載入訓練好的模型
  - 對 `unlabel_images` 進行預測
  - 使用較高閾值（預設 0.65）確保 pseudo label 品質
  - 保存 binary mask 到指定目錄

**使用方式**：
```bash
python pseudo_pred.py [--model_path MODEL_PATH] [--thresh THRESHOLD]
```

#### `pseudo_eval.py`
- **功能**：評估 pseudo label 的品質
- **使用場景**：生成 pseudo label 後檢查品質
- **特點**：
  - 計算 pseudo label 的統計資訊
  - 可視化 pseudo label 結果

**使用方式**：
```bash
python pseudo_eval.py
```

### 🔍 數據檢查與分析工具

#### `check_label.py`
- **功能**：PyQt5 GUI 工具，用於檢查和刪除 label 圖片
- **使用場景**：數據清理階段
- **功能**：
  - 瀏覽資料夾（包含 /images 和 /masks）
  - 顯示圖片、mask 和標記邊界的圖片
  - 切換上一張/下一張
  - 刪除不合理的圖片和 mask

**使用方式**：
```bash
python check_label.py
```

#### `class_ratio.py`
- **功能**：統計 mask 中前景（1）和背景（0）的比例
- **使用場景**：了解數據集的類別不平衡情況
- **輸出**：
  - 每張圖片的前景比例
  - 平均值、標準差、中位數、變異係數
  - 整體前景比例

**使用方式**：
```bash
python class_ratio.py
# 在程式中指定資料夾路徑
```

#### `height_width.py`
- **功能**：統計圖片的高度和寬度
- **使用場景**：了解數據集的尺寸分布
- **輸出**：
  - 每張圖片的尺寸
  - 最大、最小、平均尺寸

**使用方式**：
```bash
python height_width.py
# 在程式中指定資料夾路徑
```

#### `check_equal.py`
- **功能**：檢查圖片和對應 mask 的尺寸是否一致
- **使用場景**：數據驗證階段
- **輸出**：列出尺寸不一致的圖片

**使用方式**：
```bash
python check_equal.py
# 在程式中指定 images 和 masks 資料夾路徑
```

### 🧹 數據處理工具

#### `binarize.py`
- **功能**：將 mask 圖片二值化（轉換為 0/1）
- **使用場景**：處理非二值化的 mask
- **特點**：
  - 使用閾值（預設 127）進行二值化
  - 批量處理整個資料夾

**使用方式**：
```bash
python binarize.py
# 在程式中指定輸入和輸出資料夾路徑
```

#### `delete.py`
- **功能**：批量刪除文件
- **使用場景**：清理不需要的文件

**使用方式**：
```bash
python delete.py
# 在程式中指定要刪除的文件列表
```

## 🚀 使用流程

### 1. 數據準備

```bash
# 1. 檢查數據品質
python check_label.py              # GUI 檢查和刪除不合理的 label
python check_equal.py              # 檢查圖片和 mask 尺寸是否一致
python class_ratio.py             # 統計前景/背景比例
python height_width.py            # 統計圖片尺寸

# 2. 數據處理（如需要）
python binarize.py                # 將 mask 二值化
```

### 2. 模型訓練

```bash
# 選擇適合的訓練腳本
python train1.py                  # 基礎訓練（單一數據集）
python train2.py                  # 多數據集合併訓練
python train3_SSL.py             # Semi-Supervised Learning
```

### 3. 生成 Pseudo Label（可選）

```bash
# 1. 使用訓練好的模型生成 pseudo label
python pseudo_pred.py

# 2. 評估 pseudo label 品質
python pseudo_eval.py
```

### 4. 模型評估

```bash
# 在 WSL Ubuntu 環境下執行
source venv_wsl/bin/activate
python eval_model.py [--model_path MODEL_PATH] [--thresh THRESHOLD]
```

## 📝 快速開始

### 範例 1：基礎訓練流程

```bash
# 1. 檢查數據
python check_label.py

# 2. 開始訓練
python train1.py

# 3. 訓練完成後，模型會保存在 ./models/ 目錄
# 4. 評估模型（在 WSL 環境下）
python eval_model.py --model_path ./models/model_epochXX_valX.XXXXXX.pth
```

### 範例 2：使用 Pseudo Label 擴充數據

```bash
# 1. 先用基礎數據訓練模型
python train1.py

# 2. 使用訓練好的模型生成 pseudo label
python pseudo_pred.py --model_path ./models/best_model.pth

# 3. 使用 pseudo label 進行 SSL 訓練
python train3_SSL.py
```

### 範例 3：多數據集合併訓練

```bash
# 直接執行多數據集合併訓練
python train2.py
```

## ⚙️ 配置說明

### 訓練配置

各訓練腳本中的 `configs` 字典包含主要配置：

```python
configs = {
    "img_size": 512,              # 輸入圖片尺寸
    "batch_size": 4,              # Batch size
    "lr": 1e-4,                   # 學習率
    "epochs": 20,                 # 訓練輪數
    "val_split": 0.2,             # 驗證集比例
    "weight_decay": 1e-4,         # 權重衰減
    # ... 更多配置
}
```

### 模型保存

- **完整 Checkpoint**：`last.pth`（包含 optimizer、scheduler 狀態，用於恢復訓練）
- **僅權重版本**：`model_epochXX_valX.XXXXXX.pth`（僅模型權重，用於推理，約 150MB）

## 📊 訓練輸出

訓練過程中會生成：

- **CSV 日誌**：`outputs/training_log.csv`（記錄每個 epoch 的 loss 和 mIOU）
- **訓練曲線圖**：`outputs/training_curves.png`（自動繪製）
- **模型權重**：保存在 `models/` 或 `train0/` 目錄

## 🔍 常見問題

### Q1: 如何選擇訓練腳本？
- **train1.py**：數據量少（<100 張）或快速測試
- **train2.py**：有多個數據集需要合併
- **train3_SSL.py**：有大量無標籤數據可用

### Q2: 如何恢復訓練？
在訓練腳本中設置：
```python
configs["resume_from"] = "last.pth"  # 或指定 checkpoint 路徑
```

### Q3: eval_model.py 為什麼要在 WSL 環境下執行？
因為競賽提供的 `evaluator` 是 Linux 版本的編譯文件（`.so`），需要在 Linux 環境下執行。

### Q4: 如何調整 augmentation 強度？
在各訓練腳本的 `FoamSemDataset` 類中修改 `train_transform` 的參數。

## 📚 參考資料

- [DeepLabV3 論文](https://arxiv.org/abs/1706.05587)
- [Albumentations 文檔](https://albumentations.ai/)
- [PyTorch 文檔](https://pytorch.org/docs/)

## 📄 授權

本專案僅供學習和研究使用。

## 👤 作者

如有問題或建議，請聯繫專案維護者。

