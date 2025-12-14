# 環境配置說明

本專案使用兩個不同的環境：Windows Conda 環境（NTU_ML_PY312）和 WSL 虛擬環境（venv_wsl）。

## 環境 1: NTU_ML_PY312 (Windows Conda 環境)

### 基本資訊
- **環境類型**: Conda
- **Python 版本**: 3.12.12
- **作業系統**: Windows
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU
- **CUDA 版本**: 12.1（與系統 CUDA 12.7 兼容）

### 已安裝套件與建議版本

#### PyTorch 相關
- **torch**: 2.5.1 (CUDA 12.1)
- **torchvision**: 0.20.1
- **torchaudio**: 2.5.1

#### 深度學習與資料處理
- **numpy**: 2.3.5
- **pillow**: 12.0.0
- **albumentations**: 2.0.8
- **opencv-python**: 4.12.0

#### 工具與視覺化
- **tqdm**: 4.67.1
- **matplotlib**: 3.10.8

### 使用方法
```bash
conda activate NTU_ML_PY312
```

---

## 環境 2: venv_wsl (WSL 虛擬環境)

### 基本資訊
- **環境類型**: Python venv
- **Python 版本**: 3.12.3
- **作業系統**: WSL (Linux)
- **虛擬環境路徑**: `./venv_wsl`

### 已安裝套件與建議版本

#### PyTorch 相關
- **torch**: 2.5.1+cu121
- **torchvision**: 0.20.1+cu121

#### 深度學習與資料處理
- **numpy**: 2.2.6
- **pillow**: 11.3.0
- **opencv-python**: 4.12.0.88

#### GUI 框架
- **PyQt5**: 5.15.11
- **PyQt5-sip**: 12.17.2
- **PyQt5-Qt5**: 5.15.18

#### 其他依賴
- **sympy**: 1.13.1
- **networkx**: 3.5
- **jinja2**: 3.1.6
- **markupsafe**: 2.1.5
- **filelock**: 3.19.1
- **fsspec**: 2025.9.0
- **triton**: 3.1.0
- **typing_extensions**: 4.15.0

### 使用方法
```bash
# 在 WSL 中激活虛擬環境
source venv_wsl/bin/activate
```

---

## 環境差異說明

### 主要差異
1. **作業系統**: NTU_ML_PY312 用於 Windows，venv_wsl 用於 WSL (Linux)
2. **套件完整性**: NTU_ML_PY312 包含更多訓練相關套件（albumentations, tqdm, matplotlib）
3. **GUI 支援**: venv_wsl 包含 PyQt5，適合 GUI 應用（如 `check_label.py`, `binarize.py`）
4. **Python 版本**: NTU_ML_PY312 使用 3.12.12，venv_wsl 使用 3.12.3

### 使用建議
- **訓練模型**: 使用 NTU_ML_PY312（包含完整的訓練套件）
- **GUI 應用**: 使用 venv_wsl（包含 PyQt5）
- **評估與推理**: 兩個環境都可以使用，視需求選擇

---

## 注意事項

1. **Python 版本**: 兩個環境都使用 Python 3.12，確保與 PyTorch 2.5.1 兼容
2. **CUDA 支援**: 兩個環境都支援 CUDA 12.1，可進行 GPU 加速訓練
3. **套件版本**: 建議按照上述版本安裝，以確保環境一致性
4. **跨平台相容性**: 某些套件（如 evaluator.so）是 Linux 專用，需要在 WSL 環境中使用

