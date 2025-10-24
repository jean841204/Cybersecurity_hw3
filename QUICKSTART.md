# Quick Start Guide

## 快速開始指南

### 1. 安裝依賴套件

```bash
pip install -r requirements.txt
```

### 2. 執行數據預處理

```bash
python src/data_preprocessing.py
```

這會自動完成：
- ✅ 載入 `data/raw/sms_spam_no_header.csv`
- ✅ 清理和標準化文本
- ✅ 提取 TF-IDF 特徵
- ✅ 分割訓練集和測試集
- ✅ 保存處理後的數據和模型組件

**輸出文件：**
- `data/processed/cleaned_data.csv` - 清理後的數據
- `models/vectorizer.pkl` - TF-IDF 向量化器
- `models/label_encoder.pkl` - 標籤編碼器

### 3. 檢查輸出

```bash
# 查看處理後的數據
head -20 data/processed/cleaned_data.csv

# 檢查模型文件
ls -lh models/
```

### 4. 在 Python 中使用

```python
from src.data_preprocessing import DataPreprocessor
import config

# 初始化預處理器
preprocessor = DataPreprocessor()

# 載入已保存的組件
preprocessor.load_artifacts()

# 清理新文本
text = "Win $1000 NOW! Click here!!!"
cleaned = preprocessor.clean_text(text)
normalized = preprocessor.normalize_text(cleaned)

print(f"Original: {text}")
print(f"Cleaned: {cleaned}")
print(f"Normalized: {normalized}")

# 提取特徵
features = preprocessor.extract_text_features(text)
print(f"Features: {features}")
```

## 配置調整

所有參數都在 [config.py](config.py) 中：

```python
# 修改 TF-IDF 特徵數量
TFIDF_MAX_FEATURES = 5000  # 改成 3000 或 10000

# 修改訓練集比例
TEST_SIZE = 0.2  # 改成 0.3 (70/30 分割)

# 啟用/禁用詞幹提取
USE_STEMMING = True  # 改成 False 禁用

# 移除數字
REMOVE_NUMBERS = False  # 改成 True 移除所有數字
```

## 常見問題

### Q: NLTK 數據下載失敗？
```python
import nltk
nltk.download('all')  # 下載所有套件
```

### Q: 編碼錯誤？
檢查 CSV 文件編碼並添加到 `config.py`:
```python
CSV_ENCODING_OPTIONS = ['utf-8', 'latin-1', 'big5', 'gb2312']
```

### Q: 內存不足？
減少特徵數量：
```python
TFIDF_MAX_FEATURES = 1000  # 從 5000 減少到 1000
```

### Q: 想看詳細日誌？
在腳本開頭添加：
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 下一步

1. **模型訓練**: 待實現 `src/model_training.py`
2. **視覺化**: 待實現 `src/visualization.py`
3. **預測**: 待實現 `src/model_prediction.py`
4. **Web 應用**: 待實現 `app/streamlit_app.py`

## OpenSpec 整合

查看變更提案：
```bash
# 列出所有規範
openspec list --specs

# 查看當前變更
openspec show add-spam-email-classifier

# 查看特定能力規範
openspec show data-preprocessing --type spec

# 驗證提案
openspec validate add-spam-email-classifier --strict
```

## 文檔

- [README.md](README.md) - 專案總覽
- [docs/PREPROCESSING.md](docs/PREPROCESSING.md) - 預處理詳細文檔
- [config.py](config.py) - 配置參數說明
- [openspec/changes/add-spam-email-classifier/](openspec/changes/add-spam-email-classifier/) - 設計文檔

## 專案進度

- ✅ 專案設置
- ✅ OpenSpec 提案和規範
- ✅ 數據預處理模組（完整實現）
- ⏳ 模型訓練模組
- ⏳ 預測模組
- ⏳ 視覺化模組
- ⏳ Web 應用程式

---

**Created for:** NCHU Cybersecurity HW3
**Date:** 2025-10-24
