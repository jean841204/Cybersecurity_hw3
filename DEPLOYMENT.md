# Streamlit Cloud 部署指南

## 🌐 線上 Demo

**網址**: [https://cybersecurityhw3-jeanchen.streamlit.app/](https://cybersecurityhw3-jeanchen.streamlit.app/)

## 部署步驟

### 1. 本地訓練模型

由於 Streamlit Cloud 有資源限制（~1GB 內存），**必須在本地訓練模型**：

```bash
# 安裝依賴
pip install -r requirements.txt

# 預處理數據
python src/data_preprocessing.py

# 訓練模型（選擇一個輕量級模型）
python src/model_training.py
```

這會生成三個模型文件：
- `models/spam_classifier.pkl`
- `models/vectorizer.pkl`
- `models/label_encoder.pkl`

### 2. 提交模型文件到 GitHub

```bash
# 添加模型文件
git add models/*.pkl

# 提交
git commit -m "Add pre-trained spam classification model"

# 推送
git push origin main
```

### 3. 在 Streamlit Cloud 部署

1. 訪問 [share.streamlit.io](https://share.streamlit.io)
2. 連接你的 GitHub 帳號
3. 選擇你的 repository
4. 設定：
   - **Main file path**: `app/streamlit_app.py`
   - **Python version**: 3.11
5. 點擊 "Deploy"

### 4. 配置檔案

確保以下檔案存在：

**requirements.txt** - Python 依賴
**. streamlit/config.toml** - Streamlit 配置

## 🔧 重設/重新部署

如果 Streamlit Cloud 應用程式出現錯誤或無法開啟：

### 方法 1: 在 Streamlit Cloud 控制台重啟

1. 前往 [share.streamlit.io](https://share.streamlit.io)
2. 登入你的帳號
3. 找到你的應用程式
4. 點擊右上角的 "⋮" (三個點)
5. 選擇 "Reboot app"

### 方法 2: 從 GitHub 觸發重新部署

```bash
# 做一個小修改並推送，觸發自動重新部署
git commit --allow-empty -m "Trigger Streamlit Cloud redeployment"
git push origin main
```

### 方法 3: 刪除並重新部署

1. 在 Streamlit Cloud 控制台刪除應用程式
2. 重新部署（按照上面步驟 3）

## ⚠️ 常見問題

### 問題 1: 訓練模型時記憶體不足

**原因**: Streamlit Cloud 限制約 1GB 內存

**解決方案**:
- ✅ 在本地訓練模型
- ✅ 上傳 `.pkl` 文件到 GitHub
- ✅ 應用程式會自動載入預訓練模型

應用程式已修改為：
- 自動檢測雲端環境
- 在雲端環境禁用訓練功能
- 只允許使用預訓練模型進行預測

### 問題 2: 模型文件太大

**原因**: GitHub 單個文件限制 100MB，模型文件可能超過

**解決方案**:
1. 使用 **Git LFS** (Large File Storage)

```bash
# 安裝 Git LFS
git lfs install

# 追蹤 .pkl 文件
git lfs track "*.pkl"

# 提交
git add .gitattributes models/*.pkl
git commit -m "Add models with Git LFS"
git push
```

2. 或使用**輕量級模型**（Naive Bayes 通常最小）

### 問題 3: 應用程式顯示 "No model found"

**檢查清單**:
- [ ] 模型文件已提交到 GitHub (`models/*.pkl`)
- [ ] GitHub repository 中確實有模型文件
- [ ] Streamlit Cloud 已重新部署（可能需要等待幾分鐘）

### 問題 4: 資料集未找到

確保 `data/raw/sms_spam_no_header.csv` 已提交到 GitHub

```bash
git add data/raw/sms_spam_no_header.csv
git commit -m "Add dataset"
git push
```

## 📊 雲端環境限制

| 資源 | Streamlit Cloud 限制 |
|------|---------------------|
| 內存 | ~1 GB |
| CPU | 共享 CPU |
| 儲存 | ~1 GB |
| 執行時間 | 無限制（但會在閒置後休眠）|
| 檔案大小 | GitHub 限制 100MB/檔案 |

## 🎯 最佳實踐

1. **本地開發和測試**
   ```bash
   streamlit run app/streamlit_app.py
   ```

2. **使用輕量級模型**
   - Naive Bayes (最小、最快)
   - Logistic Regression (小且快)
   - 避免 Random Forest（文件大）

3. **減少特徵維度**
   - 調整 `config.py` 中的 `TFIDF_MAX_FEATURES`
   - 從 5000 降到 1000-2000

4. **監控應用程式**
   - Streamlit Cloud 控制台可以查看日誌
   - 監控記憶體使用情況

## 🔄 更新應用程式

當你更新代碼時：

```bash
# 修改代碼
# ...

# 提交並推送
git add .
git commit -m "Update: your changes"
git push origin main
```

Streamlit Cloud 會自動檢測變更並重新部署（通常需要 2-5 分鐘）。

## 📝 環境變數

Streamlit Cloud 會自動設定以下環境變數：
- `STREAMLIT_SHARING_MODE` - 在雲端環境為 true
- `STREAMLIT_CLOUD` - Streamlit Cloud 特有

應用程式使用這些變數來檢測雲端環境並禁用訓練功能。

## 🆘 需要幫助？

1. **Streamlit 文檔**: [docs.streamlit.io](https://docs.streamlit.io)
2. **Streamlit 論壇**: [discuss.streamlit.io](https://discuss.streamlit.io)
3. **GitHub Issues**: 檢查你的 repository issues

## ✅ 部署檢查清單

部署前確認：

- [ ] 模型已在本地訓練完成
- [ ] 三個 `.pkl` 文件已生成在 `models/` 目錄
- [ ] 模型文件已提交到 GitHub（使用 Git LFS 如果 > 100MB）
- [ ] `requirements.txt` 包含所有依賴
- [ ] `.streamlit/config.toml` 已創建
- [ ] `app/streamlit_app.py` 包含雲端環境檢測
- [ ] 資料集已提交到 `data/raw/`
- [ ] README.md 包含 demo 連結

## 🚀 快速重新部署

如果網站掛掉，最快的修復方式：

```bash
# 1. 本地確認一切正常
streamlit run app/streamlit_app.py

# 2. 觸發重新部署
git commit --allow-empty -m "Redeploy"
git push

# 3. 等待 2-5 分鐘
# 4. 重新訪問網站
```

---

**專案**: NCHU Cybersecurity HW3 - Spam Classifier
**最後更新**: 2025-10-24
