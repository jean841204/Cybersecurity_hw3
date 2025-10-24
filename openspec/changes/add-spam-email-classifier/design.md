# Design Document: Spam Email Classifier

## Context
Building a complete spam classification system from scratch for educational purposes (Cybersecurity HW3). The system needs to process SMS/Email data, train multiple ML models, provide predictions, and offer a user-friendly web interface.

**Constraints:**
- Dataset: SMS Spam Collection (no header format, ~5500 messages)
- Must be self-contained (no external APIs)
- Educational focus: demonstrate ML pipeline from data to deployment
- Performance targets: accuracy > 90%, spam recall > 85%, precision > 90%

## Goals / Non-Goals

**Goals:**
- Complete ML pipeline: preprocessing → training → prediction → visualization
- Support multiple classification algorithms for comparison
- Interactive web interface for non-technical users
- Reproducible results with proper random seed management
- Clear separation of concerns across modules

**Non-Goals:**
- Real-time streaming spam detection
- Multi-language support (focus on English)
- Production-grade scalability (designed for dataset size ~10K messages)
- API endpoints (Streamlit-only interface)

## Decisions

### Decision 1: Modular Architecture
**What:** Separate Python modules for each major function (preprocessing, training, prediction, visualization)

**Why:**
- Easier to test and maintain each component independently
- Allows running components separately (e.g., train model without preprocessing)
- Clear separation of concerns
- Reusable components

**Alternatives considered:**
- Monolithic script: Rejected due to poor maintainability
- Object-oriented class hierarchy: Rejected as overkill for this scale

### Decision 2: TF-IDF for Text Vectorization
**What:** Use TF-IDF vectorization with 1-gram and 2-gram features

**Why:**
- Standard approach for text classification, well-understood
- Captures both individual words and word pairs
- Works well with small to medium datasets
- Fast training and prediction

**Alternatives considered:**
- Word2Vec/GloVe embeddings: Rejected as overkill for SMS spam (limited vocabulary)
- BERT/Transformers: Rejected due to computational cost and dataset size
- Count vectorization: TF-IDF superior for handling common words

### Decision 3: Multiple Model Support
**What:** Implement Naive Bayes, SVM, Random Forest, and Logistic Regression

**Why:**
- Educational value: demonstrate different algorithm characteristics
- Allows performance comparison
- Different models may excel at different aspects (precision vs recall)
- Industry-standard baseline models for text classification

**Trade-offs:**
- Increased training time (acceptable for educational context)
- More complex model selection logic

### Decision 4: Streamlit for Web Interface
**What:** Use Streamlit instead of Flask/FastAPI

**Why:**
- Rapid development with minimal boilerplate
- Built-in components for ML applications (charts, file upload, forms)
- No HTML/CSS/JavaScript required
- Easy to deploy and share

**Alternatives considered:**
- Flask + HTML: More flexible but slower development
- Jupyter notebook: Not suitable for end-user interface

### Decision 5: Joblib for Model Persistence
**What:** Use joblib to serialize models, vectorizers, and encoders

**Why:**
- Optimized for numpy arrays (efficient for sklearn models)
- Simple API (dump/load)
- Standard in sklearn ecosystem

**Alternatives considered:**
- pickle: joblib is more efficient for large numpy arrays
- ONNX: Overkill for this use case

### Decision 6: Centralized Configuration
**What:** Single config.py file for all parameters (paths, model params, etc.)

**Why:**
- Single source of truth for configuration
- Easy to modify parameters without code changes
- Supports reproducibility (random seeds, train/test split ratio)

## Risks / Trade-offs

### Risk 1: Class Imbalance
**Risk:** Spam messages typically 10-20% of dataset, may bias model toward "ham" class

**Mitigation:**
- Use stratified train/test split to preserve class distribution
- Implement class_weight='balanced' for applicable algorithms
- Monitor both precision and recall, not just accuracy
- Consider SMOTE if imbalance severe

### Risk 2: Overfitting on Small Dataset
**Risk:** Models may memorize training data rather than learn generalizable patterns

**Mitigation:**
- Use cross-validation (5-fold) to assess generalization
- Regularization in Logistic Regression and SVM
- Monitor train vs test metrics gap
- Keep feature dimensionality reasonable (max_features in TF-IDF)

### Risk 3: Chinese Font Display in Charts
**Risk:** Matplotlib may not display Chinese labels correctly

**Mitigation:**
- Configure font in visualization module
- Use English labels as fallback
- Test on target system early

### Risk 4: NLTK Data Dependencies
**Risk:** NLTK requires downloading additional data (punkt, stopwords, wordnet)

**Mitigation:**
- Document download requirements in README
- Add download check in preprocessing module
- Provide error messages with download instructions

## Data Flow

```
Raw Data (CSV)
    ↓
Data Preprocessing
    ├─ Text Cleaning
    ├─ Normalization
    ├─ Feature Engineering (TF-IDF)
    └─ Train/Test Split
    ↓
Model Training
    ├─ Multiple Algorithms
    ├─ Hyperparameter Tuning
    ├─ Cross-Validation
    └─ Model Evaluation
    ↓
Model Persistence (joblib)
    ├─ Best Model
    ├─ Vectorizer
    └─ Label Encoder
    ↓
Prediction
    ├─ Single Message
    └─ Batch Processing
    ↓
Visualization & Web App
```

## File Structure

```
hw3/
├── config.py                 # Centralized configuration
├── requirements.txt          # Python dependencies
├── data/
│   ├── raw/                  # Original dataset
│   └── processed/            # Cleaned data
├── src/
│   ├── data_preprocessing.py # Text cleaning & feature engineering
│   ├── model_training.py     # Model training & evaluation
│   ├── model_prediction.py   # Prediction logic
│   └── visualization.py      # Chart generation
├── models/                   # Saved models
├── reports/visualizations/   # Generated charts
└── app/
    └── streamlit_app.py      # Web interface
```

## Migration Plan
N/A - This is a new project with no existing system to migrate from.

## Open Questions
- [ ] Should we support additional text features (e.g., presence of URLs, phone numbers)?
- [ ] What threshold should be used for spam classification (default 0.5 or optimize via ROC curve)?
- [ ] Should batch prediction support output format options (CSV, JSON)?
