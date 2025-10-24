# Spam Email/SMS Classifier

A comprehensive machine learning system for automatically classifying spam messages with data preprocessing, model training, visualization, and web interface.

## 🌐 Live Demo

**Try it now:** [https://cybersecurityhw3-jeanchen.streamlit.app/](https://cybersecurityhw3-jeanchen.streamlit.app/)

> **Note:** Due to Streamlit Cloud resource limitations, the training feature is disabled online. The demo uses a pre-trained model.

## Project Structure

```
hw3/
├── config.py                 # Centralized configuration
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── data/
│   ├── raw/                 # Original dataset
│   │   └── sms_spam_no_header.csv
│   └── processed/           # Cleaned data
│       └── cleaned_data.csv
├── src/
│   ├── data_preprocessing.py    # ✅ COMPLETED
│   ├── model_training.py        # ✅ COMPLETED
│   ├── model_prediction.py      # ✅ COMPLETED
│   └── visualization.py         # ✅ COMPLETED
├── models/                  # Saved models
│   ├── spam_classifier.pkl
│   ├── vectorizer.pkl
│   └── label_encoder.pkl
├── reports/visualizations/  # Generated charts
├── app/
│   └── streamlit_app.py     # ✅ COMPLETED
├── notebooks/               # Jupyter notebooks
├── docs/                    # Documentation
└── openspec/                # OpenSpec change proposals
    ├── project.md           # ✅ Project context
    ├── AGENTS.md            # OpenSpec instructions
    └── changes/
        └── add-spam-email-classifier/  # ✅ Current proposal
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download NLTK Data

NLTK data will be automatically downloaded when you run the preprocessing script, or you can download manually:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')
```

## Usage

### Data Preprocessing (COMPLETED ✅)

The data preprocessing module handles:
- CSV loading with automatic encoding detection
- Text cleaning (HTML removal, special characters, normalization)
- Text normalization (stemming, stopwords removal, contraction expansion)
- Feature engineering (TF-IDF, text statistics)
- Train/test split with class balance preservation

**Run preprocessing:**

```bash
python src/data_preprocessing.py
```

**Features implemented:**
- ✅ Read CSV with encoding detection
- ✅ Handle missing values
- ✅ Remove HTML tags
- ✅ Remove special characters and URLs
- ✅ Lowercase conversion
- ✅ Whitespace normalization
- ✅ Contraction expansion (don't → do not)
- ✅ Stemming (running → run)
- ✅ Stopword removal
- ✅ TF-IDF vectorization (1-gram and 2-gram)
- ✅ Text length, digit ratio, uppercase ratio features
- ✅ 80/20 stratified train/test split
- ✅ Save processed data and artifacts

**Output files:**
- `data/processed/cleaned_data.csv` - Cleaned text data
- `models/vectorizer.pkl` - TF-IDF vectorizer
- `models/label_encoder.pkl` - Label encoder

### Model Training (COMPLETED ✅)

Train classification models with multiple algorithms:

```bash
python src/model_training.py
```

**Features implemented:**
- ✅ Multiple algorithms: Naive Bayes, SVM, Random Forest, Logistic Regression
- ✅ Hyperparameter tuning with GridSearchCV
- ✅ 5-fold cross-validation
- ✅ Class imbalance handling (class weights, optional SMOTE)
- ✅ Comprehensive metrics: Accuracy, Precision, Recall, F1, AUC-ROC
- ✅ Model comparison across all algorithms
- ✅ Model persistence with metadata

**Output files:**
- `models/spam_classifier.pkl` - Trained model
- `models/model_metadata.pkl` - Training metadata
- `reports/model_comparison.csv` - Model comparison results

### Making Predictions (COMPLETED ✅)

**Single message prediction:**
```bash
python src/model_prediction.py --text "Congratulations! You've won $1000!"
```

**Batch prediction from CSV:**
```bash
python src/model_prediction.py --file messages.csv --output results.csv
```

**Interactive mode:**
```bash
python src/model_prediction.py --interactive
```

**Features implemented:**
- ✅ Single text prediction with preprocessing
- ✅ Batch prediction from CSV files
- ✅ Probability scores and confidence calculation
- ✅ Adjustable classification threshold
- ✅ Interactive CLI mode
- ✅ Edge case handling (empty text, long messages)

### Visualization (COMPLETED ✅)

Generate all analysis charts:

```bash
python src/visualization.py
```

**Charts generated:**
- ✅ Class distribution bar chart
- ✅ Text length histograms (spam vs ham)
- ✅ Word clouds (spam and ham separately)
- ✅ Top words bar charts
- ✅ Confusion matrix heatmap
- ✅ ROC curve with AUC
- ✅ Precision-Recall curve
- ✅ Feature importance plot
- ✅ Threshold analysis

All charts saved to `reports/visualizations/`

### Web Application (COMPLETED ✅)

Launch the interactive web interface:

```bash
streamlit run app/streamlit_app.py
```

**Features implemented:**
- ✅ **Data Exploration Page**
  - Dataset statistics and class distribution
  - Interactive charts (Plotly)
  - Text length analysis
  - Sample message preview

- ✅ **Model Training Page**
  - Algorithm selection dropdown
  - Hyperparameter tuning option
  - Train/test split adjustment
  - Real-time training progress
  - Performance metrics display
  - Model comparison feature

- ✅ **Real-time Prediction Page**
  - Text input area
  - Example message buttons
  - Threshold adjustment slider
  - Instant prediction with confidence
  - Probability visualization

- ✅ **Batch Prediction Page**
  - CSV file upload
  - Column selection
  - Preview and summary statistics
  - Results download

**Access at:** http://localhost:8501

## Configuration

All parameters can be configured in [config.py](config.py):

- **Data paths**: Raw/processed data locations
- **Preprocessing**: Text cleaning, normalization options
- **TF-IDF**: Max features (5000), n-gram range (1,2)
- **Model training**: Algorithms, hyperparameters
- **Visualization**: Chart settings, colors
- **Web app**: UI settings, example messages

## OpenSpec Integration

This project uses OpenSpec for spec-driven development:

1. **Project context**: [openspec/project.md](openspec/project.md)
2. **Current proposal**: [openspec/changes/add-spam-email-classifier/](openspec/changes/add-spam-email-classifier/)
   - `proposal.md` - Why, what, impact
   - `tasks.md` - Implementation checklist
   - `design.md` - Technical decisions
   - `specs/*/spec.md` - Requirements and scenarios

**Validate OpenSpec:**
```bash
openspec validate add-spam-email-classifier --strict
```

## Features

### Data Preprocessing Module ✅

**Text Cleaning:**
- HTML tag removal
- URL and email removal
- Special character handling
- Lowercase conversion
- Whitespace normalization
- Optional number removal

**Text Normalization:**
- Stemming with Porter Stemmer
- Stopword removal (NLTK English)
- Contraction expansion
- Tokenization

**Feature Engineering:**
- TF-IDF vectorization (up to 5000 features)
- 1-gram and 2-gram features
- Text length (character count)
- Digit ratio (digits/total chars)
- Uppercase ratio (uppercase/total letters)

**Data Management:**
- Automatic encoding detection (UTF-8, Latin-1, etc.)
- Missing value handling
- Stratified train/test split (80/20)
- Reproducible random seed (42)

### Model Training Module (TODO)

- Multiple algorithms: Naive Bayes, SVM, Random Forest, Logistic Regression
- Hyperparameter tuning with Grid Search
- 5-fold cross-validation
- Class imbalance handling
- Comprehensive metrics: Accuracy, Precision, Recall, F1, AUC-ROC

### Prediction Module (TODO)

- Single message prediction
- Batch prediction from CSV
- Confidence scores
- Probability estimates

### Visualization Module (TODO)

- Class distribution charts
- Text length histograms
- Word clouds (spam vs ham)
- Confusion matrix
- ROC and PR curves
- Feature importance

### Web Application (TODO)

- Data exploration page
- Model training interface
- Real-time prediction
- Batch file upload
- Interactive charts

## Performance Targets

- **Accuracy**: > 90%
- **Spam Recall**: > 85%
- **Spam Precision**: > 90%
- **F1 Score**: > 0.88

## Development Roadmap

- [x] Project setup and configuration
- [x] OpenSpec proposal and specifications
- [x] Data preprocessing module
- [x] Model training module
- [x] Prediction module
- [x] Visualization module
- [x] Web application
- [x] Core implementation complete
- [ ] Full end-to-end testing
- [x] Documentation

## Quick Start Guide

### Complete Pipeline (Recommended Order)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Preprocess data:**
   ```bash
   python src/data_preprocessing.py
   ```

3. **Train model:**
   ```bash
   python src/model_training.py
   ```

4. **Generate visualizations:**
   ```bash
   python src/visualization.py
   ```

5. **Run web app:**
   ```bash
   streamlit run app/streamlit_app.py
   ```

### Or use individual components:

- **Quick prediction:**
  ```bash
  python src/model_prediction.py --text "Your message here"
  ```

- **Batch processing:**
  ```bash
  python src/model_prediction.py --file data.csv --output results.csv
  ```

## Project Status

**All core modules completed! (100%)** 🎉

| Module | Status | Lines of Code |
|--------|--------|---------------|
| config.py | ✅ Complete | ~250 |
| data_preprocessing.py | ✅ Complete | ~470 |
| model_training.py | ✅ Complete | ~400 |
| model_prediction.py | ✅ Complete | ~330 |
| visualization.py | ✅ Complete | ~450 |
| streamlit_app.py | ✅ Complete | ~470 |
| **Total** | **✅ Complete** | **~2,370** |

## Contributing

This is an educational project for NCHU Cybersecurity HW3.

## License

Educational use only.

## Acknowledgments

- Dataset: SMS Spam Collection
- Libraries: scikit-learn, NLTK, pandas, Streamlit
- OpenSpec: Spec-driven development framework
