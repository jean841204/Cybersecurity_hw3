"""
Centralized configuration for Spam Email Classifier project.

This module contains all configurable parameters for data preprocessing,
model training, visualization, and application settings.
"""

import os
from pathlib import Path

# Project Root Directory
PROJECT_ROOT = Path(__file__).parent.absolute()

# ============================================================================
# Path Configuration
# ============================================================================

# Data Paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_FILE = RAW_DATA_DIR / "sms_spam_no_header.csv"
CLEANED_DATA_FILE = PROCESSED_DATA_DIR / "cleaned_data.csv"

# Model Paths
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FILE = MODELS_DIR / "spam_classifier.pkl"
VECTORIZER_FILE = MODELS_DIR / "vectorizer.pkl"
LABEL_ENCODER_FILE = MODELS_DIR / "label_encoder.pkl"

# Visualization Paths
REPORTS_DIR = PROJECT_ROOT / "reports"
VISUALIZATIONS_DIR = REPORTS_DIR / "visualizations"

# Ensure directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR,
                  REPORTS_DIR, VISUALIZATIONS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Data Preprocessing Configuration
# ============================================================================

# CSV Reading
CSV_ENCODING_OPTIONS = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
CSV_COLUMN_NAMES = ['label', 'message']

# Text Cleaning
REMOVE_HTML = True
REMOVE_SPECIAL_CHARS = True
CONVERT_TO_LOWERCASE = True
REMOVE_EXTRA_WHITESPACE = True
REMOVE_NUMBERS = False  # Keep numbers by default

# Text Normalization
USE_STEMMING = True
USE_LEMMATIZATION = False  # Use either stemming OR lemmatization, not both
REMOVE_STOPWORDS = True
EXPAND_CONTRACTIONS = True

# Stopwords
CUSTOM_STOPWORDS = set()  # Add custom stopwords if needed
STOPWORDS_LANGUAGE = 'english'

# Feature Engineering
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)  # 1-gram and 2-gram
TFIDF_MAX_DF = 0.7  # Ignore terms appearing in >70% of documents
TFIDF_MIN_DF = 2  # Ignore terms appearing in <2 documents

# Additional Features
INCLUDE_TEXT_LENGTH = True
INCLUDE_DIGIT_RATIO = True
INCLUDE_UPPERCASE_RATIO = True

# Data Splitting
TEST_SIZE = 0.2  # 80/20 train-test split
RANDOM_STATE = 42  # For reproducibility
STRATIFY = True  # Preserve class distribution

# Label Encoding
SPAM_LABEL = 1
HAM_LABEL = 0
LABEL_MAPPING = {
    'spam': SPAM_LABEL,
    'ham': HAM_LABEL
}

# ============================================================================
# Model Training Configuration
# ============================================================================

# Cross-Validation
CV_FOLDS = 5
CV_RANDOM_STATE = RANDOM_STATE

# Hyperparameter Tuning
USE_GRID_SEARCH = True
GRID_SEARCH_CV = CV_FOLDS
GRID_SEARCH_SCORING = 'f1'  # Optimize for F1 score
GRID_SEARCH_N_JOBS = -1  # Use all available CPU cores

# Class Imbalance Handling
USE_CLASS_WEIGHT = True
CLASS_WEIGHT_MODE = 'balanced'
USE_SMOTE = False  # Optionally enable SMOTE oversampling

# Model Parameters
MODEL_CONFIGS = {
    'naive_bayes': {
        'name': 'Multinomial Naive Bayes',
        'params': {'alpha': 1.0},
        'grid_search_params': {
            'alpha': [0.1, 0.5, 1.0, 2.0, 5.0]
        }
    },
    'svm': {
        'name': 'Support Vector Machine',
        'params': {'C': 1.0, 'class_weight': 'balanced', 'max_iter': 1000},
        'grid_search_params': {
            'C': [0.1, 1.0, 10.0, 100.0]
        }
    },
    'random_forest': {
        'name': 'Random Forest',
        'params': {'n_estimators': 100, 'max_depth': None, 'class_weight': 'balanced',
                   'random_state': RANDOM_STATE},
        'grid_search_params': {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30]
        }
    },
    'logistic_regression': {
        'name': 'Logistic Regression',
        'params': {'C': 1.0, 'class_weight': 'balanced', 'max_iter': 1000,
                   'random_state': RANDOM_STATE},
        'grid_search_params': {
            'C': [0.1, 1.0, 10.0, 100.0]
        }
    }
}

# Performance Targets
TARGET_ACCURACY = 0.90
TARGET_SPAM_RECALL = 0.85
TARGET_SPAM_PRECISION = 0.90
TARGET_F1_SCORE = 0.88

# ============================================================================
# Prediction Configuration
# ============================================================================

# Prediction Threshold
PREDICTION_THRESHOLD = 0.5

# Performance
MAX_PREDICTION_TIME_MS = 100  # Single prediction
MAX_BATCH_SIZE = 10000

# Edge Cases
MAX_MESSAGE_LENGTH = 10000  # Characters
EMPTY_MESSAGE_DEFAULT = 'ham'
EMPTY_MESSAGE_CONFIDENCE = 0.0

# ============================================================================
# Visualization Configuration
# ============================================================================

# Figure Settings
FIGURE_SIZE = (10, 6)
FIGURE_DPI = 300
SAVE_FORMAT = 'png'

# Font Settings
TITLE_FONTSIZE = 14
LABEL_FONTSIZE = 12
TICK_FONTSIZE = 10
LEGEND_FONTSIZE = 10

# Colors
COLOR_SPAM = '#FF6B6B'  # Red for spam
COLOR_HAM = '#4ECDC4'  # Teal for ham
COLOR_PALETTE = 'Set2'

# Chinese Font Support
CHINESE_FONT = 'Arial Unicode MS'  # macOS default
# For Windows: 'Microsoft YaHei'
# For Linux: 'WenQuanYi Micro Hei'

# Word Cloud Settings
WORDCLOUD_WIDTH = 800
WORDCLOUD_HEIGHT = 400
WORDCLOUD_MAX_WORDS = 100
WORDCLOUD_BACKGROUND = 'white'

# Chart-Specific Settings
TOP_WORDS_COUNT = 20
TOP_FEATURES_COUNT = 20

# ============================================================================
# Web Application Configuration
# ============================================================================

# Streamlit Settings
APP_TITLE = "Spam Email/SMS Classifier"
APP_ICON = "📧"
PAGE_CONFIG = {
    'page_title': APP_TITLE,
    'page_icon': APP_ICON,
    'layout': 'wide',
    'initial_sidebar_state': 'expanded'
}

# Navigation Pages
PAGES = [
    "Data Exploration",
    "Model Training",
    "Real-time Prediction",
    "Batch Prediction"
]

# Example Messages
EXAMPLE_SPAM = "Congratulations! You've won $1000 cash prize. Click here to claim: http://spam.link"
EXAMPLE_HAM = "Hey, are we still meeting for dinner tonight at 7pm? Let me know!"

# File Upload
MAX_UPLOAD_SIZE_MB = 10
ALLOWED_EXTENSIONS = ['.csv']

# Batch Prediction
BATCH_PREVIEW_ROWS = 5
BATCH_RESULTS_FILENAME_PREFIX = "predictions"

# ============================================================================
# Logging Configuration
# ============================================================================

LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

# ============================================================================
# NLTK Configuration
# ============================================================================

NLTK_DATA_PACKAGES = [
    'punkt',
    'stopwords',
    'wordnet',
    'omw-1.4',
    'averaged_perceptron_tagger'
]

# ============================================================================
# Helper Functions
# ============================================================================

def get_model_config(model_name: str) -> dict:
    """Get configuration for a specific model."""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_CONFIGS.keys())}")
    return MODEL_CONFIGS[model_name]


def get_all_model_names() -> list:
    """Get list of all available model names."""
    return list(MODEL_CONFIGS.keys())


def check_paths_exist() -> dict:
    """Check which critical paths exist."""
    return {
        'raw_data': RAW_DATA_FILE.exists(),
        'cleaned_data': CLEANED_DATA_FILE.exists(),
        'model': MODEL_FILE.exists(),
        'vectorizer': VECTORIZER_FILE.exists(),
        'label_encoder': LABEL_ENCODER_FILE.exists()
    }
