# Project Context

## Purpose
A comprehensive spam email/SMS classification system using machine learning to automatically detect and filter spam messages. The project includes data preprocessing, model training, visualization analysis, and a web application interface.

## Tech Stack
- **Language**: Python 3.8+
- **ML Libraries**: scikit-learn, nltk, textblob
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn, plotly, wordcloud
- **Web Framework**: Streamlit
- **Model Persistence**: joblib
- **Progress Tracking**: tqdm

## Project Conventions

### Code Style
- Follow PEP 8 Python style guide
- Use type hints for function parameters and return values
- Docstrings for all public functions using Google style
- Maximum line length: 100 characters
- Use descriptive variable names in English

### Architecture Patterns
- **Modular Design**: Separate modules for preprocessing, training, prediction, and visualization
- **Configuration Management**: Centralized config.py for all parameters
- **Model Persistence**: Save models, vectorizers, and encoders separately
- **Pipeline Pattern**: Preprocessing → Training → Prediction
- **MVC Pattern**: For Streamlit app (Model-View-Controller separation)

### Testing Strategy
- Target metrics: Accuracy > 90%, Spam Recall > 85%, Spam Precision > 90%, F1 > 0.88
- Use train/test split (80/20) with fixed random seed for reproducibility
- Implement cross-validation (5-fold) for robust evaluation
- Test with edge cases (empty text, special characters, very long messages)

### Git Workflow
- Main branch: production-ready code
- Feature branches: feature/module-name
- Commit messages: descriptive and concise
- No commits of sensitive data or large model files

## Domain Context
- **Spam Classification**: Binary classification task (spam vs ham/normal)
- **Text Processing**: SMS/Email messages require NLP preprocessing
- **Class Imbalance**: Spam messages are typically minority class
- **Feature Engineering**: TF-IDF, n-grams, text statistics are key features
- **Model Selection**: Naive Bayes, SVM, Random Forest, Logistic Regression

## Important Constraints
- Dataset: SMS Spam Collection (no header format)
- Must handle Chinese and English labels if present
- Memory efficient processing for large datasets
- Real-time prediction capability for web app
- No external API dependencies for core functionality

## External Dependencies
- NLTK data: punkt, stopwords, wordnet for text processing
- Model files stored locally in models/ directory
- CSV data files in data/raw/ and data/processed/
- Visualization outputs in reports/visualizations/
