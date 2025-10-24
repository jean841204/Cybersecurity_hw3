# Data Preprocessing Module Documentation

## Overview

The `data_preprocessing.py` module provides comprehensive text preprocessing for spam classification. It handles everything from raw CSV data to feature-engineered training sets.

## Class: DataPreprocessor

### Initialization

```python
from src.data_preprocessing import DataPreprocessor

preprocessor = DataPreprocessor()
```

The initialization will:
- Download required NLTK data packages
- Initialize stemmer and lemmatizer
- Load English stopwords
- Set up contractions dictionary

### Methods

#### 1. load_csv(file_path, has_header=False)

Load CSV dataset with automatic encoding detection.

```python
df = preprocessor.load_csv(
    file_path=Path("data/raw/sms_spam_no_header.csv"),
    has_header=False
)
```

**Parameters:**
- `file_path`: Path to CSV file
- `has_header`: Whether CSV has header row (default: False)

**Returns:** DataFrame with columns ['label', 'message']

**Features:**
- Tries multiple encodings (UTF-8, Latin-1, ISO-8859-1, CP1252)
- Removes rows with missing values
- Reports class distribution

#### 2. clean_text(text)

Clean individual text string.

```python
cleaned = preprocessor.clean_text("Check out http://spam.com NOW!!!")
# Result: "check out now"
```

**Cleaning steps:**
1. Remove HTML tags
2. Convert to lowercase
3. Expand contractions (don't → do not)
4. Remove URLs and emails
5. Remove numbers (optional)
6. Remove special characters
7. Normalize whitespace

#### 3. normalize_text(text)

Normalize text using NLP techniques.

```python
normalized = preprocessor.normalize_text("running quickly to the store")
# Result: "run quick store" (with stopwords removed and stemming applied)
```

**Normalization steps:**
1. Tokenize text
2. Remove stopwords
3. Apply stemming OR lemmatization
4. Join tokens back

#### 4. extract_text_features(text)

Extract statistical features from text.

```python
features = preprocessor.extract_text_features("URGENT: Call 555-1234 NOW!")
# Result: {
#     'text_length': 25,
#     'digit_ratio': 0.16,
#     'uppercase_ratio': 0.42
# }
```

**Features extracted:**
- `text_length`: Character count
- `digit_ratio`: Proportion of digits
- `uppercase_ratio`: Proportion of uppercase letters

#### 5. preprocess_dataframe(df, show_progress=True)

Apply full preprocessing pipeline to DataFrame.

```python
df = preprocessor.preprocess_dataframe(df)
```

**Adds columns:**
- `original_message`: Copy of original text
- `cleaned_text`: After cleaning
- `normalized_text`: After normalization
- `text_length`, `digit_ratio`, `uppercase_ratio`: Statistical features

#### 6. create_tfidf_features(texts, fit=True)

Create TF-IDF feature matrix.

```python
tfidf_matrix, vectorizer = preprocessor.create_tfidf_features(
    df['normalized_text'],
    fit=True  # True for training, False for test
)
```

**TF-IDF Configuration (from config.py):**
- Max features: 5000
- N-gram range: (1, 2) - unigrams and bigrams
- Max DF: 0.7 - ignore terms in >70% of documents
- Min DF: 2 - ignore terms in <2 documents

#### 7. encode_labels(labels, fit=True)

Encode text labels to numeric.

```python
y = preprocessor.encode_labels(df['label'], fit=True)
# 'spam' → 1, 'ham' → 0
```

#### 8. split_data(X, y, test_size=None, random_state=None)

Split data into train/test sets.

```python
X_train, X_test, y_train, y_test = preprocessor.split_data(
    X=tfidf_matrix.toarray(),
    y=y,
    test_size=0.2,
    random_state=42
)
```

**Features:**
- Stratified split to preserve class distribution
- Configurable test size (default: 0.2)
- Fixed random state for reproducibility (default: 42)

#### 9. save_processed_data(df, output_path=None)

Save processed DataFrame to CSV.

```python
preprocessor.save_processed_data(df)
# Saves to data/processed/cleaned_data.csv
```

#### 10. save_artifacts(vectorizer_path=None, encoder_path=None)

Save vectorizer and label encoder.

```python
preprocessor.save_artifacts()
# Saves to models/vectorizer.pkl and models/label_encoder.pkl
```

#### 11. load_artifacts(vectorizer_path=None, encoder_path=None)

Load saved vectorizer and label encoder.

```python
preprocessor.load_artifacts()
# Loads from models/vectorizer.pkl and models/label_encoder.pkl
```

## Complete Example

```python
from pathlib import Path
from src.data_preprocessing import DataPreprocessor
import config

# Initialize
preprocessor = DataPreprocessor()

# Load data
df = preprocessor.load_csv(config.RAW_DATA_FILE, has_header=False)

# Preprocess
df = preprocessor.preprocess_dataframe(df)

# Create features
tfidf_matrix, vectorizer = preprocessor.create_tfidf_features(df['normalized_text'])

# Encode labels
y = preprocessor.encode_labels(df['label'])

# Split data
X_train, X_test, y_train, y_test = preprocessor.split_data(
    tfidf_matrix.toarray(), y
)

# Save everything
preprocessor.save_processed_data(df)
preprocessor.save_artifacts()

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Feature dimensions: {X_train.shape[1]}")
```

## Configuration

All preprocessing parameters can be adjusted in `config.py`:

### Text Cleaning
```python
REMOVE_HTML = True
REMOVE_SPECIAL_CHARS = True
CONVERT_TO_LOWERCASE = True
REMOVE_EXTRA_WHITESPACE = True
REMOVE_NUMBERS = False  # Keep numbers by default
```

### Text Normalization
```python
USE_STEMMING = True
USE_LEMMATIZATION = False  # Use either stemming OR lemmatization
REMOVE_STOPWORDS = True
EXPAND_CONTRACTIONS = True
```

### TF-IDF Features
```python
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MAX_DF = 0.7
TFIDF_MIN_DF = 2
```

### Data Splitting
```python
TEST_SIZE = 0.2
RANDOM_STATE = 42
STRATIFY = True
```

## Running as Script

```bash
python src/data_preprocessing.py
```

This will:
1. Load raw data from `data/raw/sms_spam_no_header.csv`
2. Apply full preprocessing pipeline
3. Create TF-IDF features
4. Split into train/test sets
5. Save all outputs:
   - `data/processed/cleaned_data.csv`
   - `models/vectorizer.pkl`
   - `models/label_encoder.pkl`

## NLTK Data Requirements

The following NLTK packages are required and will be auto-downloaded:
- `punkt` - Tokenization
- `stopwords` - English stopwords
- `wordnet` - Lemmatization
- `omw-1.4` - WordNet multilingual data
- `averaged_perceptron_tagger` - POS tagging

## Tips

1. **For training**: Always use `fit=True` when creating TF-IDF features
2. **For testing/prediction**: Use `fit=False` to use existing vectorizer
3. **Reproducibility**: Keep `RANDOM_STATE = 42` in config
4. **Performance**: Adjust `TFIDF_MAX_FEATURES` based on dataset size
5. **Memory**: Use sparse matrices for TF-IDF (don't call `.toarray()` unless needed)

## Troubleshooting

### "Could not read file with any supported encoding"
- Check file encoding with: `file -I your_file.csv`
- Add encoding to `CSV_ENCODING_OPTIONS` in config.py

### "NLTK data not found"
- Run: `python -c "import nltk; nltk.download('all')"`
- Or let the script auto-download on first run

### Low vocabulary size
- Decrease `TFIDF_MAX_DF` (to keep more common terms)
- Decrease `TFIDF_MIN_DF` (to keep rarer terms)
- Increase `TFIDF_MAX_FEATURES`

### Class imbalance warning
- Ensure `STRATIFY = True` in config
- Consider enabling `USE_SMOTE` in model training

## Next Steps

After preprocessing, proceed to:
1. **Model Training**: `python src/model_training.py`
2. **Visualization**: Generate charts with `src/visualization.py`
3. **Web App**: Launch with `streamlit run app/streamlit_app.py`
