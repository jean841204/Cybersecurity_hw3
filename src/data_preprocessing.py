"""
Data Preprocessing Module for Spam Email/SMS Classifier.

This module handles all data preprocessing tasks including:
- Loading CSV datasets with encoding detection
- Text cleaning and normalization
- Feature engineering (TF-IDF, text statistics)
- Train/test splitting with class balance
"""

import re
import string
import warnings
from typing import Tuple, Optional, Dict, Any
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import joblib
from tqdm import tqdm

# NLP libraries
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Import configuration
import sys
sys.path.append(str(Path(__file__).parent.parent))
import config

warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Comprehensive data preprocessing for spam classification.

    This class handles all aspects of data preparation from raw CSV
    to feature-engineered training/testing sets.
    """

    def __init__(self):
        """Initialize the preprocessor with NLTK resources."""
        self._download_nltk_data()

        # Initialize NLP tools
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

        # Get stopwords
        self.stopwords = set(stopwords.words(config.STOPWORDS_LANGUAGE))
        if config.CUSTOM_STOPWORDS:
            self.stopwords.update(config.CUSTOM_STOPWORDS)

        # Initialize vectorizer and encoder (will be fitted during preprocessing)
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.label_encoder: Optional[LabelEncoder] = None

        # Contractions dictionary
        self.contractions = {
            "ain't": "am not",
            "aren't": "are not",
            "can't": "cannot",
            "can't've": "cannot have",
            "could've": "could have",
            "couldn't": "could not",
            "didn't": "did not",
            "doesn't": "does not",
            "don't": "do not",
            "hadn't": "had not",
            "hasn't": "has not",
            "haven't": "have not",
            "he'd": "he would",
            "he'll": "he will",
            "he's": "he is",
            "i'd": "i would",
            "i'll": "i will",
            "i'm": "i am",
            "i've": "i have",
            "isn't": "is not",
            "it'd": "it would",
            "it'll": "it will",
            "it's": "it is",
            "let's": "let us",
            "mustn't": "must not",
            "shan't": "shall not",
            "she'd": "she would",
            "she'll": "she will",
            "she's": "she is",
            "shouldn't": "should not",
            "that's": "that is",
            "there's": "there is",
            "they'd": "they would",
            "they'll": "they will",
            "they're": "they are",
            "they've": "they have",
            "wasn't": "was not",
            "we'd": "we would",
            "we'll": "we will",
            "we're": "we are",
            "we've": "we have",
            "weren't": "were not",
            "what'll": "what will",
            "what're": "what are",
            "what's": "what is",
            "what've": "what have",
            "where's": "where is",
            "who'd": "who would",
            "who'll": "who will",
            "who's": "who is",
            "won't": "will not",
            "wouldn't": "would not",
            "you'd": "you would",
            "you'll": "you will",
            "you're": "you are",
            "you've": "you have"
        }

    def _download_nltk_data(self) -> None:
        """Download required NLTK data packages."""
        print("Checking NLTK data packages...")
        for package in config.NLTK_DATA_PACKAGES:
            try:
                nltk.data.find(f'tokenizers/{package}' if package == 'punkt'
                             else f'corpora/{package}' if package in ['stopwords', 'wordnet', 'omw-1.4']
                             else f'taggers/{package}')
            except LookupError:
                print(f"Downloading NLTK package: {package}")
                nltk.download(package, quiet=True)
        print("NLTK data packages ready.")

    def load_csv(self, file_path: Path, has_header: bool = False) -> pd.DataFrame:
        """
        Load CSV dataset with automatic encoding detection.

        Args:
            file_path: Path to CSV file
            has_header: Whether CSV has header row

        Returns:
            DataFrame with columns ['label', 'message']
        """
        print(f"Loading data from {file_path}...")

        # Try different encodings
        df = None
        for encoding in config.CSV_ENCODING_OPTIONS:
            try:
                if has_header:
                    df = pd.read_csv(file_path, encoding=encoding)
                else:
                    df = pd.read_csv(file_path, encoding=encoding,
                                   names=config.CSV_COLUMN_NAMES, header=None)
                print(f"Successfully loaded with encoding: {encoding}")
                break
            except (UnicodeDecodeError, Exception) as e:
                continue

        if df is None:
            raise ValueError(f"Could not read {file_path} with any supported encoding")

        # Handle missing values
        initial_rows = len(df)
        df = df.dropna(subset=['label', 'message'])
        removed_rows = initial_rows - len(df)

        if removed_rows > 0:
            print(f"Removed {removed_rows} rows with missing values")

        print(f"Loaded {len(df)} messages")
        print(f"Class distribution:\n{df['label'].value_counts()}")

        return df

    def clean_text(self, text: str) -> str:
        """
        Clean text by removing HTML, special characters, and normalizing.

        Args:
            text: Raw text string

        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""

        # Remove HTML tags
        if config.REMOVE_HTML:
            text = re.sub(r'<[^>]+>', '', text)

        # Convert to lowercase
        if config.CONVERT_TO_LOWERCASE:
            text = text.lower()

        # Expand contractions
        if config.EXPAND_CONTRACTIONS:
            text = self._expand_contractions(text)

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Remove numbers (optional)
        if config.REMOVE_NUMBERS:
            text = re.sub(r'\d+', '', text)

        # Remove special characters (keep basic punctuation)
        if config.REMOVE_SPECIAL_CHARS:
            text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)

        # Remove extra whitespace
        if config.REMOVE_EXTRA_WHITESPACE:
            text = re.sub(r'\s+', ' ', text).strip()

        return text

    def _expand_contractions(self, text: str) -> str:
        """Expand contractions like don't -> do not."""
        for contraction, expansion in self.contractions.items():
            text = re.sub(r'\b' + contraction + r'\b', expansion, text, flags=re.IGNORECASE)
        return text

    def normalize_text(self, text: str) -> str:
        """
        Normalize text using stemming/lemmatization and stopword removal.

        Args:
            text: Cleaned text string

        Returns:
            Normalized text string
        """
        if not text:
            return ""

        # Tokenize
        try:
            tokens = word_tokenize(text)
        except:
            tokens = text.split()

        # Remove stopwords
        if config.REMOVE_STOPWORDS:
            tokens = [word for word in tokens if word.lower() not in self.stopwords]

        # Apply stemming or lemmatization
        if config.USE_STEMMING:
            tokens = [self.stemmer.stem(word) for word in tokens]
        elif config.USE_LEMMATIZATION:
            tokens = [self.lemmatizer.lemmatize(word) for word in tokens]

        return ' '.join(tokens)

    def extract_text_features(self, text: str) -> Dict[str, float]:
        """
        Extract statistical features from text.

        Args:
            text: Original text string

        Returns:
            Dictionary of feature values
        """
        features = {}

        if config.INCLUDE_TEXT_LENGTH:
            features['text_length'] = len(text)

        if config.INCLUDE_DIGIT_RATIO:
            total_chars = len(text)
            digit_count = sum(c.isdigit() for c in text)
            features['digit_ratio'] = digit_count / total_chars if total_chars > 0 else 0.0

        if config.INCLUDE_UPPERCASE_RATIO:
            letters = [c for c in text if c.isalpha()]
            uppercase_count = sum(c.isupper() for c in letters)
            features['uppercase_ratio'] = uppercase_count / len(letters) if letters else 0.0

        return features

    def preprocess_dataframe(self, df: pd.DataFrame, show_progress: bool = True) -> pd.DataFrame:
        """
        Apply full preprocessing pipeline to DataFrame.

        Args:
            df: DataFrame with 'label' and 'message' columns
            show_progress: Whether to show progress bar

        Returns:
            DataFrame with additional processed columns
        """
        print("Preprocessing text data...")

        # Store original messages
        df['original_message'] = df['message'].copy()

        # Apply cleaning and normalization
        tqdm.pandas(desc="Cleaning text", disable=not show_progress)
        df['cleaned_text'] = df['message'].progress_apply(self.clean_text)

        tqdm.pandas(desc="Normalizing text", disable=not show_progress)
        df['normalized_text'] = df['cleaned_text'].progress_apply(self.normalize_text)

        # Extract text features
        if any([config.INCLUDE_TEXT_LENGTH, config.INCLUDE_DIGIT_RATIO,
                config.INCLUDE_UPPERCASE_RATIO]):
            print("Extracting text features...")
            feature_dicts = df['original_message'].apply(self.extract_text_features)
            feature_df = pd.DataFrame(list(feature_dicts))
            df = pd.concat([df, feature_df], axis=1)

        # Clean up: replace empty strings with space and remove NaN
        df['normalized_text'] = df['normalized_text'].fillna(' ')
        df['normalized_text'] = df['normalized_text'].replace('', ' ')

        # Remove any rows that still have invalid data
        initial_len = len(df)
        df = df.dropna(subset=['label', 'normalized_text'])
        if len(df) < initial_len:
            print(f"Removed {initial_len - len(df)} invalid rows")

        return df

    def create_tfidf_features(self, texts: pd.Series,
                            fit: bool = True) -> Tuple[np.ndarray, TfidfVectorizer]:
        """
        Create TF-IDF features from text.

        Args:
            texts: Series of normalized text
            fit: Whether to fit vectorizer (True for training, False for test)

        Returns:
            Tuple of (feature matrix, vectorizer)
        """
        print("Creating TF-IDF features...")

        if fit or self.vectorizer is None:
            self.vectorizer = TfidfVectorizer(
                max_features=config.TFIDF_MAX_FEATURES,
                ngram_range=config.TFIDF_NGRAM_RANGE,
                max_df=config.TFIDF_MAX_DF,
                min_df=config.TFIDF_MIN_DF
            )
            tfidf_matrix = self.vectorizer.fit_transform(texts)
            print(f"TF-IDF vocabulary size: {len(self.vectorizer.vocabulary_)}")
        else:
            tfidf_matrix = self.vectorizer.transform(texts)

        return tfidf_matrix, self.vectorizer

    def encode_labels(self, labels: pd.Series, fit: bool = True) -> np.ndarray:
        """
        Encode text labels to numeric.

        Args:
            labels: Series of text labels
            fit: Whether to fit encoder

        Returns:
            Array of encoded labels
        """
        if fit or self.label_encoder is None:
            self.label_encoder = LabelEncoder()
            encoded = self.label_encoder.fit_transform(labels)
            label_mapping = dict(zip(
                self.label_encoder.classes_,
                self.label_encoder.transform(self.label_encoder.classes_)
            ))
            print(f"Label encoding: {label_mapping}")
        else:
            encoded = self.label_encoder.transform(labels)

        return encoded

    def split_data(self, X: np.ndarray, y: np.ndarray,
                  test_size: float = None,
                  random_state: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into training and testing sets.

        Args:
            X: Feature matrix
            y: Labels
            test_size: Proportion for test set
            random_state: Random seed

        Returns:
            X_train, X_test, y_train, y_test
        """
        test_size = test_size or config.TEST_SIZE
        random_state = random_state or config.RANDOM_STATE

        print(f"Splitting data: {int((1-test_size)*100)}/{int(test_size*100)} train/test split...")

        stratify = y if config.STRATIFY else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify
        )

        print(f"Training set size: {len(X_train)}")
        print(f"Testing set size: {len(X_test)}")
        print(f"Training set class distribution: {np.bincount(y_train)}")
        print(f"Testing set class distribution: {np.bincount(y_test)}")

        return X_train, X_test, y_train, y_test

    def save_processed_data(self, df: pd.DataFrame, output_path: Path = None) -> None:
        """
        Save processed DataFrame to CSV.

        Args:
            df: Processed DataFrame
            output_path: Path to save file
        """
        output_path = output_path or config.CLEANED_DATA_FILE
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Saving processed data to {output_path}...")
        df.to_csv(output_path, index=False)
        print("Processed data saved.")

    def save_artifacts(self, vectorizer_path: Path = None,
                      encoder_path: Path = None) -> None:
        """
        Save vectorizer and label encoder.

        Args:
            vectorizer_path: Path to save vectorizer
            encoder_path: Path to save label encoder
        """
        vectorizer_path = vectorizer_path or config.VECTORIZER_FILE
        encoder_path = encoder_path or config.LABEL_ENCODER_FILE

        print("Saving preprocessing artifacts...")

        if self.vectorizer:
            joblib.dump(self.vectorizer, vectorizer_path)
            print(f"Vectorizer saved to {vectorizer_path}")

        if self.label_encoder:
            joblib.dump(self.label_encoder, encoder_path)
            print(f"Label encoder saved to {encoder_path}")

    def load_artifacts(self, vectorizer_path: Path = None,
                      encoder_path: Path = None) -> None:
        """
        Load saved vectorizer and label encoder.

        Args:
            vectorizer_path: Path to vectorizer file
            encoder_path: Path to label encoder file
        """
        vectorizer_path = vectorizer_path or config.VECTORIZER_FILE
        encoder_path = encoder_path or config.LABEL_ENCODER_FILE

        print("Loading preprocessing artifacts...")

        if vectorizer_path.exists():
            self.vectorizer = joblib.load(vectorizer_path)
            print(f"Vectorizer loaded from {vectorizer_path}")

        if encoder_path.exists():
            self.label_encoder = joblib.load(encoder_path)
            print(f"Label encoder loaded from {encoder_path}")


def main():
    """
    Main function to demonstrate preprocessing pipeline.
    """
    print("=" * 80)
    print("SPAM EMAIL/SMS CLASSIFIER - DATA PREPROCESSING")
    print("=" * 80)
    print()

    # Initialize preprocessor
    preprocessor = DataPreprocessor()

    # Load data
    df = preprocessor.load_csv(config.RAW_DATA_FILE, has_header=False)

    # Preprocess data
    df = preprocessor.preprocess_dataframe(df)

    # Save processed data
    preprocessor.save_processed_data(df)

    # Create TF-IDF features
    tfidf_matrix, vectorizer = preprocessor.create_tfidf_features(df['normalized_text'])

    # Encode labels
    y = preprocessor.encode_labels(df['label'])

    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(tfidf_matrix.toarray(), y)

    # Save artifacts
    preprocessor.save_artifacts()

    print()
    print("=" * 80)
    print("PREPROCESSING COMPLETE!")
    print("=" * 80)
    print(f"Processed data saved to: {config.CLEANED_DATA_FILE}")
    print(f"Vectorizer saved to: {config.VECTORIZER_FILE}")
    print(f"Label encoder saved to: {config.LABEL_ENCODER_FILE}")
    print()
    print("Next steps:")
    print("1. Run model training: python src/model_training.py")
    print("2. Or start web app: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
