"""
Model Training Module for Spam Email/SMS Classifier.

This module handles:
- Training multiple classification algorithms
- Hyperparameter tuning with Grid Search
- Cross-validation
- Model evaluation with comprehensive metrics
- Model persistence
"""

import time
import warnings
from typing import Dict, Tuple, Any, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm

# Scikit-learn imports
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

# Import preprocessing and config
import sys
sys.path.append(str(Path(__file__).parent.parent))
import config
from src.data_preprocessing import DataPreprocessor

warnings.filterwarnings('ignore')


class SpamClassifierTrainer:
    """
    Comprehensive trainer for spam classification models.

    Supports multiple algorithms, hyperparameter tuning, and evaluation.
    """

    def __init__(self):
        """Initialize the trainer."""
        self.model = None
        self.model_name = None
        self.best_params = None
        self.training_time = None
        self.metrics = {}

    def get_model(self, model_name: str, use_grid_search: bool = False) -> Any:
        """
        Get classifier instance based on model name.

        Args:
            model_name: Name of the model ('naive_bayes', 'svm', etc.)
            use_grid_search: Whether to return GridSearchCV instance

        Returns:
            Model instance or GridSearchCV instance
        """
        if model_name not in config.MODEL_CONFIGS:
            raise ValueError(f"Unknown model: {model_name}. "
                           f"Available: {config.get_all_model_names()}")

        model_config = config.MODEL_CONFIGS[model_name]

        # Create base model
        if model_name == 'naive_bayes':
            base_model = MultinomialNB(**model_config['params'])
        elif model_name == 'svm':
            base_model = LinearSVC(**model_config['params'])
        elif model_name == 'random_forest':
            base_model = RandomForestClassifier(**model_config['params'])
        elif model_name == 'logistic_regression':
            base_model = LogisticRegression(**model_config['params'])
        else:
            raise ValueError(f"Model {model_name} not implemented")

        # Wrap in GridSearchCV if requested
        if use_grid_search and config.USE_GRID_SEARCH:
            print(f"Setting up Grid Search for {model_config['name']}...")
            grid_search = GridSearchCV(
                base_model,
                param_grid=model_config['grid_search_params'],
                cv=config.GRID_SEARCH_CV,
                scoring=config.GRID_SEARCH_SCORING,
                n_jobs=config.GRID_SEARCH_N_JOBS,
                verbose=1
            )
            return grid_search

        return base_model

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              model_name: str = 'naive_bayes',
              use_grid_search: bool = True) -> Any:
        """
        Train a classification model.

        Args:
            X_train: Training features
            y_train: Training labels
            model_name: Name of model to train
            use_grid_search: Whether to use hyperparameter tuning

        Returns:
            Trained model
        """
        print("=" * 80)
        print(f"TRAINING: {config.MODEL_CONFIGS[model_name]['name']}")
        print("=" * 80)

        self.model_name = model_name
        start_time = time.time()

        # Get model
        self.model = self.get_model(model_name, use_grid_search)

        # Train model
        print(f"Training on {len(X_train)} samples...")
        self.model.fit(X_train, y_train)

        self.training_time = time.time() - start_time

        # Extract best parameters if using grid search
        if use_grid_search and hasattr(self.model, 'best_params_'):
            self.best_params = self.model.best_params_
            print(f"\nBest parameters: {self.best_params}")
            print(f"Best CV score: {self.model.best_score_:.4f}")

        print(f"Training completed in {self.training_time:.2f} seconds")

        return self.model

    def cross_validate(self, X: np.ndarray, y: np.ndarray,
                      model_name: str = 'naive_bayes') -> Dict[str, float]:
        """
        Perform cross-validation on the model.

        Args:
            X: Feature matrix
            y: Labels
            model_name: Name of model

        Returns:
            Dictionary with CV scores
        """
        print(f"\nPerforming {config.CV_FOLDS}-fold cross-validation...")

        model = self.get_model(model_name, use_grid_search=False)

        cv_scores = cross_val_score(
            model, X, y,
            cv=config.CV_FOLDS,
            scoring='f1',
            n_jobs=-1
        )

        cv_results = {
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores
        }

        print(f"CV F1 Score: {cv_results['cv_mean']:.4f} (+/- {cv_results['cv_std']:.4f})")

        return cv_results

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate model on test set.

        Args:
            X_test: Test features
            y_test: Test labels

        Returns:
            Dictionary with evaluation metrics
        """
        print("\n" + "=" * 80)
        print("MODEL EVALUATION")
        print("=" * 80)

        # Make predictions
        y_pred = self.model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        # Per-class metrics
        precision_per_class = precision_score(y_test, y_pred, average=None)
        recall_per_class = recall_score(y_test, y_pred, average=None)
        f1_per_class = f1_score(y_test, y_pred, average=None)

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        # AUC-ROC (if model supports probability predictions)
        auc_roc = None
        if hasattr(self.model, 'predict_proba'):
            y_proba = self.model.predict_proba(X_test)[:, 1]
            auc_roc = roc_auc_score(y_test, y_proba)
        elif hasattr(self.model, 'decision_function'):
            y_score = self.model.decision_function(X_test)
            auc_roc = roc_auc_score(y_test, y_score)

        # Store metrics
        self.metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'confusion_matrix': cm,
            'auc_roc': auc_roc,
            'classification_report': classification_report(y_test, y_pred)
        }

        # Print results
        print(f"\nAccuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        if auc_roc:
            print(f"AUC-ROC:   {auc_roc:.4f}")

        print("\nPer-Class Metrics:")
        print(f"Class 0 (Ham)  - Precision: {precision_per_class[0]:.4f}, "
              f"Recall: {recall_per_class[0]:.4f}, F1: {f1_per_class[0]:.4f}")
        print(f"Class 1 (Spam) - Precision: {precision_per_class[1]:.4f}, "
              f"Recall: {recall_per_class[1]:.4f}, F1: {f1_per_class[1]:.4f}")

        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(self.metrics['classification_report'])

        # Check if meets targets
        self._check_performance_targets()

        return self.metrics

    def _check_performance_targets(self) -> None:
        """Check if model meets performance targets."""
        print("\n" + "=" * 80)
        print("PERFORMANCE TARGET CHECK")
        print("=" * 80)

        targets = [
            ("Accuracy", self.metrics['accuracy'], config.TARGET_ACCURACY),
            ("F1 Score", self.metrics['f1_score'], config.TARGET_F1_SCORE),
            ("Spam Recall", self.metrics['recall_per_class'][1], config.TARGET_SPAM_RECALL),
            ("Spam Precision", self.metrics['precision_per_class'][1], config.TARGET_SPAM_PRECISION)
        ]

        for name, value, target in targets:
            status = "✓ PASS" if value >= target else "✗ FAIL"
            print(f"{name:15s}: {value:.4f} (target: {target:.2f}) {status}")

    def save_model(self, model_path: Path = None,
                   save_metadata: bool = True) -> None:
        """
        Save trained model to disk.

        Args:
            model_path: Path to save model
            save_metadata: Whether to save metadata
        """
        model_path = model_path or config.MODEL_FILE
        model_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\nSaving model to {model_path}...")

        # Save model
        joblib.dump(self.model, model_path)

        # Save metadata
        if save_metadata:
            metadata = {
                'model_name': self.model_name,
                'model_type': config.MODEL_CONFIGS[self.model_name]['name'],
                'best_params': self.best_params,
                'training_time': self.training_time,
                'metrics': {
                    'accuracy': self.metrics.get('accuracy'),
                    'precision': self.metrics.get('precision'),
                    'recall': self.metrics.get('recall'),
                    'f1_score': self.metrics.get('f1_score'),
                    'auc_roc': self.metrics.get('auc_roc')
                },
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }

            metadata_path = model_path.parent / 'model_metadata.pkl'
            joblib.dump(metadata, metadata_path)
            print(f"Model metadata saved to {metadata_path}")

        print("Model saved successfully!")

    def load_model(self, model_path: Path = None) -> Any:
        """
        Load trained model from disk.

        Args:
            model_path: Path to model file

        Returns:
            Loaded model
        """
        model_path = model_path or config.MODEL_FILE

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        print(f"Loading model from {model_path}...")
        self.model = joblib.load(model_path)

        # Load metadata if available
        metadata_path = model_path.parent / 'model_metadata.pkl'
        if metadata_path.exists():
            metadata = joblib.load(metadata_path)
            self.model_name = metadata.get('model_name')
            self.best_params = metadata.get('best_params')
            print(f"Model: {metadata.get('model_type')}")
            print(f"Trained: {metadata.get('timestamp')}")

        print("Model loaded successfully!")
        return self.model


def train_all_models(X_train: np.ndarray, y_train: np.ndarray,
                    X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    """
    Train and compare all available models.

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels

    Returns:
        DataFrame with comparison results
    """
    results = []

    for model_name in config.get_all_model_names():
        print("\n\n")
        trainer = SpamClassifierTrainer()

        # Train
        trainer.train(X_train, y_train, model_name, use_grid_search=True)

        # Evaluate
        metrics = trainer.evaluate(X_test, y_test)

        # Store results
        results.append({
            'Model': config.MODEL_CONFIGS[model_name]['name'],
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1 Score': metrics['f1_score'],
            'AUC-ROC': metrics['auc_roc'] if metrics['auc_roc'] else 0,
            'Spam Precision': metrics['precision_per_class'][1],
            'Spam Recall': metrics['recall_per_class'][1],
            'Training Time (s)': trainer.training_time
        })

    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values('F1 Score', ascending=False)

    return comparison_df


def main():
    """
    Main function to demonstrate model training pipeline.
    """
    print("=" * 80)
    print("SPAM EMAIL/SMS CLASSIFIER - MODEL TRAINING")
    print("=" * 80)
    print()

    # Check if preprocessed data exists
    if not config.CLEANED_DATA_FILE.exists():
        print("Error: Preprocessed data not found!")
        print("Please run data_preprocessing.py first.")
        return

    # Initialize preprocessor and load artifacts
    print("Loading preprocessed data and artifacts...")
    preprocessor = DataPreprocessor()
    preprocessor.load_artifacts()

    # Load cleaned data
    df = pd.read_csv(config.CLEANED_DATA_FILE)
    print(f"Loaded {len(df)} samples")

    # Remove rows with missing normalized_text
    initial_count = len(df)
    df = df.dropna(subset=['normalized_text', 'label'])
    if len(df) < initial_count:
        print(f"Removed {initial_count - len(df)} rows with missing data")

    # Fill empty strings with space to avoid issues
    df['normalized_text'] = df['normalized_text'].replace('', ' ')
    print(f"Using {len(df)} samples for training")

    # Create features
    tfidf_matrix, _ = preprocessor.create_tfidf_features(
        df['normalized_text'], fit=False
    )

    # Encode labels
    y = preprocessor.encode_labels(df['label'], fit=False)

    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        tfidf_matrix.toarray(), y
    )

    print("\n" + "=" * 80)
    print("TRAINING MODELS")
    print("=" * 80)

    # Train best single model (you can change this)
    best_model_name = 'naive_bayes'  # or 'svm', 'random_forest', 'logistic_regression'

    trainer = SpamClassifierTrainer()
    trainer.train(X_train, y_train, best_model_name, use_grid_search=True)
    trainer.evaluate(X_test, y_test)
    trainer.save_model()

    # Optionally: Train and compare all models
    print("\n" + "=" * 80)
    print("COMPARING ALL MODELS")
    print("=" * 80)

    comparison_df = train_all_models(X_train, y_train, X_test, y_test)

    print("\n" + "=" * 80)
    print("MODEL COMPARISON RESULTS")
    print("=" * 80)
    print(comparison_df.to_string(index=False))

    # Save comparison results
    comparison_path = config.REPORTS_DIR / 'model_comparison.csv'
    comparison_df.to_csv(comparison_path, index=False)
    print(f"\nComparison results saved to {comparison_path}")

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print("=" * 80)
    print(f"Best model saved to: {config.MODEL_FILE}")
    print("\nNext steps:")
    print("1. Run predictions: python src/model_prediction.py")
    print("2. Generate visualizations: python src/visualization.py")
    print("3. Launch web app: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
