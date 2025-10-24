"""
Model Prediction Module for Spam Email/SMS Classifier.

This module handles:
- Loading trained models
- Single message prediction
- Batch prediction from CSV
- Confidence scoring
"""

import warnings
from typing import Dict, List, Union, Optional
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import joblib

# Import preprocessing and config
import sys
sys.path.append(str(Path(__file__).parent.parent))
import config
from src.data_preprocessing import DataPreprocessor

warnings.filterwarnings('ignore')


class SpamPredictor:
    """
    Spam classifier prediction interface.

    Provides methods for single and batch predictions with confidence scores.
    """

    def __init__(self, model_path: Path = None,
                 vectorizer_path: Path = None,
                 encoder_path: Path = None):
        """
        Initialize predictor with trained model and artifacts.

        Args:
            model_path: Path to trained model
            vectorizer_path: Path to TF-IDF vectorizer
            encoder_path: Path to label encoder
        """
        self.model_path = model_path or config.MODEL_FILE
        self.vectorizer_path = vectorizer_path or config.VECTORIZER_FILE
        self.encoder_path = encoder_path or config.LABEL_ENCODER_FILE

        # Initialize preprocessor
        self.preprocessor = DataPreprocessor()

        # Load model and artifacts
        self.load_model()

    def load_model(self) -> None:
        """Load trained model, vectorizer, and label encoder."""
        print("Loading model and artifacts...")

        # Check if files exist
        missing_files = []
        for name, path in [
            ('Model', self.model_path),
            ('Vectorizer', self.vectorizer_path),
            ('Label Encoder', self.encoder_path)
        ]:
            if not path.exists():
                missing_files.append(f"{name}: {path}")

        if missing_files:
            error_msg = "Missing required files:\n" + "\n".join(missing_files)
            error_msg += "\n\nPlease run model training first: python src/model_training.py"
            raise FileNotFoundError(error_msg)

        # Load model
        self.model = joblib.load(self.model_path)
        print(f"Model loaded from {self.model_path}")

        # Load preprocessing artifacts
        self.preprocessor.load_artifacts(self.vectorizer_path, self.encoder_path)

        print("All artifacts loaded successfully!")

    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text using same pipeline as training.

        Args:
            text: Raw text

        Returns:
            Preprocessed text
        """
        # Handle edge cases
        if not text or not isinstance(text, str):
            return ""

        if len(text) > config.MAX_MESSAGE_LENGTH:
            print(f"Warning: Text length ({len(text)}) exceeds maximum "
                  f"({config.MAX_MESSAGE_LENGTH}). Truncating...")
            text = text[:config.MAX_MESSAGE_LENGTH]

        # Clean and normalize
        cleaned = self.preprocessor.clean_text(text)
        normalized = self.preprocessor.normalize_text(cleaned)

        return normalized

    def predict_single(self, text: str, threshold: float = None) -> Dict[str, any]:
        """
        Predict spam classification for a single message.

        Args:
            text: Message text
            threshold: Classification threshold (default: 0.5)

        Returns:
            Dictionary with prediction details
        """
        threshold = threshold or config.PREDICTION_THRESHOLD

        # Handle empty text
        if not text or not text.strip():
            return {
                'original_text': text,
                'predicted_label': config.EMPTY_MESSAGE_DEFAULT,
                'predicted_class': config.LABEL_MAPPING[config.EMPTY_MESSAGE_DEFAULT],
                'spam_probability': 0.0,
                'ham_probability': 1.0,
                'confidence': config.EMPTY_MESSAGE_CONFIDENCE,
                'threshold': threshold
            }

        # Preprocess
        preprocessed = self.preprocess_text(text)

        # Vectorize
        X = self.preprocessor.vectorizer.transform([preprocessed])

        # Predict
        prediction = self.model.predict(X)[0]

        # Get probability if available
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X)[0]
            spam_prob = proba[1]
            ham_prob = proba[0]
        elif hasattr(self.model, 'decision_function'):
            # For SVM, convert decision function to probability-like score
            decision = self.model.decision_function(X)[0]
            # Sigmoid function to convert to probability
            spam_prob = 1 / (1 + np.exp(-decision))
            ham_prob = 1 - spam_prob
        else:
            # Fallback: use prediction as probability
            spam_prob = 1.0 if prediction == 1 else 0.0
            ham_prob = 1.0 - spam_prob

        # Apply threshold
        final_prediction = 1 if spam_prob >= threshold else 0

        # Calculate confidence (distance from threshold)
        confidence = abs(spam_prob - threshold)

        # Decode label
        predicted_label = self.preprocessor.label_encoder.inverse_transform([final_prediction])[0]

        return {
            'original_text': text,
            'preprocessed_text': preprocessed,
            'predicted_label': predicted_label,
            'predicted_class': final_prediction,
            'spam_probability': float(spam_prob),
            'ham_probability': float(ham_prob),
            'confidence': float(confidence),
            'threshold': threshold
        }

    def predict_batch(self, messages: List[str],
                     threshold: float = None) -> pd.DataFrame:
        """
        Predict spam classification for multiple messages.

        Args:
            messages: List of message texts
            threshold: Classification threshold

        Returns:
            DataFrame with predictions
        """
        print(f"Predicting {len(messages)} messages...")

        results = []
        for msg in messages:
            result = self.predict_single(msg, threshold)
            results.append(result)

        df = pd.DataFrame(results)

        # Add summary statistics
        spam_count = (df['predicted_class'] == 1).sum()
        ham_count = (df['predicted_class'] == 0).sum()
        avg_confidence = df['confidence'].mean()

        print(f"\nPrediction Summary:")
        print(f"  Total messages: {len(messages)}")
        print(f"  Spam: {spam_count} ({spam_count/len(messages)*100:.1f}%)")
        print(f"  Ham: {ham_count} ({ham_count/len(messages)*100:.1f}%)")
        print(f"  Average confidence: {avg_confidence:.4f}")

        return df

    def predict_from_csv(self, csv_path: Path,
                        message_column: str = 'message',
                        output_path: Path = None,
                        threshold: float = None) -> pd.DataFrame:
        """
        Predict spam classification from CSV file.

        Args:
            csv_path: Path to CSV file with messages
            message_column: Name of column containing messages
            output_path: Path to save results (optional)
            threshold: Classification threshold

        Returns:
            DataFrame with predictions
        """
        print(f"Loading messages from {csv_path}...")

        # Read CSV
        df = pd.read_csv(csv_path)

        if message_column not in df.columns:
            raise ValueError(f"Column '{message_column}' not found in CSV. "
                           f"Available columns: {list(df.columns)}")

        messages = df[message_column].tolist()

        # Predict
        predictions_df = self.predict_batch(messages, threshold)

        # Merge with original data if needed
        if len(df.columns) > 1:
            predictions_df = pd.concat([df, predictions_df], axis=1)

        # Save results
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            predictions_df.to_csv(output_path, index=False)
            print(f"\nPredictions saved to {output_path}")

        return predictions_df

    def predict_interactive(self) -> None:
        """Interactive prediction mode."""
        print("=" * 80)
        print("SPAM CLASSIFIER - INTERACTIVE MODE")
        print("=" * 80)
        print("Enter messages to classify (type 'quit' to exit)")
        print()

        while True:
            try:
                text = input("\nEnter message: ").strip()

                if text.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break

                if not text:
                    print("Please enter a message.")
                    continue

                # Predict
                result = self.predict_single(text)

                # Display result
                print("\n" + "-" * 80)
                print(f"Prediction: {result['predicted_label'].upper()}")
                print(f"Spam probability: {result['spam_probability']:.2%}")
                print(f"Ham probability: {result['ham_probability']:.2%}")
                print(f"Confidence: {result['confidence']:.2%}")
                print("-" * 80)

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")


def main():
    """Main function with CLI interface."""
    parser = argparse.ArgumentParser(
        description='Spam Email/SMS Classifier - Prediction Tool'
    )
    parser.add_argument(
        '--text', '-t',
        type=str,
        help='Single message to classify'
    )
    parser.add_argument(
        '--file', '-f',
        type=str,
        help='CSV file with messages to classify'
    )
    parser.add_argument(
        '--column', '-c',
        type=str,
        default='message',
        help='Column name containing messages (default: message)'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Output file path for predictions'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=config.PREDICTION_THRESHOLD,
        help=f'Classification threshold (default: {config.PREDICTION_THRESHOLD})'
    )
    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Interactive mode'
    )

    args = parser.parse_args()

    # Initialize predictor
    try:
        predictor = SpamPredictor()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    # Single text prediction
    if args.text:
        result = predictor.predict_single(args.text, args.threshold)
        print("\n" + "=" * 80)
        print("PREDICTION RESULT")
        print("=" * 80)
        print(f"Text: {result['original_text']}")
        print(f"Prediction: {result['predicted_label'].upper()}")
        print(f"Spam probability: {result['spam_probability']:.2%}")
        print(f"Confidence: {result['confidence']:.2%}")

    # CSV file prediction
    elif args.file:
        output_path = Path(args.output) if args.output else None
        predictor.predict_from_csv(
            Path(args.file),
            args.column,
            output_path,
            args.threshold
        )

    # Interactive mode
    elif args.interactive:
        predictor.predict_interactive()

    # No arguments: show examples
    else:
        print("=" * 80)
        print("SPAM CLASSIFIER - PREDICTION EXAMPLES")
        print("=" * 80)
        print()

        # Example predictions
        examples = [
            "Congratulations! You've won $1000 cash prize. Click here to claim now!",
            "Hey, are we still meeting for dinner tonight at 7pm?",
            "URGENT: Your account will be suspended. Verify now at http://fake-bank.com",
            "Thanks for the help yesterday. Let me know when you're free next week."
        ]

        for i, text in enumerate(examples, 1):
            result = predictor.predict_single(text)
            print(f"\nExample {i}:")
            print(f"Text: {text}")
            print(f"Prediction: {result['predicted_label'].upper()} "
                  f"({result['spam_probability']:.1%} spam)")
            print("-" * 80)

        print("\nUsage examples:")
        print("  Single prediction:  python src/model_prediction.py --text 'Your message here'")
        print("  CSV file:          python src/model_prediction.py --file data.csv --output results.csv")
        print("  Interactive mode:  python src/model_prediction.py --interactive")
        print("  Help:             python src/model_prediction.py --help")


if __name__ == "__main__":
    main()
