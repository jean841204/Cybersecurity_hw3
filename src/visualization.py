"""
Visualization Module for Spam Email/SMS Classifier.

This module generates charts and plots for:
- Exploratory data analysis
- Model performance evaluation
- Feature importance
- Threshold analysis
"""

import warnings
from typing import Optional, List, Tuple
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import joblib

# Scikit-learn metrics
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)

# Import config
import sys
sys.path.append(str(Path(__file__).parent.parent))
import config

warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = config.FIGURE_SIZE
plt.rcParams['figure.dpi'] = config.FIGURE_DPI
plt.rcParams['font.size'] = config.TICK_FONTSIZE

# Try to configure Chinese font
try:
    plt.rcParams['font.sans-serif'] = [config.CHINESE_FONT, 'Arial', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
except:
    pass


class SpamVisualizer:
    """
    Visualization generator for spam classification analysis.
    """

    def __init__(self, save_dir: Path = None):
        """
        Initialize visualizer.

        Args:
            save_dir: Directory to save plots
        """
        self.save_dir = save_dir or config.VISUALIZATIONS_DIR
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _save_plot(self, filename: str) -> None:
        """Save current plot to file."""
        filepath = self.save_dir / filename
        plt.savefig(filepath, dpi=config.FIGURE_DPI, bbox_inches='tight')
        print(f"Plot saved: {filepath}")

    # ========================================================================
    # Data Exploration Visualizations
    # ========================================================================

    def plot_class_distribution(self, labels: pd.Series,
                                save: bool = True) -> None:
        """
        Plot class distribution bar chart.

        Args:
            labels: Series of labels
            save: Whether to save plot
        """
        plt.figure(figsize=config.FIGURE_SIZE)

        counts = labels.value_counts()
        percentages = labels.value_counts(normalize=True) * 100

        ax = counts.plot(kind='bar', color=[config.COLOR_HAM, config.COLOR_SPAM])
        ax.set_title('Class Distribution', fontsize=config.TITLE_FONTSIZE, fontweight='bold')
        ax.set_xlabel('Class', fontsize=config.LABEL_FONTSIZE)
        ax.set_ylabel('Count', fontsize=config.LABEL_FONTSIZE)
        ax.set_xticklabels(counts.index, rotation=0)

        # Add percentage labels on bars
        for i, (count, pct) in enumerate(zip(counts, percentages)):
            ax.text(i, count, f'{count}\n({pct:.1f}%)',
                   ha='center', va='bottom', fontsize=config.LABEL_FONTSIZE)

        plt.tight_layout()

        if save:
            self._save_plot('class_distribution.png')

        plt.show()

    def plot_text_length_distribution(self, df: pd.DataFrame,
                                      save: bool = True) -> None:
        """
        Plot text length distribution histogram.

        Args:
            df: DataFrame with 'label' and 'text_length' columns
            save: Whether to save plot
        """
        plt.figure(figsize=config.FIGURE_SIZE)

        # Separate by class
        spam_lengths = df[df['label'] == 'spam']['text_length']
        ham_lengths = df[df['label'] == 'ham']['text_length']

        plt.hist(ham_lengths, bins=50, alpha=0.6, label='Ham',
                color=config.COLOR_HAM, edgecolor='black')
        plt.hist(spam_lengths, bins=50, alpha=0.6, label='Spam',
                color=config.COLOR_SPAM, edgecolor='black')

        # Add mean lines
        plt.axvline(ham_lengths.mean(), color=config.COLOR_HAM,
                   linestyle='--', linewidth=2, label=f'Ham Mean: {ham_lengths.mean():.0f}')
        plt.axvline(spam_lengths.mean(), color=config.COLOR_SPAM,
                   linestyle='--', linewidth=2, label=f'Spam Mean: {spam_lengths.mean():.0f}')

        plt.title('Text Length Distribution by Class',
                 fontsize=config.TITLE_FONTSIZE, fontweight='bold')
        plt.xlabel('Text Length (characters)', fontsize=config.LABEL_FONTSIZE)
        plt.ylabel('Frequency', fontsize=config.LABEL_FONTSIZE)
        plt.legend(fontsize=config.LEGEND_FONTSIZE)
        plt.tight_layout()

        if save:
            self._save_plot('text_length_distribution.png')

        plt.show()

    def generate_wordcloud(self, texts: List[str], title: str,
                          color_scheme: str = 'viridis',
                          save: bool = True,
                          filename: str = None) -> None:
        """
        Generate word cloud from texts.

        Args:
            texts: List of text strings
            title: Plot title
            color_scheme: Color scheme for word cloud
            save: Whether to save plot
            filename: Custom filename for saving
        """
        # Combine all texts
        combined_text = ' '.join(texts)

        # Generate word cloud
        wordcloud = WordCloud(
            width=config.WORDCLOUD_WIDTH,
            height=config.WORDCLOUD_HEIGHT,
            max_words=config.WORDCLOUD_MAX_WORDS,
            background_color=config.WORDCLOUD_BACKGROUND,
            colormap=color_scheme
        ).generate(combined_text)

        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title, fontsize=config.TITLE_FONTSIZE, fontweight='bold', pad=20)
        plt.tight_layout()

        if save:
            fname = filename or f"wordcloud_{title.lower().replace(' ', '_')}.png"
            self._save_plot(fname)

        plt.show()

    def plot_top_words(self, texts: List[str], title: str,
                      n_words: int = None,
                      save: bool = True,
                      filename: str = None) -> None:
        """
        Plot top frequent words bar chart.

        Args:
            texts: List of text strings
            title: Plot title
            n_words: Number of top words to show
            save: Whether to save plot
            filename: Custom filename
        """
        n_words = n_words or config.TOP_WORDS_COUNT

        # Count words
        all_words = ' '.join(texts).split()
        word_counts = Counter(all_words)
        top_words = word_counts.most_common(n_words)

        words, counts = zip(*top_words)

        plt.figure(figsize=(12, 6))
        # Get colors from palette
        colors = sns.color_palette(config.COLOR_PALETTE, n_colors=len(words))
        plt.barh(range(len(words)), counts, color=colors)
        plt.yticks(range(len(words)), words)
        plt.gca().invert_yaxis()
        plt.title(title, fontsize=config.TITLE_FONTSIZE, fontweight='bold')
        plt.xlabel('Frequency', fontsize=config.LABEL_FONTSIZE)
        plt.ylabel('Words', fontsize=config.LABEL_FONTSIZE)
        plt.tight_layout()

        if save:
            fname = filename or f"top_words_{title.lower().replace(' ', '_')}.png"
            self._save_plot(fname)

        plt.show()

    # ========================================================================
    # Model Performance Visualizations
    # ========================================================================

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             labels: List[str] = None,
                             save: bool = True) -> None:
        """
        Plot confusion matrix heatmap.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Class labels
            save: Whether to save plot
        """
        labels = labels or ['Ham', 'Spam']

        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels,
                   cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix', fontsize=config.TITLE_FONTSIZE, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=config.LABEL_FONTSIZE)
        plt.ylabel('True Label', fontsize=config.LABEL_FONTSIZE)
        plt.tight_layout()

        if save:
            self._save_plot('confusion_matrix.png')

        plt.show()

    def plot_roc_curve(self, y_true: np.ndarray, y_scores: np.ndarray,
                      save: bool = True) -> None:
        """
        Plot ROC curve.

        Args:
            y_true: True labels
            y_scores: Prediction scores/probabilities
            save: Whether to save plot
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=config.FIGURE_SIZE)
        plt.plot(fpr, tpr, color=config.COLOR_SPAM, lw=2,
                label=f'ROC Curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--',
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=config.LABEL_FONTSIZE)
        plt.ylabel('True Positive Rate', fontsize=config.LABEL_FONTSIZE)
        plt.title('Receiver Operating Characteristic (ROC) Curve',
                 fontsize=config.TITLE_FONTSIZE, fontweight='bold')
        plt.legend(loc='lower right', fontsize=config.LEGEND_FONTSIZE)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save:
            self._save_plot('roc_curve.png')

        plt.show()

    def plot_precision_recall_curve(self, y_true: np.ndarray,
                                    y_scores: np.ndarray,
                                    save: bool = True) -> None:
        """
        Plot Precision-Recall curve.

        Args:
            y_true: True labels
            y_scores: Prediction scores/probabilities
            save: Whether to save plot
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
        avg_precision = average_precision_score(y_true, y_scores)

        plt.figure(figsize=config.FIGURE_SIZE)
        plt.plot(recall, precision, color=config.COLOR_SPAM, lw=2,
                label=f'PR Curve (AP = {avg_precision:.3f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=config.LABEL_FONTSIZE)
        plt.ylabel('Precision', fontsize=config.LABEL_FONTSIZE)
        plt.title('Precision-Recall Curve',
                 fontsize=config.TITLE_FONTSIZE, fontweight='bold')
        plt.legend(loc='lower left', fontsize=config.LEGEND_FONTSIZE)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save:
            self._save_plot('precision_recall_curve.png')

        plt.show()

    def plot_feature_importance(self, feature_names: List[str],
                               importances: np.ndarray,
                               n_features: int = None,
                               save: bool = True) -> None:
        """
        Plot feature importance bar chart.

        Args:
            feature_names: List of feature names
            importances: Feature importance values
            n_features: Number of top features to show
            save: Whether to save plot
        """
        n_features = n_features or config.TOP_FEATURES_COUNT

        # Get top features
        indices = np.argsort(np.abs(importances))[-n_features:]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]

        plt.figure(figsize=(12, 8))
        colors = [config.COLOR_SPAM if x > 0 else config.COLOR_HAM
                 for x in top_importances]
        plt.barh(range(len(top_features)), top_importances, color=colors)
        plt.yticks(range(len(top_features)), top_features)
        plt.xlabel('Importance', fontsize=config.LABEL_FONTSIZE)
        plt.ylabel('Features', fontsize=config.LABEL_FONTSIZE)
        plt.title(f'Top {n_features} Feature Importances',
                 fontsize=config.TITLE_FONTSIZE, fontweight='bold')
        plt.tight_layout()

        if save:
            self._save_plot('feature_importance.png')

        plt.show()

    def plot_threshold_analysis(self, y_true: np.ndarray,
                                y_scores: np.ndarray,
                                save: bool = True) -> None:
        """
        Plot metrics vs threshold analysis.

        Args:
            y_true: True labels
            y_scores: Prediction scores/probabilities
            save: Whether to save plot
        """
        thresholds = np.linspace(0, 1, 100)
        precisions = []
        recalls = []
        f1_scores = []

        for threshold in thresholds:
            y_pred = (y_scores >= threshold).astype(int)
            from sklearn.metrics import precision_score, recall_score, f1_score

            precisions.append(precision_score(y_true, y_pred, zero_division=0))
            recalls.append(recall_score(y_true, y_pred, zero_division=0))
            f1_scores.append(f1_score(y_true, y_pred, zero_division=0))

        plt.figure(figsize=config.FIGURE_SIZE)
        plt.plot(thresholds, precisions, label='Precision', lw=2, color='blue')
        plt.plot(thresholds, recalls, label='Recall', lw=2, color='green')
        plt.plot(thresholds, f1_scores, label='F1 Score', lw=2, color='red')

        # Mark current threshold
        current_threshold = config.PREDICTION_THRESHOLD
        plt.axvline(current_threshold, color='gray', linestyle='--',
                   label=f'Current Threshold ({current_threshold})')

        # Mark optimal F1 threshold
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx]
        plt.axvline(optimal_threshold, color='purple', linestyle=':',
                   label=f'Optimal F1 Threshold ({optimal_threshold:.2f})')

        plt.xlabel('Threshold', fontsize=config.LABEL_FONTSIZE)
        plt.ylabel('Score', fontsize=config.LABEL_FONTSIZE)
        plt.title('Metrics vs Classification Threshold',
                 fontsize=config.TITLE_FONTSIZE, fontweight='bold')
        plt.legend(fontsize=config.LEGEND_FONTSIZE)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save:
            self._save_plot('threshold_analysis.png')

        plt.show()


def main():
    """Generate all visualizations from saved data and models."""
    print("=" * 80)
    print("SPAM CLASSIFIER - VISUALIZATION GENERATION")
    print("=" * 80)
    print()

    visualizer = SpamVisualizer()

    # Check if data exists
    if not config.CLEANED_DATA_FILE.exists():
        print("Error: Cleaned data not found!")
        print("Please run data_preprocessing.py first.")
        return

    # Load data
    print("Loading data...")
    df = pd.read_csv(config.CLEANED_DATA_FILE)

    # Clean data
    initial_count = len(df)
    df = df.dropna(subset=['normalized_text', 'label'])
    df['normalized_text'] = df['normalized_text'].fillna(' ')
    df['normalized_text'] = df['normalized_text'].replace('', ' ')
    if len(df) < initial_count:
        print(f"Removed {initial_count - len(df)} rows with missing data")
    print(f"Using {len(df)} samples for visualization")

    # Data exploration visualizations
    print("\n" + "=" * 80)
    print("GENERATING DATA EXPLORATION VISUALIZATIONS")
    print("=" * 80)

    visualizer.plot_class_distribution(df['label'])
    visualizer.plot_text_length_distribution(df)

    # Word clouds
    spam_texts = df[df['label'] == 'spam']['normalized_text'].tolist()
    ham_texts = df[df['label'] == 'ham']['normalized_text'].tolist()

    visualizer.generate_wordcloud(spam_texts, 'Spam Messages Word Cloud',
                                 color_scheme='Reds', filename='wordcloud_spam.png')
    visualizer.generate_wordcloud(ham_texts, 'Ham Messages Word Cloud',
                                 color_scheme='Greens', filename='wordcloud_ham.png')

    # Top words
    visualizer.plot_top_words(spam_texts, 'Top Words in Spam Messages',
                             filename='top_words_spam.png')
    visualizer.plot_top_words(ham_texts, 'Top Words in Ham Messages',
                             filename='top_words_ham.png')

    # Model performance visualizations (if model exists)
    if config.MODEL_FILE.exists():
        print("\n" + "=" * 80)
        print("GENERATING MODEL PERFORMANCE VISUALIZATIONS")
        print("=" * 80)

        # Load model and make predictions
        from src.data_preprocessing import DataPreprocessor
        preprocessor = DataPreprocessor()
        preprocessor.load_artifacts()

        model = joblib.load(config.MODEL_FILE)

        # Create features
        tfidf_matrix, _ = preprocessor.create_tfidf_features(
            df['normalized_text'], fit=False
        )
        y = preprocessor.encode_labels(df['label'], fit=False)

        # Split (using same random state for consistency)
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            tfidf_matrix.toarray(), y,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y
        )

        # Predictions
        y_pred = model.predict(X_test)

        # Get probability scores
        if hasattr(model, 'predict_proba'):
            y_scores = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_scores = model.decision_function(X_test)
        else:
            y_scores = y_pred

        # Generate plots
        visualizer.plot_confusion_matrix(y_test, y_pred)
        visualizer.plot_roc_curve(y_test, y_scores)
        visualizer.plot_precision_recall_curve(y_test, y_scores)
        visualizer.plot_threshold_analysis(y_test, y_scores)

        # Feature importance (if available)
        if hasattr(model, 'coef_'):
            feature_names = preprocessor.vectorizer.get_feature_names_out()
            importances = model.coef_[0]
            visualizer.plot_feature_importance(feature_names, importances)

    print("\n" + "=" * 80)
    print("VISUALIZATION COMPLETE!")
    print("=" * 80)
    print(f"All plots saved to: {visualizer.save_dir}")


if __name__ == "__main__":
    main()
