"""
Streamlit Web Application for Spam Email/SMS Classifier.

This application provides an interactive interface for:
- Data exploration and visualization
- Model training and evaluation
- Real-time spam prediction
- Batch prediction from file upload
"""

import sys
import os
from pathlib import Path
import time
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
import config
from src.data_preprocessing import DataPreprocessor
from src.model_training import SpamClassifierTrainer, train_all_models
from src.model_prediction import SpamPredictor
from src.visualization import SpamVisualizer

# Configure page
st.set_page_config(**config.PAGE_CONFIG)

# IMPORTANT: Training is DISABLED by default for cloud deployment safety
# Only enable training if explicitly running locally
# Set environment variable: export ENABLE_TRAINING=true (for local development only)
IS_CLOUD = os.environ.get('ENABLE_TRAINING') != 'true'

if IS_CLOUD:
    st.sidebar.warning("🌐 Cloud Mode - Training Disabled")
    st.sidebar.caption("For safety, training is disabled. Use pre-trained model.")


def load_data():
    """Load and cache dataset."""
    if not config.RAW_DATA_FILE.exists():
        st.error(f"Dataset not found: {config.RAW_DATA_FILE}")
        st.stop()

    preprocessor = DataPreprocessor()
    df = preprocessor.load_csv(config.RAW_DATA_FILE, has_header=False)
    return df


def check_model_exists():
    """Check if trained model exists."""
    return config.MODEL_FILE.exists()


# ============================================================================
# Main App
# ============================================================================

def main():
    st.title(f"{config.APP_ICON} {config.APP_TITLE}")
    st.markdown("---")

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", config.PAGES)

    # Sidebar info
    st.sidebar.markdown("---")
    st.sidebar.subheader("About")
    st.sidebar.info(
        "This application uses machine learning to classify SMS/Email messages as spam or ham (normal). "
        "It supports multiple algorithms and provides comprehensive analysis tools."
    )

    # Model status
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Status")
    if check_model_exists():
        st.sidebar.success("✓ Model trained and ready")
    else:
        st.sidebar.warning("⚠ No trained model found")
        st.sidebar.info("Please go to 'Model Training' page to train a model first.")

    # Route to selected page
    if page == "Data Exploration":
        page_data_exploration()
    elif page == "Model Training":
        page_model_training()
    elif page == "Real-time Prediction":
        page_realtime_prediction()
    elif page == "Batch Prediction":
        page_batch_prediction()


# ============================================================================
# Page: Data Exploration
# ============================================================================

def page_data_exploration():
    st.header("📊 Data Exploration")
    st.markdown("Explore and visualize the spam/ham dataset.")

    # Load data
    with st.spinner("Loading data..."):
        df = load_data()

    # Dataset statistics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Messages", len(df))

    with col2:
        spam_count = (df['label'] == 'spam').sum()
        st.metric("Spam Messages", spam_count)

    with col3:
        ham_count = (df['label'] == 'ham').sum()
        st.metric("Ham Messages", ham_count)

    st.markdown("---")

    # Class distribution
    st.subheader("Class Distribution")
    class_counts = df['label'].value_counts()
    fig = px.bar(
        x=class_counts.index,
        y=class_counts.values,
        labels={'x': 'Class', 'y': 'Count'},
        color=class_counts.index,
        color_discrete_map={'spam': config.COLOR_SPAM, 'ham': config.COLOR_HAM}
    )
    fig.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Text length analysis
    st.subheader("Text Length Analysis")
    df['text_length'] = df['message'].str.len()

    fig = go.Figure()
    for label, color in [('ham', config.COLOR_HAM), ('spam', config.COLOR_SPAM)]:
        data = df[df['label'] == label]['text_length']
        fig.add_trace(go.Histogram(
            x=data,
            name=label.capitalize(),
            marker_color=color,
            opacity=0.6,
            nbinsx=50
        ))

    fig.update_layout(
        barmode='overlay',
        xaxis_title='Text Length (characters)',
        yaxis_title='Frequency',
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

    # Statistics
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Ham Messages:**")
        st.write(df[df['label'] == 'ham']['text_length'].describe())
    with col2:
        st.write("**Spam Messages:**")
        st.write(df[df['label'] == 'spam']['text_length'].describe())

    # Sample messages
    st.markdown("---")
    st.subheader("Sample Messages")

    filter_class = st.selectbox("Filter by class:", ["All", "Spam", "Ham"])

    if filter_class == "Spam":
        sample_df = df[df['label'] == 'spam'].head(10)
    elif filter_class == "Ham":
        sample_df = df[df['label'] == 'ham'].head(10)
    else:
        sample_df = df.head(10)

    st.dataframe(sample_df[['label', 'message']], use_container_width=True)


# ============================================================================
# Page: Model Training
# ============================================================================

def page_model_training():
    st.header("🤖 Model Training")
    st.markdown("Train and evaluate spam classification models.")

    # Check if running on cloud
    if IS_CLOUD:
        st.warning("⚠️ Model training is disabled on Streamlit Cloud due to resource limitations.")
        st.info("💡 **To use this app on Streamlit Cloud:**\n"
                "1. Train the model locally: `python src/model_training.py`\n"
                "2. Commit the model files (`models/*.pkl`) to your GitHub repository\n"
                "3. The app will automatically load the pre-trained model")

        # Show existing model info if available
        if check_model_exists():
            st.success("✅ Pre-trained model detected and ready to use!")
        else:
            st.error("❌ No pre-trained model found. Please train locally and upload model files.")
        return

    # Training configuration
    st.subheader("Training Configuration")

    col1, col2 = st.columns(2)

    with col1:
        algorithm = st.selectbox(
            "Select Algorithm:",
            options=list(config.MODEL_CONFIGS.keys()),
            format_func=lambda x: config.MODEL_CONFIGS[x]['name']
        )

    with col2:
        use_grid_search = st.checkbox("Use Hyperparameter Tuning", value=True)

    test_size = st.slider("Test Set Size", 0.1, 0.5, config.TEST_SIZE, 0.05)

    # Train button
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training model... This may take a few minutes."):
            train_model_workflow(algorithm, use_grid_search, test_size)

    st.markdown("---")

    # Model comparison
    st.subheader("Compare All Models")

    if st.button("📊 Train and Compare All Models"):
        with st.spinner("Training all models... This will take several minutes."):
            compare_all_models(test_size)

    # Display existing results if available
    comparison_file = config.REPORTS_DIR / 'model_comparison.csv'
    if comparison_file.exists():
        st.markdown("---")
        st.subheader("Previous Comparison Results")
        comparison_df = pd.read_csv(comparison_file)
        st.dataframe(comparison_df, use_container_width=True)

        # Visualize comparison
        fig = px.bar(
            comparison_df,
            x='Model',
            y=['Accuracy', 'Precision', 'Recall', 'F1 Score'],
            barmode='group',
            title='Model Performance Comparison'
        )
        st.plotly_chart(fig, use_container_width=True)


def train_model_workflow(algorithm, use_grid_search, test_size):
    """Execute model training workflow."""
    # Load and preprocess data
    st.info("Step 1/4: Loading and preprocessing data...")
    preprocessor = DataPreprocessor()
    df = load_data()
    df = preprocessor.preprocess_dataframe(df, show_progress=False)

    # Create features
    st.info("Step 2/4: Creating TF-IDF features...")
    tfidf_matrix, _ = preprocessor.create_tfidf_features(df['normalized_text'])
    y = preprocessor.encode_labels(df['label'])

    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        tfidf_matrix.toarray(), y, test_size=test_size
    )

    # Save artifacts
    preprocessor.save_processed_data(df)
    preprocessor.save_artifacts()

    # Train model
    st.info("Step 3/4: Training model...")
    trainer = SpamClassifierTrainer()
    trainer.train(X_train, y_train, algorithm, use_grid_search)

    # Evaluate
    st.info("Step 4/4: Evaluating model...")
    metrics = trainer.evaluate(X_test, y_test)

    # Save model
    trainer.save_model()

    # Display results
    st.success("✓ Training completed!")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    col2.metric("Precision", f"{metrics['precision']:.2%}")
    col3.metric("Recall", f"{metrics['recall']:.2%}")
    col4.metric("F1 Score", f"{metrics['f1_score']:.2%}")

    # Confusion matrix
    st.subheader("Confusion Matrix")
    cm = metrics['confusion_matrix']
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=['Ham', 'Spam'],
        y=['Ham', 'Spam'],
        text_auto=True,
        color_continuous_scale='Blues'
    )
    st.plotly_chart(fig, use_container_width=True)


def compare_all_models(test_size):
    """Train and compare all models."""
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    df = load_data()
    df = preprocessor.preprocess_dataframe(df, show_progress=False)

    tfidf_matrix, _ = preprocessor.create_tfidf_features(df['normalized_text'])
    y = preprocessor.encode_labels(df['label'])

    X_train, X_test, y_train, y_test = preprocessor.split_data(
        tfidf_matrix.toarray(), y, test_size=test_size
    )

    preprocessor.save_processed_data(df)
    preprocessor.save_artifacts()

    # Train all models
    comparison_df = train_all_models(X_train, y_train, X_test, y_test)

    # Save results
    comparison_path = config.REPORTS_DIR / 'model_comparison.csv'
    comparison_df.to_csv(comparison_path, index=False)

    st.success("✓ All models trained and compared!")
    st.dataframe(comparison_df, use_container_width=True)


# ============================================================================
# Page: Real-time Prediction
# ============================================================================

def page_realtime_prediction():
    st.header("🔮 Real-time Prediction")
    st.markdown("Enter a message to classify it as spam or ham.")

    if not check_model_exists():
        st.error("⚠ No trained model found. Please train a model first.")
        return

    # Load predictor
    predictor = SpamPredictor()

    # Example buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Load Spam Example"):
            st.session_state['input_text'] = config.EXAMPLE_SPAM
    with col2:
        if st.button("Load Ham Example"):
            st.session_state['input_text'] = config.EXAMPLE_HAM

    # Text input
    text_input = st.text_area(
        "Enter message:",
        value=st.session_state.get('input_text', ''),
        height=150,
        key='message_input'
    )

    # Threshold adjustment
    threshold = st.slider(
        "Classification Threshold:",
        0.0, 1.0, config.PREDICTION_THRESHOLD, 0.05,
        help="Adjust the threshold for spam classification. Higher = more strict."
    )

    # Predict button
    if st.button("🎯 Predict", type="primary"):
        if not text_input.strip():
            st.warning("Please enter a message to classify.")
        else:
            with st.spinner("Analyzing message..."):
                result = predictor.predict_single(text_input, threshold)

            # Display result
            st.markdown("---")

            # Main prediction
            if result['predicted_label'] == 'spam':
                st.error(f"### 🚨 SPAM (Confidence: {result['confidence']:.1%})")
            else:
                st.success(f"### ✅ HAM (Confidence: {result['confidence']:.1%})")

            # Probability bar
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Spam Probability", f"{result['spam_probability']:.1%}")
            with col2:
                st.metric("Ham Probability", f"{result['ham_probability']:.1%}")

            # Probability chart
            fig = go.Figure(data=[
                go.Bar(
                    x=['Ham', 'Spam'],
                    y=[result['ham_probability'], result['spam_probability']],
                    marker_color=[config.COLOR_HAM, config.COLOR_SPAM]
                )
            ])
            fig.update_layout(
                yaxis_title='Probability',
                showlegend=False,
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# Page: Batch Prediction
# ============================================================================

def page_batch_prediction():
    st.header("📁 Batch Prediction")
    st.markdown("Upload a CSV file to classify multiple messages at once.")

    if not check_model_exists():
        st.error("⚠ No trained model found. Please train a model first.")
        return

    # File upload
    uploaded_file = st.file_uploader(
        "Upload CSV file with messages:",
        type=['csv'],
        help="CSV file should have a 'message' column"
    )

    if uploaded_file is not None:
        # Read CSV
        df = pd.read_csv(uploaded_file)

        st.write(f"**File loaded:** {uploaded_file.name}")
        st.write(f"**Total rows:** {len(df)}")
        st.write(f"**Columns:** {', '.join(df.columns)}")

        # Select message column
        message_column = st.selectbox(
            "Select message column:",
            options=df.columns,
            index=0 if 'message' not in df.columns else list(df.columns).index('message')
        )

        # Threshold
        threshold = st.slider(
            "Classification Threshold:",
            0.0, 1.0, config.PREDICTION_THRESHOLD, 0.05
        )

        # Preview
        st.subheader("Preview")
        st.dataframe(df.head(config.BATCH_PREVIEW_ROWS), use_container_width=True)

        # Predict button
        if st.button("🚀 Predict All", type="primary"):
            with st.spinner(f"Classifying {len(df)} messages..."):
                predictor = SpamPredictor()
                messages = df[message_column].tolist()
                predictions_df = predictor.predict_batch(messages, threshold)

            # Combine results
            results_df = pd.concat([df, predictions_df[[
                'predicted_label', 'spam_probability', 'confidence'
            ]]], axis=1)

            # Statistics
            st.markdown("---")
            st.subheader("Prediction Summary")

            col1, col2, col3 = st.columns(3)
            spam_count = (results_df['predicted_class'] == 1).sum()
            ham_count = (results_df['predicted_class'] == 0).sum()
            avg_conf = results_df['confidence'].mean()

            col1.metric("Spam", f"{spam_count} ({spam_count/len(results_df)*100:.1f}%)")
            col2.metric("Ham", f"{ham_count} ({ham_count/len(results_df)*100:.1f}%)")
            col3.metric("Avg Confidence", f"{avg_conf:.1%}")

            # Results table
            st.subheader("Results")
            st.dataframe(results_df, use_container_width=True)

            # Download button
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv = results_df.to_csv(index=False).encode('utf-8')

            st.download_button(
                label="📥 Download Results",
                data=csv,
                file_name=f"{config.BATCH_RESULTS_FILENAME_PREFIX}_{timestamp}.csv",
                mime="text/csv",
                type="primary"
            )

    else:
        # Show template
        st.info("💡 Upload a CSV file to get started.")
        st.markdown("**Example CSV format:**")
        example_df = pd.DataFrame({
            'message': [
                "Congratulations! You've won $1000!",
                "Hey, are we still meeting tonight?",
                "URGENT: Click here to verify your account"
            ]
        })
        st.dataframe(example_df, use_container_width=True)


# ============================================================================
# Run App
# ============================================================================

if __name__ == "__main__":
    main()
