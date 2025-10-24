# Visualization Specification

## ADDED Requirements

### Requirement: Data Exploration Charts
The system SHALL generate visualizations for exploratory data analysis.

#### Scenario: Plot class distribution
- **WHEN** visualizing dataset
- **THEN** the system SHALL create bar chart showing count of spam vs ham messages
- **AND** SHALL display percentage labels on bars
- **AND** SHALL use distinct colors for each class

#### Scenario: Plot text length distribution
- **WHEN** analyzing message characteristics
- **THEN** the system SHALL create histogram of message lengths (character count)
- **AND** SHALL show separate distributions for spam and ham
- **AND** SHALL include mean and median lines

#### Scenario: Generate word clouds
- **WHEN** visualizing common terms
- **THEN** the system SHALL create word cloud for spam messages
- **AND** SHALL create separate word cloud for ham messages
- **AND** SHALL size words proportional to frequency
- **AND** SHALL use distinct color schemes for spam vs ham

#### Scenario: Plot top frequent words
- **WHEN** analyzing vocabulary
- **THEN** the system SHALL create bar chart of top 20 most common words
- **AND** SHALL show separate charts for spam and ham
- **AND** SHALL exclude stopwords from analysis

### Requirement: Model Performance Charts
The system SHALL visualize model evaluation metrics and performance.

#### Scenario: Display confusion matrix
- **WHEN** evaluating model predictions
- **THEN** the system SHALL create heatmap of confusion matrix
- **AND** SHALL annotate cells with count values
- **AND** SHALL use color gradient (light to dark) for value intensity
- **AND** SHALL label axes as "Predicted" and "Actual"

#### Scenario: Plot ROC curve
- **WHEN** model supports probability predictions
- **THEN** the system SHALL plot ROC curve
- **AND** SHALL calculate and display AUC score in legend
- **AND** SHALL include diagonal reference line (random classifier)
- **AND** SHALL label axes as "False Positive Rate" and "True Positive Rate"

#### Scenario: Plot Precision-Recall curve
- **WHEN** evaluating model performance
- **THEN** the system SHALL plot precision-recall curve
- **AND** SHALL calculate and display average precision score
- **AND** SHALL mark optimal threshold point on curve

#### Scenario: Visualize feature importance
- **WHEN** model supports feature importance (Random Forest, Logistic Regression)
- **THEN** the system SHALL plot top 20 most important features
- **AND** SHALL show feature names (words/n-grams) and importance scores
- **AND** SHALL sort from highest to lowest importance

### Requirement: Threshold Analysis
The system SHALL visualize impact of classification threshold on metrics.

#### Scenario: Plot metrics vs threshold
- **WHEN** analyzing classification thresholds from 0.0 to 1.0
- **THEN** the system SHALL plot precision, recall, and F1 curves
- **AND** SHALL mark current threshold with vertical line
- **AND** SHALL highlight optimal F1 threshold

### Requirement: Chart Formatting and Style
The system SHALL apply consistent formatting to all visualizations.

#### Scenario: Apply unified style
- **WHEN** generating any chart
- **THEN** the system SHALL use consistent color palette
- **AND** SHALL set figure size appropriate for display (typically 10x6 inches)
- **AND** SHALL include clear title, axis labels, and legend where applicable
- **AND** SHALL use readable font sizes (title: 14pt, labels: 12pt, ticks: 10pt)

#### Scenario: Support Chinese labels
- **WHEN** chart includes Chinese text
- **THEN** the system SHALL configure matplotlib to use Chinese-compatible font
- **AND** SHALL fall back to English labels if font unavailable

#### Scenario: Save high-resolution images
- **WHEN** saving chart to file
- **THEN** the system SHALL save as PNG with 300 DPI
- **AND** SHALL save to reports/visualizations/ directory
- **AND** SHALL use descriptive filename (e.g., "confusion_matrix_naive_bayes.png")

### Requirement: Interactive Visualizations
The system SHALL generate interactive charts for web application.

#### Scenario: Create Plotly interactive charts
- **WHEN** generating charts for Streamlit app
- **THEN** the system SHALL use Plotly for interactive features
- **AND** SHALL enable hover tooltips with detailed information
- **AND** SHALL allow zoom, pan, and selection interactions

#### Scenario: Update charts dynamically
- **WHEN** user changes parameters in web app
- **THEN** the system SHALL regenerate relevant charts
- **AND** SHALL update display without page reload
