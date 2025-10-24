# Web Application Specification

## ADDED Requirements

### Requirement: Application Layout
The system SHALL provide a Streamlit web interface with clear navigation.

#### Scenario: Display main layout
- **WHEN** user opens application
- **THEN** the system SHALL display title "Spam Email/SMS Classifier"
- **AND** SHALL show sidebar with navigation menu
- **AND** SHALL include project description in main area

#### Scenario: Navigate between pages
- **WHEN** user selects page from sidebar
- **THEN** the system SHALL display selected page content
- **AND** SHALL maintain navigation state
- **AND** SHALL support pages: Data Exploration, Model Training, Real-time Prediction, Batch Prediction

### Requirement: Data Exploration Page
The system SHALL provide interactive data exploration interface.

#### Scenario: Display dataset information
- **WHEN** user views Data Exploration page
- **THEN** the system SHALL show dataset statistics:
  - Total number of messages
  - Number of spam messages
  - Number of ham messages
  - Class distribution percentage

#### Scenario: Show interactive charts
- **WHEN** user selects chart type
- **THEN** the system SHALL display selected visualization
- **AND** SHALL support chart types:
  - Class distribution bar chart
  - Text length histogram
  - Word clouds (spam and ham)
  - Top words bar chart

#### Scenario: Preview data samples
- **WHEN** user requests data preview
- **THEN** the system SHALL display DataFrame with first 10 rows
- **AND** SHALL show columns: label, message, message_length
- **AND** SHALL allow filtering by spam/ham class

### Requirement: Model Training Page
The system SHALL provide interface for training and comparing models.

#### Scenario: Configure training parameters
- **WHEN** user accesses Model Training page
- **THEN** the system SHALL display parameter controls:
  - Algorithm selection (dropdown: Naive Bayes, SVM, Random Forest, Logistic Regression)
  - Test size slider (0.1 to 0.5, default 0.2)
  - Random seed input (default 42)
  - Enable hyperparameter tuning checkbox

#### Scenario: Train model with feedback
- **WHEN** user clicks "Train Model" button
- **THEN** the system SHALL display progress spinner
- **AND** SHALL show progress messages during training
- **AND** SHALL display completion message when done

#### Scenario: Display training results
- **WHEN** training completes
- **THEN** the system SHALL display metrics in organized layout:
  - Accuracy (with color: green if >90%, yellow if >80%, red otherwise)
  - Precision, Recall, F1-score for each class
  - AUC-ROC score
  - Training time
- **AND** SHALL show confusion matrix heatmap
- **AND** SHALL show ROC curve

#### Scenario: Compare multiple models
- **WHEN** user trains multiple algorithms
- **THEN** the system SHALL store results for comparison
- **AND** SHALL display comparison table with all metrics
- **AND** SHALL highlight best model for each metric

### Requirement: Real-time Prediction Page
The system SHALL provide interface for instant spam detection.

#### Scenario: Input message for prediction
- **WHEN** user accesses Real-time Prediction page
- **THEN** the system SHALL display text area for message input
- **AND** SHALL provide example buttons (spam example, ham example)
- **AND** SHALL show "Predict" button

#### Scenario: Display prediction result
- **WHEN** user submits message for prediction
- **THEN** the system SHALL show prediction result with:
  - Classification label (SPAM or HAM) in large, colored text (red for spam, green for ham)
  - Spam probability percentage
  - Confidence score
- **AND** SHALL display probability bar chart showing spam vs ham likelihood

#### Scenario: Provide example messages
- **WHEN** user clicks "Spam Example" button
- **THEN** the system SHALL populate text area with example spam message
- **WHEN** user clicks "Ham Example" button
- **THEN** the system SHALL populate text area with example ham message

#### Scenario: Handle empty input
- **WHEN** user submits empty message
- **THEN** the system SHALL display warning "Please enter a message to classify"
- **AND** SHALL not attempt prediction

### Requirement: Batch Prediction Page
The system SHALL support batch prediction from uploaded files.

#### Scenario: Upload CSV file
- **WHEN** user accesses Batch Prediction page
- **THEN** the system SHALL display file uploader for CSV
- **AND** SHALL specify accepted format: CSV with "message" column
- **AND** SHALL provide download link for example CSV template

#### Scenario: Process uploaded file
- **WHEN** user uploads valid CSV file
- **THEN** the system SHALL read messages from file
- **AND** SHALL display preview of first 5 messages
- **AND** SHALL show "Predict All" button

#### Scenario: Display batch results
- **WHEN** batch prediction completes
- **THEN** the system SHALL display results table with columns:
  - Original Message
  - Predicted Label
  - Spam Probability
  - Confidence
- **AND** SHALL show summary statistics:
  - Total messages processed
  - Number classified as spam
  - Number classified as ham
  - Average confidence

#### Scenario: Download results
- **WHEN** batch prediction completes
- **THEN** the system SHALL provide "Download Results" button
- **AND** SHALL generate CSV file with all predictions
- **AND** SHALL name file with timestamp (e.g., "predictions_2025-10-24_13-45.csv")

### Requirement: Advanced Features
The system SHALL provide advanced controls for fine-tuning.

#### Scenario: Adjust classification threshold
- **WHEN** user accesses threshold control (sidebar or settings)
- **THEN** the system SHALL display slider (0.0 to 1.0, default 0.5)
- **AND** SHALL update predictions in real-time when threshold changes
- **AND** SHALL show impact on precision/recall

#### Scenario: Display model information
- **WHEN** user views model info section
- **THEN** the system SHALL display:
  - Currently loaded model algorithm
  - Model training date
  - Model performance metrics
  - Feature count (TF-IDF vocabulary size)

### Requirement: Error Handling
The system SHALL handle errors gracefully with user-friendly messages.

#### Scenario: Handle missing model
- **WHEN** no trained model is available
- **THEN** the system SHALL display warning on prediction pages
- **AND** SHALL show message "No model found. Please train a model first."
- **AND** SHALL provide link to Model Training page

#### Scenario: Handle invalid file upload
- **WHEN** user uploads file without "message" column
- **THEN** the system SHALL display error message
- **AND** SHALL specify required column name
- **AND** SHALL not crash application

#### Scenario: Handle processing errors
- **WHEN** any processing error occurs
- **THEN** the system SHALL display error in red text
- **AND** SHALL log error details for debugging
- **AND** SHALL allow user to retry operation
