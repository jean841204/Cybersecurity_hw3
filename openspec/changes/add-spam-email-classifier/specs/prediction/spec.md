# Prediction Specification

## ADDED Requirements

### Requirement: Model Loading
The system SHALL load trained models and associated artifacts for making predictions.

#### Scenario: Load model components successfully
- **WHEN** initializing prediction module
- **THEN** the system SHALL load spam_classifier.pkl from models/
- **AND** SHALL load vectorizer.pkl from models/
- **AND** SHALL load label_encoder.pkl from models/
- **AND** SHALL validate all files exist before proceeding

#### Scenario: Handle missing model files
- **WHEN** required model files are missing
- **THEN** the system SHALL raise informative error message
- **AND** SHALL specify which files are missing
- **AND** SHALL suggest running training first

### Requirement: Single Text Prediction
The system SHALL predict spam classification for individual messages.

#### Scenario: Predict spam message
- **WHEN** receiving text "Congratulations! You've won $1000. Click here now!"
- **THEN** the system SHALL preprocess text using same pipeline as training
- **AND** SHALL vectorize using loaded TF-IDF vectorizer
- **AND** SHALL predict label as "spam" (class 1)
- **AND** SHALL return prediction probability

#### Scenario: Predict ham message
- **WHEN** receiving text "Hey, are we still meeting for dinner tonight?"
- **THEN** the system SHALL predict label as "ham" (class 0)
- **AND** SHALL return confidence score

#### Scenario: Return prediction details
- **WHEN** making prediction
- **THEN** the system SHALL return dictionary containing:
  - predicted_label: "spam" or "ham"
  - predicted_class: 0 or 1
  - spam_probability: float between 0 and 1
  - confidence: absolute difference from 0.5 threshold

### Requirement: Text Preprocessing for Prediction
The system SHALL apply identical preprocessing to new text as used during training.

#### Scenario: Apply same text cleaning
- **WHEN** preprocessing new message for prediction
- **THEN** the system SHALL apply same cleaning steps:
  - HTML tag removal
  - Special character handling
  - Lowercase conversion
  - Whitespace normalization
  - Stemming/lemmatization
  - Stopword removal

#### Scenario: Handle edge cases
- **WHEN** receiving empty string
- **THEN** the system SHALL return default prediction (ham) with low confidence
- **WHEN** receiving very long text (>10000 characters)
- **THEN** the system SHALL truncate or warn user

### Requirement: Batch Prediction
The system SHALL predict classifications for multiple messages efficiently.

#### Scenario: Predict from CSV file
- **WHEN** receiving CSV file with message column
- **THEN** the system SHALL read all messages
- **AND** SHALL preprocess each message
- **AND** SHALL make predictions for all messages
- **AND** SHALL return DataFrame with original text and predictions

#### Scenario: Generate prediction report
- **WHEN** batch prediction completes
- **THEN** the system SHALL create output CSV with columns:
  - original_message
  - cleaned_message
  - predicted_label
  - spam_probability
  - confidence

#### Scenario: Report batch statistics
- **WHEN** batch prediction completes
- **THEN** the system SHALL report:
  - Total messages processed
  - Number classified as spam
  - Number classified as ham
  - Average confidence score

### Requirement: Prediction Performance
The system SHALL make predictions efficiently for real-time use cases.

#### Scenario: Fast single prediction
- **WHEN** predicting single message
- **THEN** the system SHALL complete in less than 100ms on typical hardware

#### Scenario: Efficient batch processing
- **WHEN** predicting 1000 messages
- **THEN** the system SHALL vectorize in single batch operation
- **AND** SHALL complete in less than 5 seconds on typical hardware
