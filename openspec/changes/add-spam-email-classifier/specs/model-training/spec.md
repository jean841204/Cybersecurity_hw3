# Model Training Specification

## ADDED Requirements

### Requirement: Multi-Algorithm Support
The system SHALL support training multiple classification algorithms for performance comparison.

#### Scenario: Train Naive Bayes classifier
- **WHEN** user selects Naive Bayes algorithm
- **THEN** the system SHALL train MultinomialNB model
- **AND** SHALL use default alpha=1.0 or user-specified value

#### Scenario: Train SVM classifier
- **WHEN** user selects SVM algorithm
- **THEN** the system SHALL train LinearSVC model
- **AND** SHALL use C=1.0 and class_weight='balanced'

#### Scenario: Train Random Forest classifier
- **WHEN** user selects Random Forest algorithm
- **THEN** the system SHALL train RandomForestClassifier
- **AND** SHALL use n_estimators=100 and max_depth configurable

#### Scenario: Train Logistic Regression classifier
- **WHEN** user selects Logistic Regression algorithm
- **THEN** the system SHALL train LogisticRegression model
- **AND** SHALL use regularization C=1.0 and class_weight='balanced'

### Requirement: Hyperparameter Optimization
The system SHALL optimize model hyperparameters using grid search or random search.

#### Scenario: Grid search for best parameters
- **WHEN** hyperparameter tuning is enabled
- **THEN** the system SHALL perform GridSearchCV with 5-fold cross-validation
- **AND** SHALL search over predefined parameter grid for selected algorithm
- **AND** SHALL select parameters maximizing F1 score

#### Scenario: Report best parameters
- **WHEN** grid search completes
- **THEN** the system SHALL log best hyperparameters found
- **AND** SHALL report cross-validation score for best model

### Requirement: Cross-Validation
The system SHALL use k-fold cross-validation to assess model generalization.

#### Scenario: 5-fold cross-validation
- **WHEN** training any model
- **THEN** the system SHALL perform 5-fold stratified cross-validation
- **AND** SHALL report mean and standard deviation of CV scores
- **AND** SHALL use same random_state for reproducibility

### Requirement: Class Imbalance Handling
The system SHALL handle imbalanced class distribution between spam and ham messages.

#### Scenario: Apply class weighting
- **WHEN** training models that support class_weight parameter
- **THEN** the system SHALL set class_weight='balanced'
- **AND** SHALL automatically adjust weights inversely proportional to class frequencies

#### Scenario: Optional SMOTE oversampling
- **WHEN** user enables SMOTE
- **THEN** the system SHALL oversample minority class (spam) to balance with majority class
- **AND** SHALL apply SMOTE only to training set, not test set

### Requirement: Model Evaluation Metrics
The system SHALL compute comprehensive evaluation metrics for trained models.

#### Scenario: Calculate classification metrics
- **WHEN** evaluating model on test set
- **THEN** the system SHALL compute accuracy score
- **AND** SHALL compute precision, recall, and F1-score for each class
- **AND** SHALL compute macro and weighted averages

#### Scenario: Calculate AUC-ROC score
- **WHEN** model supports probability predictions
- **THEN** the system SHALL compute ROC curve
- **AND** SHALL calculate area under ROC curve (AUC)

#### Scenario: Generate confusion matrix
- **WHEN** evaluating model predictions
- **THEN** the system SHALL compute confusion matrix
- **AND** SHALL report true positives, false positives, true negatives, false negatives

### Requirement: Model Persistence
The system SHALL save trained models and associated artifacts for later use.

#### Scenario: Save best model
- **WHEN** training completes successfully
- **THEN** the system SHALL save best model to models/spam_classifier.pkl
- **AND** SHALL use joblib for serialization
- **AND** SHALL include model metadata (algorithm name, training date, metrics)

#### Scenario: Save vectorizer and encoder
- **WHEN** saving model
- **THEN** the system SHALL save TF-IDF vectorizer to models/vectorizer.pkl
- **AND** SHALL save label encoder to models/label_encoder.pkl
- **AND** SHALL ensure vectorizer is fitted on training data only

### Requirement: Training Progress Reporting
The system SHALL provide feedback during training process.

#### Scenario: Display training progress
- **WHEN** training long-running models
- **THEN** the system SHALL display progress bar using tqdm
- **AND** SHALL report current fold during cross-validation
- **AND** SHALL estimate remaining time

#### Scenario: Log training summary
- **WHEN** training completes
- **THEN** the system SHALL log summary including:
  - Algorithm name
  - Training time
  - Best hyperparameters
  - Cross-validation scores
  - Test set metrics (accuracy, precision, recall, F1, AUC)
