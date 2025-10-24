# Data Preprocessing Specification

## ADDED Requirements

### Requirement: CSV Data Loading
The system SHALL load SMS/Email datasets from CSV files with support for headerless format and automatic encoding detection.

#### Scenario: Load headerless CSV successfully
- **WHEN** loading sms_spam_no_header.csv
- **THEN** the system SHALL parse it as two columns (label, message)
- **AND** SHALL handle UTF-8 and Latin-1 encodings automatically
- **AND** SHALL detect and report any missing values

#### Scenario: Handle missing values
- **WHEN** CSV contains rows with missing text or labels
- **THEN** the system SHALL remove rows with missing required fields
- **AND** SHALL log the number of removed rows

### Requirement: Text Cleaning
The system SHALL clean message text by removing noise and normalizing format.

#### Scenario: Remove HTML and special characters
- **WHEN** message contains HTML tags like `<a href="spam.com">Click</a>`
- **THEN** the system SHALL extract only "Click" as plain text
- **AND** SHALL remove special characters except basic punctuation

#### Scenario: Normalize whitespace and case
- **WHEN** message contains "  MULTIPLE   SPACES  "
- **THEN** the system SHALL convert to "multiple spaces" (lowercase, single spaces)

#### Scenario: Remove numbers optionally
- **WHEN** configured to remove numbers
- **THEN** the system SHALL strip all digits from text
- **AND** WHEN configured to keep numbers
- **THEN** the system SHALL preserve them

### Requirement: Text Normalization
The system SHALL normalize text using stemming, lemmatization, and stopword removal.

#### Scenario: Apply stemming
- **WHEN** processing words like "running", "runs", "ran"
- **THEN** the system SHALL reduce them to root form "run"

#### Scenario: Remove stopwords
- **WHEN** message contains common words like "the", "is", "a"
- **THEN** the system SHALL remove them from the processed text
- **AND** SHALL use NLTK English stopwords list

#### Scenario: Handle contractions
- **WHEN** message contains "don't", "won't", "it's"
- **THEN** the system SHALL expand to "do not", "will not", "it is"

### Requirement: Feature Engineering
The system SHALL extract numerical features from text for machine learning models.

#### Scenario: Generate TF-IDF features
- **WHEN** vectorizing text corpus
- **THEN** the system SHALL use TF-IDF with 1-gram and 2-gram features
- **AND** SHALL limit to top 5000 features by default
- **AND** SHALL ignore terms appearing in >70% of documents

#### Scenario: Calculate text statistics
- **WHEN** processing each message
- **THEN** the system SHALL compute text length (character count)
- **AND** SHALL compute digit ratio (digits / total characters)
- **AND** SHALL compute uppercase ratio (uppercase / total letters)

### Requirement: Data Splitting
The system SHALL split data into training and testing sets with reproducibility and class balance.

#### Scenario: Create 80/20 train-test split
- **WHEN** splitting dataset
- **THEN** the system SHALL allocate 80% to training set
- **AND** SHALL allocate 20% to testing set
- **AND** SHALL use stratified split to preserve class distribution

#### Scenario: Ensure reproducibility
- **WHEN** splitting with random_state=42
- **THEN** the system SHALL produce identical splits across multiple runs

### Requirement: Processed Data Persistence
The system SHALL save cleaned and processed data for reuse.

#### Scenario: Save cleaned data
- **WHEN** preprocessing completes successfully
- **THEN** the system SHALL save cleaned data to data/processed/cleaned_data.csv
- **AND** SHALL include columns: original_text, cleaned_text, label
- **AND** SHALL save vectorizer to models/vectorizer.pkl

#### Scenario: Save label encoding
- **WHEN** encoding text labels to numeric
- **THEN** the system SHALL save label encoder to models/label_encoder.pkl
- **AND** SHALL map "spam" to 1 and "ham" to 0
