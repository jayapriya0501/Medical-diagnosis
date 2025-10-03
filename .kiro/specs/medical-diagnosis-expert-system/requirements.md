# Requirements Document

## Introduction

This document outlines the requirements for a Medical Diagnosis Expert System that leverages AI reasoning techniques to analyze patient symptoms and suggest possible diseases with confidence scores. The system combines rule-based reasoning (forward and backward chaining), probabilistic inference (Bayesian networks), and machine learning (neural networks) to provide accurate diagnostic suggestions. The system uses two CSV datasets containing disease-symptom mappings and disease precautions to build a comprehensive knowledge base.

## Requirements

### Requirement 1: Knowledge Base Management

**User Story:** As a system administrator, I want to load and structure medical knowledge from CSV datasets, so that the system has a comprehensive disease-symptom mapping for diagnosis.

#### Acceptance Criteria

1. WHEN the system initializes THEN it SHALL load data from "DiseaseAndSymptoms.csv" and "Disease precaution.csv" files
2. WHEN loading the datasets THEN the system SHALL parse and normalize symptom names (handle spaces, underscores, and case variations)
3. WHEN processing the disease-symptom data THEN the system SHALL create a structured mapping where each disease is associated with its possible symptom combinations
4. WHEN processing the precaution data THEN the system SHALL store precautions for each disease for later retrieval
5. IF a CSV file is missing or corrupted THEN the system SHALL display an error message and prevent further operations
6. WHEN the knowledge base is loaded THEN the system SHALL extract a unique list of all symptoms across all diseases
7. WHEN the knowledge base is loaded THEN the system SHALL extract a unique list of all diseases

### Requirement 2: First-Order Logic Rule Representation

**User Story:** As a knowledge engineer, I want to represent medical knowledge as IF-THEN rules in first-order logic, so that the system can perform logical inference on patient symptoms.

#### Acceptance Criteria

1. WHEN creating rules from the dataset THEN the system SHALL represent each disease-symptom combination as an IF-THEN rule
2. WHEN storing rules THEN each rule SHALL contain the disease name, a list of required symptoms, and a base probability score
3. WHEN multiple symptom combinations exist for the same disease THEN the system SHALL create separate rules for each combination
4. WHEN storing rules THEN the system SHALL use a structured format (Python dictionary or JSON) with keys: "disease", "symptoms", "probability"
5. WHEN calculating base probability THEN the system SHALL derive it from the frequency of symptom combinations in the dataset
6. WHEN rules are created THEN the system SHALL support logical operators (AND) for symptom combinations

### Requirement 3: Forward Chaining Inference Engine

**User Story:** As a medical professional, I want to input patient symptoms and receive a list of possible diseases, so that I can narrow down diagnostic possibilities.

#### Acceptance Criteria

1. WHEN a user enters a list of symptoms THEN the system SHALL accept symptoms as comma-separated text input
2. WHEN symptoms are entered THEN the system SHALL normalize the input (lowercase, trim spaces, handle underscores)
3. WHEN processing symptoms THEN the system SHALL iterate through all rules in the knowledge base
4. WHEN evaluating a rule THEN the system SHALL check if all required symptoms in the rule are present in the user's input
5. IF all rule symptoms match the input symptoms THEN the system SHALL add the disease to the list of possible diagnoses
6. WHEN multiple rules match THEN the system SHALL aggregate results and avoid duplicate disease entries
7. WHEN forward chaining completes THEN the system SHALL return a list of possible diseases with initial confidence scores
8. IF no rules match the input symptoms THEN the system SHALL inform the user that no matching diseases were found

### Requirement 4: Backward Chaining Inference Engine

**User Story:** As a medical professional, I want to query whether a patient has a specific disease, so that I can confirm or rule out a diagnosis by checking required symptoms.

#### Acceptance Criteria

1. WHEN a user queries a specific disease THEN the system SHALL accept the disease name as input
2. WHEN processing the query THEN the system SHALL find all rules associated with the specified disease
3. WHEN rules are found THEN the system SHALL extract the required symptoms for that disease
4. WHEN checking symptoms THEN the system SHALL compare required symptoms against the patient's reported symptoms
5. IF all required symptoms are present THEN the system SHALL return "yes" with high confidence
6. IF some required symptoms are present THEN the system SHALL return "possible" with moderate confidence
7. IF few or no required symptoms are present THEN the system SHALL return "no" with low confidence
8. WHEN returning results THEN the system SHALL list which symptoms are present and which are missing

### Requirement 5: Bayesian Network for Probabilistic Reasoning

**User Story:** As a system designer, I want to implement a Bayesian network that models probabilistic relationships between symptoms and diseases, so that the system can handle uncertainty in medical diagnosis.

#### Acceptance Criteria

1. WHEN building the Bayesian network THEN the system SHALL create nodes for symptoms and diseases
2. WHEN defining relationships THEN the system SHALL create directed edges from symptoms to diseases
3. WHEN calculating probabilities THEN the system SHALL compute P(symptom | disease) from the training dataset
4. WHEN calculating probabilities THEN the system SHALL compute P(disease) as the base rate from the dataset
5. WHEN a user provides symptoms THEN the system SHALL apply Bayes' Theorem to calculate P(disease | symptoms)
6. WHEN applying Bayes' Theorem THEN the system SHALL use the formula: P(Disease | Symptoms) = P(Symptoms | Disease) × P(Disease) / P(Symptoms)
7. WHEN multiple symptoms are provided THEN the system SHALL handle conditional independence assumptions
8. WHEN calculations complete THEN the system SHALL return disease probabilities as confidence scores (0-100%)

### Requirement 6: Neural Network Predictor

**User Story:** As a system architect, I want to train a neural network on the symptom-disease dataset, so that the system can learn complex patterns and improve prediction accuracy.

#### Acceptance Criteria

1. WHEN preparing training data THEN the system SHALL encode symptoms as binary features (0 for absent, 1 for present)
2. WHEN preparing training data THEN the system SHALL encode diseases as output labels
3. WHEN building the neural network THEN the system SHALL create an input layer with neurons equal to the number of unique symptoms
4. WHEN building the neural network THEN the system SHALL include at least one hidden layer with appropriate activation functions
5. WHEN building the neural network THEN the system SHALL create an output layer with neurons equal to the number of unique diseases
6. WHEN training the model THEN the system SHALL split data into training and validation sets
7. WHEN training completes THEN the system SHALL save the trained model for inference
8. WHEN making predictions THEN the system SHALL convert user symptoms to the same binary encoding format
9. WHEN making predictions THEN the system SHALL return probability scores for each disease from the neural network

### Requirement 7: Hybrid Scoring System

**User Story:** As a user, I want the system to combine rule-based and neural network predictions, so that I receive more accurate and reliable diagnostic suggestions.

#### Acceptance Criteria

1. WHEN generating final predictions THEN the system SHALL obtain scores from both the rule-based system and the neural network
2. WHEN combining scores THEN the system SHALL apply a weighted formula: Final_Score = 0.6 × Rule_Score + 0.4 × ANN_Score
3. WHEN calculating rule scores THEN the system SHALL use Bayesian probability calculations
4. WHEN calculating ANN scores THEN the system SHALL use neural network output probabilities
5. WHEN scores are combined THEN the system SHALL normalize final scores to a 0-100% confidence range
6. WHEN presenting results THEN the system SHALL rank diseases by final confidence score in descending order
7. WHEN presenting results THEN the system SHALL display the top N diseases (configurable, default 5)

### Requirement 8: Command-Line User Interface

**User Story:** As a user, I want an interactive command-line interface with visual feedback, so that I can easily input symptoms and view diagnostic results.

#### Acceptance Criteria

1. WHEN the system starts THEN it SHALL display a welcome message and instructions
2. WHEN prompting for input THEN the system SHALL clearly indicate that symptoms should be comma-separated
3. WHEN processing input THEN the system SHALL display an animated "Analyzing..." indicator
4. WHEN results are ready THEN the system SHALL display diseases ranked by confidence score
5. WHEN displaying results THEN each disease SHALL show its name and confidence percentage
6. WHEN displaying results THEN the system SHALL provide an explanation of how the diagnosis was reached
7. WHEN displaying results THEN the system SHALL show which reasoning method(s) contributed to each diagnosis
8. WHEN displaying a disease THEN the system SHALL optionally show recommended precautions from the precaution dataset
9. WHEN the user completes a query THEN the system SHALL offer options to perform another diagnosis or exit
10. IF invalid input is provided THEN the system SHALL display helpful error messages and prompt again

### Requirement 9: Explanation and Transparency

**User Story:** As a medical professional, I want to understand how the system arrived at its diagnostic suggestions, so that I can trust and validate the results.

#### Acceptance Criteria

1. WHEN displaying results THEN the system SHALL show which rules were matched during forward chaining
2. WHEN displaying results THEN the system SHALL indicate the contribution of Bayesian inference to the confidence score
3. WHEN displaying results THEN the system SHALL indicate the contribution of the neural network to the confidence score
4. WHEN a disease is suggested THEN the system SHALL list which of the patient's symptoms matched the disease profile
5. WHEN using backward chaining THEN the system SHALL show which symptoms are present and which are missing for the queried disease
6. WHEN explaining confidence scores THEN the system SHALL break down the rule-based score and ANN score separately

### Requirement 10: Error Handling and Validation

**User Story:** As a user, I want the system to handle errors gracefully and validate my input, so that I have a smooth and reliable experience.

#### Acceptance Criteria

1. WHEN a user enters symptoms THEN the system SHALL validate that at least one symptom is provided
2. WHEN a user enters symptoms THEN the system SHALL check if the symptoms exist in the knowledge base
3. IF unknown symptoms are entered THEN the system SHALL warn the user and suggest similar known symptoms
4. WHEN loading datasets THEN the system SHALL validate file formats and data integrity
5. IF the neural network model fails to load THEN the system SHALL fall back to rule-based and Bayesian methods only
6. WHEN an error occurs THEN the system SHALL log the error details for debugging
7. WHEN an error occurs THEN the system SHALL display user-friendly error messages without technical jargon
8. WHEN the system encounters missing data THEN it SHALL handle it gracefully without crashing
