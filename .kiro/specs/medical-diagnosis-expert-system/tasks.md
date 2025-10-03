# Implementation Plan

- [x] 1. Set up project structure and configuration

  - Create directory structure (data/, models/, main modules)
  - Create config.py with all configuration constants
  - Create utils.py with helper functions (normalize_text, validate_symptoms, find_similar_symptoms)
  - Create custom exception classes (DiagnosisError, DataLoadError, ModelError, ValidationError)
  - _Requirements: 10.4, 10.6_

- [x] 2. Implement Knowledge Base module

  - [x] 2.1 Create KnowledgeBase class with data loading functionality

    - Implement CSV parsing using pandas for both datasets
    - Implement symptom normalization (lowercase, strip, replace underscores)
    - Build disease_symptom_map and disease_precaution_map dictionaries
    - Extract unique symptoms and diseases sets
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.6, 1.7_

  - [x] 2.2 Implement rule generation from dataset

    - Generate IF-THEN rules from disease-symptom combinations
    - Calculate base probability for each rule based on frequency
    - Store rules in structured format with disease, symptoms, probability
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_

  - [x] 2.3 Add rule caching functionality

    - Implement save_rules() to export rules to JSON
    - Implement load_rules() to import cached rules
    - Add logic to use cached rules if available
    - _Requirements: 1.1_

  - [ ]\* 2.4 Write unit tests for Knowledge Base

    - Test CSV parsing with valid and malformed data
    - Test symptom normalization
    - Test rule generation and probability calculations
    - Test caching functionality

    - _Requirements: 1.5_

- [x] 3. Implement Inference Engine module

  - [x] 3.1 Create InferenceEngine class with forward chaining

    - Implement forward_chain() method to match symptoms against rules
    - Implement match_rule() helper to check if rule symptoms are subset of user symptoms
    - Calculate initial confidence scores based on match percentage
    - Aggregate results by disease and handle duplicates
    - Return sorted list of possible diseases
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8_

  - [x] 3.2 Implement backward chaining functionality

    - Implement backward_chain() method to verify specific disease
    - Find all rules for the queried disease
    - Compare required symptoms with user symptoms
    - Calculate confirmation confidence based on symptom presence
    - Return result with present and missing symptoms
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8_

  - [ ]\* 3.3 Write unit tests for Inference Engine
    - Test forward chaining with exact, partial, and no matches
    - Test backward chaining with confirmed and unconfirmed diseases
    - Test edge cases (empty symptoms, unknown diseases)
    - _Requirements: 3.8, 4.8_

- [x] 4. Implement Bayesian Network module

  - [x] 4.1 Create BayesianDiagnosticNetwork class

    - Implement calculate_prior_probabilities() to compute P(Disease)
    - Implement calculate_likelihood() to compute P(Symptom | Disease)
    - Build probability tables from dataset
    - Add Laplace smoothing for zero probabilities
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

  - [x] 4.2 Implement Bayes' Theorem application

    - Implement apply_bayes_theorem() method
    - Calculate P(Disease | Symptoms) using Bayes' formula
    - Handle multiple symptoms with conditional independence
    - Implement predict() method to return probabilities for all diseases
    - Convert probabilities to 0-100% confidence scores
    - _Requirements: 5.5, 5.6, 5.7, 5.8_

  - [ ]\* 4.3 Write unit tests for Bayesian Network
    - Test prior probability calculations
    - Test likelihood calculations
    - Test Bayes' theorem application
    - Test handling of zero probabilities with smoothing
    - _Requirements: 5.8_

- [x] 5. Implement Neural Network Predictor module

  - [x] 5.1 Create NeuralPredictor class with data preparation

    - Implement prepare_training_data() to encode symptoms as binary features
    - Create symptom vocabulary and disease vocabulary
    - Encode diseases as labels
    - Split data into training and validation sets (80/20)
    - _Requirements: 6.1, 6.2, 6.6_

  - [x] 5.2 Build and train neural network model

    - Implement build_model() using scikit-learn's MLPClassifier
    - Configure architecture: input layer (n_symptoms), hidden layers [128, 64], output layer (n_diseases)
    - Set activation functions, learning rate, and optimizer
    - Implement train() method with specified epochs and batch size
    - _Requirements: 6.3, 6.4, 6.5_

  - [x] 5.3 Implement model persistence and prediction

    - Implement save_model() to persist trained model
    - Implement load_model() to load saved model
    - Implement encode_symptoms() to convert user input to binary vector
    - Implement predict() to return disease probabilities
    - _Requirements: 6.7, 6.8, 6.9_

  - [ ]\* 5.4 Write unit tests for Neural Predictor
    - Test data encoding with various symptom combinations
    - Test model training with small dataset
    - Test model save/load functionality
    - Test prediction accuracy
    - _Requirements: 6.9_

- [x] 6. Implement Hybrid Scorer module

  - [x] 6.1 Create HybridScorer class

    - Implement normalize_scores() to scale scores to 0-1 range
    - Implement combine_scores() to merge rule-based, Bayesian, and NN scores
    - Apply weighted formula: Final_Score = 0.6 × Rule_Score + 0.4 × NN_Score

    - Handle cases where disease appears in only one method
    - _Requirements: 7.1, 7.2, 7.3, 7.4_

  - [x] 6.2 Implement ranking and result formatting

    - Implement rank_diseases() to sort by final confidence score
    - Convert scores to 0-100% confidence range
    - Return top N diseases with detailed breakdown
    - Include explanation of score components
    - _Requirements: 7.5, 7.6, 7.7_

  - [ ]\* 6.3 Write unit tests for Hybrid Scorer
    - Test score normalization
    - Test score combination with various inputs

    - Test ranking logic
    - Test edge cases (missing scores from one method)
    - _Requirements: 7.7_

- [x] 7. Implement Diagnosis Controller module





  - [x] 7.1 Create DiagnosisController class



    - Initialize all components (KnowledgeBase, InferenceEngine, BayesianNetwork, NeuralPredictor, HybridScorer)
    - Implement initialize() method to load data and models
    - Handle initialization errors gracefully
    - _Requirements: 10.4, 10.5_

  - [x] 7.2 Implement main diagnosis workflow



    - Implement diagnose() method to orchestrate all components
    - Validate and normalize input symptoms
    - Call forward chaining, Bayesian inference, and neural network prediction
    - Combine scores using hybrid scorer
    - Retrieve precautions for top diseases
    - Format and return comprehensive results
    - _Requirements: 3.1-3.8, 5.5-5.8, 6.8-6.9, 7.1-7.7_

  - [x] 7.3 Implement disease verification workflow



    - Implement verify_disease() method for backward chaining
    - Validate disease name against known diseases
    - Call backward chaining with user symptoms
    - Format and return verification results
    - _Requirements: 4.1-4.8_

  - [x] 7.4 Add error handling and fallback mechanisms


    - Wrap component calls in try-except blocks
    - Implement fallback to rule-based only if NN fails
    - Log errors for debugging
    - Return partial results when possible
    - _Requirements: 10.5, 10.6, 10.7, 10.8_
-

- [x] 8. Implement Command-Line Interface






  - [x] 8.1 Create main.py with CLI structure


    - Implement display_welcome() with banner and instructions
    - Implement get_user_symptoms() to prompt and parse input
    - Validate that at least one symptom is provided
    - Handle comma-separated input parsing
    - _Requirements: 8.1, 8.2, 10.1_

  - [x] 8.2 Add loading animation and result display


    - Implement display_loading_animation() with ASCII spinner or progress dots
    - Implement display_results() to format and show diagnosis results
    - Display rank, disease name, confidence percentage
    - Show matched symptoms for each disease
    - Display precautions for each disease
    - _Requirements: 8.3, 8.4, 8.5, 8.8_


  - [x] 8.3 Implement explanation and transparency features


    - Implement display_explanation() to show reasoning breakdown
    - Display which rules matched (forward chaining)
    - Show Bayesian probability contribution
    - Show neural network confidence contribution
    - Display matched vs. total symptoms
    - _Requirements: 8.6, 8.7, 9.1, 9.2, 9.3, 9.4, 9.6_

  - [x] 8.4 Add interactive menu and error handling

    - Implement main_loop() with options: new diagnosis, verify disease, exit
    - Handle invalid input with helpful error messages
    - Validate symptoms against knowledge base
    - Suggest similar symptoms for unknown inputs using fuzzy matching
    - Display disclaimer about educational use
    - _Requirements: 8.9, 10.2, 10.3, 10.7_
-

- [-] 9. Integration and end-to-end testing



  - [ ] 9.1 Create integration test suite



    - Test complete diagnosis flow with known symptom sets
    - Verify all components are called correctly
    - Test backward chaining integration
    - Test error handling across components
    - _Requirements: All requirements_

  - [ ] 9.2 Perform end-to-end validation
    - Test with real data from CSV files
    - Validate results against expected diagnoses
    - Test edge cases (no matches, multiple matches, partial matches)
    - Verify performance meets expectations (< 1 second per diagnosis)
    - _Requirements: All requirements_

- [x] 10. Documentation





  - [x] 10.1 Add code documentation



    - Add docstrings to all classes and methods
    - Add inline comments for complex logic
    - Document configuration options
    - _Requirements: All requirements_


  - [x] 10.2 Create user documentation


    - Write README.md with installation instructions
    - Start with Explanation of project goals and objectives and our novelty results in percentage
    - Document how to use the CLI
    - Provide example symptom inputs and expected outputs
    - Include disclaimer and limitations
    - _Requirements: 8.1, 8.2_


  - [x] 10.3 Add requirements.txt and setup instructions

    - List all Python dependencies (pandas, numpy, scikit-learn, etc.)
    - Document Python version requirements
    - Provide setup and installation steps
    - _Requirements: All requirements_
