# Design Document

## Overview

The Medical Diagnosis Expert System is a hybrid AI system that combines symbolic reasoning (rule-based inference) with probabilistic reasoning (Bayesian networks) and machine learning (neural networks) to diagnose diseases based on patient symptoms. The system architecture follows a modular design with clear separation of concerns, allowing each reasoning component to operate independently while contributing to a unified diagnostic output.

The system processes two CSV datasets to build a comprehensive knowledge base, implements forward and backward chaining for logical inference, uses Bayesian networks for probabilistic reasoning, and employs a neural network for pattern recognition. A hybrid scoring mechanism combines outputs from all three approaches to provide robust diagnostic suggestions with confidence scores.

## Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     User Interface (CLI)                     │
│                  (main.py - Entry Point)                     │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                   Diagnosis Controller                       │
│              (Orchestrates all components)                   │
└─────┬──────────────┬──────────────┬────────────────┬────────┘
      │              │              │                │
      ▼              ▼              ▼                ▼
┌──────────┐  ┌──────────┐  ┌──────────────┐  ┌──────────┐
│Knowledge │  │Inference │  │  Bayesian    │  │ Neural   │
│   Base   │  │  Engine  │  │   Network    │  │ Network  │
│          │  │          │  │              │  │Predictor │
│(KB Mgmt) │  │(Forward/ │  │(Probabilistic│  │          │
│          │  │Backward) │  │  Reasoning)  │  │ (ML)     │
└──────────┘  └──────────┘  └──────────────┘  └──────────┘
      │              │              │                │
      └──────────────┴──────────────┴────────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Hybrid Scorer   │
                    │ (Score Fusion)  │
                    └─────────────────┘
```

### Module Structure

```
medical_diagnosis_system/
├── main.py                      # CLI entry point and user interaction
├── diagnosis_controller.py      # Orchestrates all components
├── knowledge_base.py            # Data loading and KB management
├── inference_engine.py          # Forward/backward chaining logic
├── bayesian_network.py          # Probabilistic reasoning
├── neural_predictor.py          # Neural network training and prediction
├── hybrid_scorer.py             # Score combination logic
├── utils.py                     # Helper functions (normalization, validation)
├── config.py                    # Configuration constants
├── data/
│   ├── DiseaseAndSymptoms.csv   # Input dataset
│   ├── Disease precaution.csv   # Input dataset
│   └── medical_rules.json       # Generated rules (cached)
└── models/
    └── nn_model.pkl             # Trained neural network model
```

## Components and Interfaces

### 1. Knowledge Base Module (`knowledge_base.py`)

**Responsibility:** Load, parse, and structure medical knowledge from CSV datasets.

**Key Classes:**

```python
class KnowledgeBase:
    def __init__(self, symptoms_file: str, precautions_file: str)
    def load_data(self) -> None
    def get_all_symptoms(self) -> List[str]
    def get_all_diseases(self) -> List[str]
    def get_disease_symptoms(self, disease: str) -> List[List[str]]
    def get_disease_precautions(self, disease: str) -> List[str]
    def get_rules(self) -> List[Dict]
    def normalize_symptom(self, symptom: str) -> str
```

**Data Structures:**

- `disease_symptom_map`: Dict[str, List[List[str]]] - Maps disease to multiple symptom combinations
- `disease_precaution_map`: Dict[str, List[str]] - Maps disease to precautions
- `all_symptoms`: Set[str] - Unique set of all symptoms
- `all_diseases`: Set[str] - Unique set of all diseases
- `rules`: List[Dict] - IF-THEN rules with structure: `{"disease": str, "symptoms": List[str], "probability": float}`

**Key Operations:**

1. Parse CSV files using pandas
2. Normalize symptom names (lowercase, strip spaces, replace underscores with spaces)
3. Build disease-symptom mappings from DiseaseAndSymptoms.csv
4. Build disease-precaution mappings from Disease precaution.csv
5. Generate IF-THEN rules with base probabilities calculated from symptom combination frequency
6. Cache rules to JSON for faster subsequent loads

### 2. Inference Engine Module (`inference_engine.py`)

**Responsibility:** Implement forward and backward chaining algorithms for logical inference.

**Key Classes:**

```python
class InferenceEngine:
    def __init__(self, knowledge_base: KnowledgeBase)
    def forward_chain(self, symptoms: List[str]) -> List[Dict]
    def backward_chain(self, disease: str, symptoms: List[str]) -> Dict
    def match_rule(self, rule: Dict, symptoms: List[str]) -> bool
```

**Forward Chaining Algorithm:**

```
Input: user_symptoms (List[str])
Output: List[Dict] with {"disease": str, "matched_symptoms": List[str], "confidence": float}

1. Initialize empty results list
2. Normalize all user symptoms
3. For each rule in knowledge_base.rules:
   a. Check if all rule symptoms are subset of user symptoms
   b. If match:
      - Calculate match percentage = len(rule.symptoms) / len(user_symptoms)
      - Add disease to results with matched symptoms and initial confidence
4. Aggregate results by disease (handle multiple matching rules)
5. Return sorted results by confidence
```

**Backward Chaining Algorithm:**

```
Input: disease (str), user_symptoms (List[str])
Output: Dict with {"disease": str, "confirmed": bool, "confidence": float, 
                    "present_symptoms": List[str], "missing_symptoms": List[str]}

1. Get all rules for the specified disease
2. For each rule:
   a. Check which required symptoms are present in user_symptoms
   b. Check which required symptoms are missing
3. Calculate confirmation confidence:
   - If all symptoms present: confidence = 0.9-1.0
   - If most symptoms present: confidence = 0.6-0.89
   - If few symptoms present: confidence = 0.0-0.59
4. Return confirmation result with symptom breakdown
```

### 3. Bayesian Network Module (`bayesian_network.py`)

**Responsibility:** Implement probabilistic reasoning using Bayesian inference.

**Key Classes:**

```python
class BayesianDiagnosticNetwork:
    def __init__(self, knowledge_base: KnowledgeBase)
    def build_network(self) -> None
    def calculate_prior_probabilities(self) -> Dict[str, float]
    def calculate_likelihood(self, disease: str, symptom: str) -> float
    def predict(self, symptoms: List[str]) -> Dict[str, float]
    def apply_bayes_theorem(self, disease: str, symptoms: List[str]) -> float
```

**Probability Calculations:**

1. **Prior Probability P(Disease):**
   - Count occurrences of each disease in the dataset
   - P(Disease) = count(disease) / total_records

2. **Likelihood P(Symptoms | Disease):**
   - For each disease, count how often each symptom appears
   - P(Symptom | Disease) = count(symptom in disease records) / count(disease)
   - For multiple symptoms: P(S1, S2, ..., Sn | Disease) = ∏ P(Si | Disease)

3. **Evidence P(Symptoms):**
   - P(Symptoms) = Σ P(Symptoms | Disease_i) × P(Disease_i) for all diseases

4. **Posterior Probability P(Disease | Symptoms):**
   - Apply Bayes' Theorem: P(Disease | Symptoms) = P(Symptoms | Disease) × P(Disease) / P(Symptoms)

**Implementation Approach:**

- Use manual calculation (no external Bayesian library required for MVP)
- Store probability tables as dictionaries for efficient lookup
- Handle zero probabilities with Laplace smoothing (add-one smoothing)

### 4. Neural Network Predictor Module (`neural_predictor.py`)

**Responsibility:** Train and use a neural network for disease prediction.

**Key Classes:**

```python
class NeuralPredictor:
    def __init__(self, knowledge_base: KnowledgeBase)
    def prepare_training_data(self) -> Tuple[np.ndarray, np.ndarray]
    def build_model(self) -> None
    def train(self, epochs: int = 50, batch_size: int = 32) -> None
    def save_model(self, path: str) -> None
    def load_model(self, path: str) -> None
    def predict(self, symptoms: List[str]) -> Dict[str, float]
    def encode_symptoms(self, symptoms: List[str]) -> np.ndarray
```

**Neural Network Architecture:**

```
Input Layer:    [n_symptoms neurons] - Binary encoding of symptoms
                ↓
Hidden Layer 1: [128 neurons, ReLU activation]
                ↓
Dropout:        [0.3 dropout rate]
                ↓
Hidden Layer 2: [64 neurons, ReLU activation]
                ↓
Dropout:        [0.3 dropout rate]
                ↓
Output Layer:   [n_diseases neurons, Softmax activation]
```

**Training Process:**

1. **Data Preparation:**
   - Create symptom vocabulary (all unique symptoms)
   - Create disease vocabulary (all unique diseases)
   - Encode each record: symptoms → binary vector, disease → one-hot vector
   - Split data: 80% training, 20% validation

2. **Model Configuration:**
   - Loss function: Categorical cross-entropy
   - Optimizer: Adam (learning rate = 0.001)
   - Metrics: Accuracy, Top-3 accuracy

3. **Training:**
   - Train for 50 epochs with early stopping (patience = 10)
   - Use batch size of 32
   - Save best model based on validation accuracy

4. **Prediction:**
   - Encode user symptoms as binary vector
   - Forward pass through network
   - Return softmax probabilities for all diseases

**Library:** scikit-learn's MLPClassifier (simpler alternative to TensorFlow/Keras for MVP)

### 5. Hybrid Scorer Module (`hybrid_scorer.py`)

**Responsibility:** Combine scores from multiple reasoning methods.

**Key Classes:**

```python
class HybridScorer:
    def __init__(self, rule_weight: float = 0.6, nn_weight: float = 0.4)
    def combine_scores(self, 
                      rule_scores: Dict[str, float],
                      bayesian_scores: Dict[str, float],
                      nn_scores: Dict[str, float]) -> List[Dict]
    def normalize_scores(self, scores: Dict[str, float]) -> Dict[str, float]
    def rank_diseases(self, combined_scores: Dict[str, float], top_n: int = 5) -> List[Dict]
```

**Score Combination Algorithm:**

```
Input: 
  - rule_scores: Dict[disease, score] from forward chaining
  - bayesian_scores: Dict[disease, score] from Bayesian network
  - nn_scores: Dict[disease, score] from neural network

Process:
1. Normalize all score dictionaries to 0-1 range
2. For each disease that appears in any score dict:
   a. Get rule_score (use Bayesian score as rule score)
   b. Get nn_score
   c. Calculate: final_score = 0.6 × rule_score + 0.4 × nn_score
   d. If disease only in one method, use that score with reduced weight
3. Convert final scores to 0-100% confidence range
4. Sort diseases by final score descending
5. Return top N diseases with explanations

Output: List[Dict] with structure:
{
  "disease": str,
  "confidence": float (0-100),
  "rule_score": float,
  "nn_score": float,
  "matched_symptoms": List[str],
  "explanation": str
}
```

### 6. Diagnosis Controller Module (`diagnosis_controller.py`)

**Responsibility:** Orchestrate all components and manage the diagnosis workflow.

**Key Classes:**

```python
class DiagnosisController:
    def __init__(self)
    def initialize(self) -> None
    def diagnose(self, symptoms: List[str], top_n: int = 5) -> List[Dict]
    def verify_disease(self, disease: str, symptoms: List[str]) -> Dict
    def get_precautions(self, disease: str) -> List[str]
```

**Diagnosis Workflow:**

```
1. Receive user symptoms
2. Validate and normalize symptoms
3. Run forward chaining → get rule-based matches
4. Run Bayesian inference → get probabilistic scores
5. Run neural network prediction → get ML scores
6. Combine scores using hybrid scorer
7. Retrieve precautions for top diseases
8. Format and return results
```

### 7. User Interface Module (`main.py`)

**Responsibility:** Provide command-line interface with user interaction.

**Key Functions:**

```python
def display_welcome() -> None
def get_user_symptoms() -> List[str]
def display_loading_animation() -> None
def display_results(results: List[Dict]) -> None
def display_explanation(result: Dict) -> None
def main_loop() -> None
```

**CLI Flow:**

```
1. Display welcome banner
2. Show instructions
3. Loop:
   a. Prompt for symptoms (comma-separated)
   b. Validate input
   c. Show loading animation
   d. Call diagnosis_controller.diagnose()
   e. Display results with formatting:
      - Rank number
      - Disease name
      - Confidence percentage
      - Matched symptoms
      - Explanation
      - Precautions
   f. Ask if user wants to:
      - Perform another diagnosis
      - Verify a specific disease (backward chaining)
      - Exit
```

**Animation:** Use simple ASCII spinner or progress dots during processing

### 8. Utilities Module (`utils.py`)

**Responsibility:** Provide helper functions used across modules.

**Key Functions:**

```python
def normalize_text(text: str) -> str
def validate_symptoms(symptoms: List[str], valid_symptoms: Set[str]) -> Tuple[List[str], List[str]]
def find_similar_symptoms(symptom: str, valid_symptoms: Set[str]) -> List[str]
def format_percentage(value: float) -> str
def load_json(path: str) -> Dict
def save_json(data: Dict, path: str) -> None
```

## Data Models

### Rule Structure

```python
{
    "disease": "Malaria",
    "symptoms": ["chills", "vomiting", "high_fever", "sweating", "headache"],
    "probability": 0.85
}
```

### Diagnosis Result Structure

```python
{
    "disease": "Malaria",
    "confidence": 78.5,
    "rule_score": 82.0,
    "nn_score": 73.0,
    "matched_symptoms": ["fever", "chills", "headache"],
    "explanation": "Forward chaining matched 3/5 symptoms. Bayesian probability: 82%. Neural network confidence: 73%.",
    "precautions": ["Consult nearest hospital", "avoid oily food", "avoid non veg food", "keep mosquitos out"]
}
```

### Backward Chaining Result Structure

```python
{
    "disease": "Malaria",
    "confirmed": True,
    "confidence": 85.0,
    "present_symptoms": ["fever", "chills", "headache"],
    "missing_symptoms": ["sweating", "vomiting"],
    "explanation": "3 out of 5 required symptoms are present."
}
```

## Error Handling

### Error Categories and Handling Strategies

1. **Data Loading Errors:**
   - File not found: Display error, exit gracefully
   - Malformed CSV: Log error, skip problematic rows, continue with valid data
   - Empty dataset: Display error, exit gracefully

2. **Input Validation Errors:**
   - Empty symptom list: Prompt user to enter at least one symptom
   - Unknown symptoms: Warn user, suggest similar symptoms using fuzzy matching
   - Invalid disease name (backward chaining): Display available diseases

3. **Model Errors:**
   - Neural network training failure: Log error, continue with rule-based and Bayesian only
   - Model file not found: Train new model or operate without NN component
   - Prediction error: Log error, return results from other methods

4. **Runtime Errors:**
   - Division by zero in probability calculations: Use Laplace smoothing
   - Memory errors: Reduce batch size, simplify model
   - Unexpected exceptions: Log full stack trace, display user-friendly message

### Error Handling Implementation

```python
class DiagnosisError(Exception):
    """Base exception for diagnosis system"""
    pass

class DataLoadError(DiagnosisError):
    """Raised when data loading fails"""
    pass

class ModelError(DiagnosisError):
    """Raised when model operations fail"""
    pass

class ValidationError(DiagnosisError):
    """Raised when input validation fails"""
    pass
```

## Testing Strategy

### Unit Testing

**Test Coverage Areas:**

1. **Knowledge Base Tests:**
   - Test CSV parsing with valid data
   - Test CSV parsing with malformed data
   - Test symptom normalization
   - Test rule generation
   - Test probability calculations

2. **Inference Engine Tests:**
   - Test forward chaining with exact matches
   - Test forward chaining with partial matches
   - Test forward chaining with no matches
   - Test backward chaining with confirmed disease
   - Test backward chaining with unconfirmed disease

3. **Bayesian Network Tests:**
   - Test prior probability calculations
   - Test likelihood calculations
   - Test Bayes' theorem application
   - Test handling of zero probabilities

4. **Neural Network Tests:**
   - Test data encoding
   - Test model training (small dataset)
   - Test model prediction
   - Test model save/load

5. **Hybrid Scorer Tests:**
   - Test score normalization
   - Test score combination
   - Test ranking logic

6. **Utilities Tests:**
   - Test text normalization
   - Test symptom validation
   - Test fuzzy matching

### Integration Testing

1. **End-to-End Diagnosis Flow:**
   - Test complete diagnosis with known symptom sets
   - Verify all components are called correctly
   - Verify results are properly formatted

2. **Component Integration:**
   - Test knowledge base → inference engine integration
   - Test knowledge base → Bayesian network integration
   - Test knowledge base → neural predictor integration
   - Test all components → hybrid scorer integration

### Test Data

- Use subset of actual CSV data for unit tests
- Create synthetic test cases for edge cases
- Use known symptom-disease pairs for validation

### Testing Framework

- Use `pytest` for unit and integration tests
- Use `unittest.mock` for mocking external dependencies
- Aim for >80% code coverage

## Performance Considerations

### Optimization Strategies

1. **Knowledge Base:**
   - Cache parsed rules to JSON file
   - Load cached rules on subsequent runs
   - Use sets for O(1) symptom lookups

2. **Inference Engine:**
   - Use set operations for symptom matching (faster than list iteration)
   - Pre-compute rule symptom sets

3. **Bayesian Network:**
   - Pre-calculate and cache probability tables
   - Use numpy for vectorized probability calculations

4. **Neural Network:**
   - Use batch prediction when possible
   - Cache model in memory after first load
   - Use optimized libraries (scikit-learn with optimized BLAS)

5. **Overall:**
   - Lazy load components (only initialize when needed)
   - Use multiprocessing for parallel inference (optional enhancement)

### Expected Performance

- Knowledge base loading: < 2 seconds
- Single diagnosis (all methods): < 1 second
- Neural network training: < 30 seconds (one-time)
- Memory usage: < 200 MB

## Configuration

### Configuration File (`config.py`)

```python
# File paths
DATA_DIR = "data"
SYMPTOMS_FILE = "DiseaseAndSymptoms.csv"
PRECAUTIONS_FILE = "Disease precaution.csv"
RULES_CACHE_FILE = "data/medical_rules.json"
MODEL_DIR = "models"
NN_MODEL_FILE = "models/nn_model.pkl"

# Scoring weights
RULE_WEIGHT = 0.6
NN_WEIGHT = 0.4

# Neural network parameters
NN_HIDDEN_LAYERS = [128, 64]
NN_DROPOUT_RATE = 0.3
NN_LEARNING_RATE = 0.001
NN_EPOCHS = 50
NN_BATCH_SIZE = 32
NN_VALIDATION_SPLIT = 0.2

# Inference parameters
TOP_N_RESULTS = 5
MIN_CONFIDENCE_THRESHOLD = 0.1

# Bayesian parameters
LAPLACE_SMOOTHING_ALPHA = 1.0

# UI parameters
LOADING_ANIMATION_DELAY = 0.1
```

## Security and Privacy Considerations

1. **Data Privacy:**
   - System operates locally, no data sent to external servers
   - No patient data is stored persistently
   - Symptoms are only kept in memory during session

2. **Input Sanitization:**
   - Validate and sanitize all user inputs
   - Prevent injection attacks through input validation

3. **Disclaimer:**
   - Display clear disclaimer that system is for educational/research purposes
   - Emphasize that results should not replace professional medical advice
   - Recommend consulting healthcare professionals

## Future Enhancements

1. **Advanced Features:**
   - Support for symptom severity levels
   - Age and gender-specific diagnosis
   - Multi-language support
   - Web-based interface
   - Integration with medical databases

2. **Improved AI:**
   - Deep learning models (CNN, RNN)
   - Ensemble methods
   - Active learning for model improvement
   - Explainable AI techniques

3. **Additional Functionality:**
   - Symptom suggestion based on partial input
   - Disease progression tracking
   - Treatment recommendations
   - Drug interaction checking
