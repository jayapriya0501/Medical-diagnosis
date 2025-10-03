"""
Configuration file for Medical Diagnosis Expert System.
Contains all configuration constants and parameters.
"""

import os

# File paths
DATA_DIR = "data"
SYMPTOMS_FILE = os.path.join(DATA_DIR, "DiseaseAndSymptoms.csv")
PRECAUTIONS_FILE = os.path.join(DATA_DIR, "Disease precaution.csv")
RULES_CACHE_FILE = os.path.join(DATA_DIR, "medical_rules.json")
MODEL_DIR = "models"
NN_MODEL_FILE = os.path.join(MODEL_DIR, "nn_model.pkl")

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
