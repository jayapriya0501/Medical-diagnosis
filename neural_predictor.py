"""
Neural Network Predictor module for Medical Diagnosis Expert System.
Implements neural network training and prediction for disease diagnosis.
"""

import numpy as np
import pickle
import os
from typing import List, Dict, Tuple
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from exceptions import ModelError, DataLoadError
from knowledge_base import KnowledgeBase
import config


class NeuralPredictor:
    """
    Neural network-based disease predictor using MLPClassifier.
    Encodes symptoms as binary features and predicts disease probabilities.
    """
    
    def __init__(self, knowledge_base: KnowledgeBase):
        """
        Initialize Neural Predictor.
        
        Args:
            knowledge_base: KnowledgeBase instance with loaded data
        """
        self.knowledge_base = knowledge_base
        self.model: MLPClassifier = None
        self.symptom_vocabulary: List[str] = []
        self.disease_vocabulary: List[str] = []
        self.label_encoder: LabelEncoder = None
        self._is_trained = False
    
    def prepare_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data by encoding symptoms as binary features.
        
        Creates symptom vocabulary and disease vocabulary, then encodes
        each disease-symptom combination as a binary feature vector.
        
        Returns:
            Tuple of (X, y) where:
                X: Binary feature matrix (n_samples, n_symptoms)
                y: Disease labels (n_samples,)
        
        Raises:
            DataLoadError: If knowledge base has no data
        """
        # Get all symptoms and diseases from knowledge base
        self.symptom_vocabulary = self.knowledge_base.get_all_symptoms()
        self.disease_vocabulary = self.knowledge_base.get_all_diseases()
        
        if not self.symptom_vocabulary or not self.disease_vocabulary:
            raise DataLoadError("Knowledge base must be loaded before preparing training data")
        
        # Create symptom to index mapping for efficient encoding
        symptom_to_idx = {symptom: idx for idx, symptom in enumerate(self.symptom_vocabulary)}
        
        # Prepare training samples
        X_list = []
        y_list = []
        
        # Iterate through all diseases and their symptom combinations
        for disease in self.disease_vocabulary:
            symptom_combinations = self.knowledge_base.get_disease_symptoms(disease)
            
            for symptoms in symptom_combinations:
                # Create binary feature vector
                feature_vector = np.zeros(len(self.symptom_vocabulary), dtype=np.float32)
                
                # Set 1 for present symptoms
                for symptom in symptoms:
                    if symptom in symptom_to_idx:
                        feature_vector[symptom_to_idx[symptom]] = 1.0
                
                X_list.append(feature_vector)
                y_list.append(disease)
        
        # Convert to numpy arrays
        X = np.array(X_list)
        y = np.array(y_list)
        
        # Encode disease labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        return X, y_encoded
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   validation_split: float = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into training and validation sets.
        
        Args:
            X: Feature matrix
            y: Labels
            validation_split: Fraction of data to use for validation (default from config)
        
        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        if validation_split is None:
            validation_split = config.NN_VALIDATION_SPLIT
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, 
            test_size=validation_split, 
            random_state=42,
            stratify=y  # Ensure balanced class distribution
        )
        
        return X_train, X_val, y_train, y_val
    
    def build_model(self) -> None:
        """
        Build neural network model using scikit-learn's MLPClassifier.
        
        Configures architecture with:
        - Input layer: n_symptoms neurons
        - Hidden layers: [128, 64] neurons with ReLU activation
        - Output layer: n_diseases neurons with softmax (implicit in MLPClassifier)
        """
        n_symptoms = len(self.symptom_vocabulary)
        n_diseases = len(self.disease_vocabulary)
        
        if n_symptoms == 0 or n_diseases == 0:
            raise ModelError("Cannot build model: symptom or disease vocabulary is empty")
        
        # Create MLPClassifier with specified architecture
        self.model = MLPClassifier(
            hidden_layer_sizes=tuple(config.NN_HIDDEN_LAYERS),  # [128, 64]
            activation='relu',  # ReLU activation for hidden layers
            solver='adam',  # Adam optimizer
            learning_rate_init=config.NN_LEARNING_RATE,  # 0.001
            max_iter=config.NN_EPOCHS,  # 50 epochs
            batch_size=config.NN_BATCH_SIZE,  # 32
            random_state=42,
            early_stopping=True,  # Enable early stopping
            validation_fraction=0.1,  # Use 10% of training data for early stopping
            n_iter_no_change=10,  # Patience for early stopping
            verbose=False
        )
    
    def train(self, epochs: int = None, batch_size: int = None) -> None:
        """
        Train the neural network model on the prepared data.
        
        Args:
            epochs: Number of training epochs (default from config)
            batch_size: Batch size for training (default from config)
        
        Raises:
            ModelError: If model building or training fails
        """
        try:
            # Prepare training data
            X, y = self.prepare_training_data()
            
            # Split data into training and validation sets
            X_train, X_val, y_train, y_val = self.split_data(X, y)
            
            # Build model if not already built
            if self.model is None:
                self.build_model()
            
            # Update model parameters if provided
            if epochs is not None:
                self.model.max_iter = epochs
            if batch_size is not None:
                self.model.batch_size = batch_size
            
            # Train the model
            self.model.fit(X_train, y_train)
            
            # Mark as trained
            self._is_trained = True
            
            # Calculate and store validation accuracy
            val_accuracy = self.model.score(X_val, y_val)
            
        except Exception as e:
            raise ModelError(f"Error training neural network: {e}")
    
    def save_model(self, path: str = None) -> None:
        """
        Save trained model to disk for persistence.
        
        Args:
            path: Path to save model file (default from config)
        
        Raises:
            ModelError: If model is not trained or save fails
        """
        if not self._is_trained or self.model is None:
            raise ModelError("Cannot save model: model has not been trained")
        
        save_path = path or config.NN_MODEL_FILE
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        try:
            # Save model and associated data
            model_data = {
                'model': self.model,
                'symptom_vocabulary': self.symptom_vocabulary,
                'disease_vocabulary': self.disease_vocabulary,
                'label_encoder': self.label_encoder
            }
            
            with open(save_path, 'wb') as f:
                pickle.dump(model_data, f)
                
        except Exception as e:
            raise ModelError(f"Error saving model: {e}")
    
    def load_model(self, path: str = None) -> None:
        """
        Load trained model from disk.
        
        Args:
            path: Path to load model file (default from config)
        
        Raises:
            ModelError: If model file not found or load fails
        """
        load_path = path or config.NN_MODEL_FILE
        
        if not os.path.exists(load_path):
            raise ModelError(f"Model file not found: {load_path}")
        
        try:
            with open(load_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.symptom_vocabulary = model_data['symptom_vocabulary']
            self.disease_vocabulary = model_data['disease_vocabulary']
            self.label_encoder = model_data['label_encoder']
            self._is_trained = True
            
        except Exception as e:
            raise ModelError(f"Error loading model: {e}")
    
    def encode_symptoms(self, symptoms: List[str]) -> np.ndarray:
        """
        Convert user input symptoms to binary feature vector.
        
        Args:
            symptoms: List of symptom strings
        
        Returns:
            Binary feature vector (1, n_symptoms)
        """
        if not self.symptom_vocabulary:
            raise ModelError("Symptom vocabulary not initialized")
        
        # Create symptom to index mapping
        symptom_to_idx = {symptom: idx for idx, symptom in enumerate(self.symptom_vocabulary)}
        
        # Create binary feature vector
        feature_vector = np.zeros(len(self.symptom_vocabulary), dtype=np.float32)
        
        # Normalize and set 1 for present symptoms
        for symptom in symptoms:
            symptom_normalized = self.knowledge_base.normalize_symptom(symptom)
            if symptom_normalized in symptom_to_idx:
                feature_vector[symptom_to_idx[symptom_normalized]] = 1.0
        
        # Reshape to (1, n_symptoms) for prediction
        return feature_vector.reshape(1, -1)
    
    def predict(self, symptoms: List[str]) -> Dict[str, float]:
        """
        Predict disease probabilities for given symptoms.
        
        Args:
            symptoms: List of symptom strings
        
        Returns:
            Dictionary mapping disease names to probability scores (0-100)
        
        Raises:
            ModelError: If model is not trained or prediction fails
        """
        if not self._is_trained or self.model is None:
            raise ModelError("Cannot predict: model has not been trained or loaded")
        
        try:
            # Encode symptoms to binary vector
            X = self.encode_symptoms(symptoms)
            
            # Get probability predictions
            probabilities = self.model.predict_proba(X)[0]
            
            # Map probabilities to disease names
            disease_probabilities = {}
            for idx, prob in enumerate(probabilities):
                disease = self.label_encoder.inverse_transform([idx])[0]
                # Convert to 0-100 scale
                disease_probabilities[disease] = float(prob * 100)
            
            return disease_probabilities
            
        except Exception as e:
            raise ModelError(f"Error during prediction: {e}")
