"""
Knowledge Base module for Medical Diagnosis Expert System.
Handles loading, parsing, and structuring medical knowledge from CSV datasets.
"""

import pandas as pd
import os
from typing import List, Dict, Set
from exceptions import DataLoadError
from utils import normalize_text, save_json, load_json
import config


class KnowledgeBase:
    """
    Manages medical knowledge base including disease-symptom mappings,
    precautions, and rule generation.
    """
    
    def __init__(self, symptoms_file: str = None, precautions_file: str = None):
        """
        Initialize Knowledge Base.
        
        Args:
            symptoms_file: Path to disease-symptoms CSV file
            precautions_file: Path to disease-precautions CSV file
        """
        self.symptoms_file = symptoms_file or config.SYMPTOMS_FILE
        self.precautions_file = precautions_file or config.PRECAUTIONS_FILE
        
        # Data structures
        self.disease_symptom_map: Dict[str, List[List[str]]] = {}
        self.disease_precaution_map: Dict[str, List[str]] = {}
        self.all_symptoms: Set[str] = set()
        self.all_diseases: Set[str] = set()
        self.rules: List[Dict] = []
        
        # Track if data is loaded
        self._data_loaded = False
    
    def load_data(self) -> None:
        """
        Load and parse data from CSV files.
        Uses cached rules if available, otherwise generates new rules.
        
        Raises:
            DataLoadError: If files are missing or data is corrupted
        """
        try:
            # Try to load cached rules first
            if self.load_rules():
                # Still need to load precautions and build disease-symptom map
                self._load_symptoms_data()
                self._load_precautions_data()
                self._data_loaded = True
                return
            
            # Load disease-symptom data
            self._load_symptoms_data()
            
            # Load disease-precaution data
            self._load_precautions_data()
            
            # Mark data as loaded before generating rules
            self._data_loaded = True
            
            # Generate rules from loaded data
            self.generate_rules()
            
            # Cache the generated rules
            try:
                self.save_rules()
            except Exception:
                # If caching fails, continue without caching
                pass
            
        except FileNotFoundError as e:
            raise DataLoadError(f"Required data file not found: {e}")
        except Exception as e:
            raise DataLoadError(f"Error loading data: {e}")
    
    def _load_symptoms_data(self) -> None:
        """Load and process disease-symptom dataset."""
        if not os.path.exists(self.symptoms_file):
            raise FileNotFoundError(f"Symptoms file not found: {self.symptoms_file}")
        
        # Read CSV file
        df = pd.read_csv(self.symptoms_file)
        
        # Process each row
        for _, row in df.iterrows():
            disease = row['Disease']
            
            # Normalize disease name
            disease_normalized = normalize_text(disease)
            
            # Skip if disease is empty
            if not disease_normalized:
                continue
            
            # Extract symptoms from the row (all columns except Disease)
            symptoms = []
            for col in df.columns[1:]:  # Skip 'Disease' column
                symptom = row[col]
                # Check if symptom is not NaN and not empty
                if pd.notna(symptom) and str(symptom).strip():
                    symptom_normalized = self.normalize_symptom(str(symptom))
                    if symptom_normalized:
                        symptoms.append(symptom_normalized)
                        self.all_symptoms.add(symptom_normalized)
            
            # Add to disease-symptom map
            if symptoms:
                if disease_normalized not in self.disease_symptom_map:
                    self.disease_symptom_map[disease_normalized] = []
                    self.all_diseases.add(disease_normalized)
                
                self.disease_symptom_map[disease_normalized].append(symptoms)
    
    def _load_precautions_data(self) -> None:
        """Load and process disease-precaution dataset."""
        if not os.path.exists(self.precautions_file):
            raise FileNotFoundError(f"Precautions file not found: {self.precautions_file}")
        
        # Read CSV file
        df = pd.read_csv(self.precautions_file)
        
        # Process each row
        for _, row in df.iterrows():
            disease = row['Disease']
            
            # Normalize disease name
            disease_normalized = normalize_text(disease)
            
            # Skip if disease is empty
            if not disease_normalized:
                continue
            
            # Extract precautions
            precautions = []
            for col in df.columns[1:]:  # Skip 'Disease' column
                precaution = row[col]
                # Check if precaution is not NaN and not empty
                if pd.notna(precaution) and str(precaution).strip():
                    precautions.append(str(precaution).strip())
            
            # Add to disease-precaution map
            if precautions:
                self.disease_precaution_map[disease_normalized] = precautions
    
    def normalize_symptom(self, symptom: str) -> str:
        """
        Normalize symptom name.
        
        Args:
            symptom: Raw symptom string
            
        Returns:
            Normalized symptom string
        """
        return normalize_text(symptom)
    
    def get_all_symptoms(self) -> List[str]:
        """
        Get list of all unique symptoms.
        
        Returns:
            List of all symptoms
        """
        return sorted(list(self.all_symptoms))
    
    def get_all_diseases(self) -> List[str]:
        """
        Get list of all unique diseases.
        
        Returns:
            List of all diseases
        """
        return sorted(list(self.all_diseases))
    
    def get_disease_symptoms(self, disease: str) -> List[List[str]]:
        """
        Get symptom combinations for a specific disease.
        
        Args:
            disease: Disease name
            
        Returns:
            List of symptom combinations for the disease
        """
        disease_normalized = normalize_text(disease)
        return self.disease_symptom_map.get(disease_normalized, [])
    
    def get_disease_precautions(self, disease: str) -> List[str]:
        """
        Get precautions for a specific disease.
        
        Args:
            disease: Disease name
            
        Returns:
            List of precautions for the disease
        """
        disease_normalized = normalize_text(disease)
        return self.disease_precaution_map.get(disease_normalized, [])
    
    def get_rules(self) -> List[Dict]:
        """
        Get all generated rules.
        
        Returns:
            List of rule dictionaries
        """
        return self.rules
    
    def generate_rules(self) -> None:
        """
        Generate IF-THEN rules from disease-symptom combinations.
        Each rule contains disease, symptoms, and base probability.
        """
        if not self._data_loaded:
            raise DataLoadError("Data must be loaded before generating rules")
        
        self.rules = []
        
        # Count total symptom combinations for probability calculation
        total_combinations = sum(len(combos) for combos in self.disease_symptom_map.values())
        
        # Generate rules for each disease
        for disease, symptom_combinations in self.disease_symptom_map.items():
            # Count frequency of this disease's combinations
            disease_frequency = len(symptom_combinations)
            
            # Calculate base probability based on frequency
            base_probability = disease_frequency / total_combinations if total_combinations > 0 else 0.0
            
            # Create a rule for each symptom combination
            for symptoms in symptom_combinations:
                rule = {
                    "disease": disease,
                    "symptoms": symptoms,
                    "probability": base_probability
                }
                self.rules.append(rule)
    
    def save_rules(self, path: str = None) -> None:
        """
        Save generated rules to JSON file for caching.
        
        Args:
            path: Path to save rules JSON file (defaults to config.RULES_CACHE_FILE)
        """
        if not self.rules:
            raise DataLoadError("No rules to save. Generate rules first.")
        
        save_path = path or config.RULES_CACHE_FILE
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Save rules to JSON
        save_json({"rules": self.rules}, save_path)
    
    def load_rules(self, path: str = None) -> bool:
        """
        Load cached rules from JSON file.
        
        Args:
            path: Path to load rules JSON file (defaults to config.RULES_CACHE_FILE)
            
        Returns:
            True if rules were loaded successfully, False otherwise
        """
        load_path = path or config.RULES_CACHE_FILE
        
        # Check if cache file exists
        if not os.path.exists(load_path):
            return False
        
        try:
            # Load rules from JSON
            data = load_json(load_path)
            self.rules = data.get("rules", [])
            
            # Extract diseases and symptoms from rules
            for rule in self.rules:
                disease = rule.get("disease", "")
                symptoms = rule.get("symptoms", [])
                
                if disease:
                    self.all_diseases.add(disease)
                
                for symptom in symptoms:
                    self.all_symptoms.add(symptom)
            
            return True
        except Exception:
            return False
