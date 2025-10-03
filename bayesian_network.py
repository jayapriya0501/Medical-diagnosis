"""
Bayesian Network module for Medical Diagnosis Expert System.
Implements probabilistic reasoning using Bayesian inference.
"""

from typing import Dict, List
from knowledge_base import KnowledgeBase
import config


class BayesianDiagnosticNetwork:
    """
    Implements Bayesian network for probabilistic disease diagnosis.
    Uses Bayes' Theorem to calculate P(Disease | Symptoms).
    """
    
    def __init__(self, knowledge_base: KnowledgeBase):
        """
        Initialize Bayesian Diagnostic Network.
        
        Args:
            knowledge_base: KnowledgeBase instance with loaded data
        """
        self.knowledge_base = knowledge_base
        
        # Probability tables
        self.prior_probabilities: Dict[str, float] = {}
        self.likelihood_table: Dict[str, Dict[str, float]] = {}
        
        # Build network on initialization
        self.build_network()
    
    def build_network(self) -> None:
        """
        Build the Bayesian network by calculating prior probabilities
        and likelihood tables from the dataset.
        """
        self.prior_probabilities = self.calculate_prior_probabilities()
        self._build_likelihood_table()
    
    def calculate_prior_probabilities(self) -> Dict[str, float]:
        """
        Calculate prior probabilities P(Disease) for all diseases.
        P(Disease) = count(disease) / total_records
        
        Returns:
            Dictionary mapping disease names to prior probabilities
        """
        prior_probs = {}
        
        # Count total records (each symptom combination is a record)
        total_records = 0
        disease_counts = {}
        
        for disease, symptom_combinations in self.knowledge_base.disease_symptom_map.items():
            count = len(symptom_combinations)
            disease_counts[disease] = count
            total_records += count
        
        # Calculate prior probability for each disease
        if total_records > 0:
            for disease, count in disease_counts.items():
                prior_probs[disease] = count / total_records
        
        return prior_probs
    
    def _build_likelihood_table(self) -> None:
        """
        Build likelihood table P(Symptom | Disease) for all symptom-disease pairs.
        P(Symptom | Disease) = count(symptom in disease records) / count(disease)
        """
        self.likelihood_table = {}
        
        # For each disease, calculate likelihood of each symptom
        for disease, symptom_combinations in self.knowledge_base.disease_symptom_map.items():
            self.likelihood_table[disease] = {}
            
            # Count total records for this disease
            total_disease_records = len(symptom_combinations)
            
            # Count how often each symptom appears in this disease
            symptom_counts = {}
            for symptoms in symptom_combinations:
                for symptom in symptoms:
                    symptom_counts[symptom] = symptom_counts.get(symptom, 0) + 1
            
            # Calculate likelihood for each symptom
            for symptom in self.knowledge_base.all_symptoms:
                count = symptom_counts.get(symptom, 0)
                
                # Apply Laplace smoothing to avoid zero probabilities
                # P(Symptom | Disease) = (count + alpha) / (total + alpha * num_symptoms)
                alpha = config.LAPLACE_SMOOTHING_ALPHA
                num_symptoms = len(self.knowledge_base.all_symptoms)
                
                likelihood = (count + alpha) / (total_disease_records + alpha * num_symptoms)
                self.likelihood_table[disease][symptom] = likelihood
    
    def calculate_likelihood(self, disease: str, symptom: str) -> float:
        """
        Calculate likelihood P(Symptom | Disease).
        
        Args:
            disease: Disease name
            symptom: Symptom name
            
        Returns:
            Likelihood probability
        """
        if disease not in self.likelihood_table:
            return 0.0
        
        return self.likelihood_table[disease].get(symptom, 0.0)

    def apply_bayes_theorem(self, disease: str, symptoms: List[str]) -> float:
        """
        Apply Bayes' Theorem to calculate P(Disease | Symptoms).
        
        Formula: P(Disease | Symptoms) = P(Symptoms | Disease) × P(Disease) / P(Symptoms)
        
        With conditional independence assumption:
        P(Symptoms | Disease) = ∏ P(Symptom_i | Disease)
        
        Args:
            disease: Disease name
            symptoms: List of symptom names
            
        Returns:
            Posterior probability P(Disease | Symptoms)
        """
        if not symptoms:
            return 0.0
        
        # Get prior probability P(Disease)
        prior = self.prior_probabilities.get(disease, 0.0)
        if prior == 0.0:
            return 0.0
        
        # Calculate P(Symptoms | Disease) using conditional independence
        # P(Symptoms | Disease) = ∏ P(Symptom_i | Disease)
        likelihood_product = 1.0
        for symptom in symptoms:
            likelihood = self.calculate_likelihood(disease, symptom)
            likelihood_product *= likelihood
        
        # Calculate P(Symptoms) - evidence
        # P(Symptoms) = Σ P(Symptoms | Disease_i) × P(Disease_i) for all diseases
        evidence = 0.0
        for d in self.knowledge_base.all_diseases:
            d_prior = self.prior_probabilities.get(d, 0.0)
            d_likelihood_product = 1.0
            for symptom in symptoms:
                d_likelihood = self.calculate_likelihood(d, symptom)
                d_likelihood_product *= d_likelihood
            evidence += d_likelihood_product * d_prior
        
        # Avoid division by zero
        if evidence == 0.0:
            return 0.0
        
        # Apply Bayes' Theorem
        posterior = (likelihood_product * prior) / evidence
        
        return posterior
    
    def predict(self, symptoms: List[str]) -> Dict[str, float]:
        """
        Predict disease probabilities for given symptoms.
        Returns probabilities for all diseases as confidence scores (0-100%).
        
        Args:
            symptoms: List of symptom names
            
        Returns:
            Dictionary mapping disease names to confidence scores (0-100%)
        """
        if not symptoms:
            return {}
        
        # Normalize symptoms
        normalized_symptoms = [self.knowledge_base.normalize_symptom(s) for s in symptoms]
        normalized_symptoms = [s for s in normalized_symptoms if s]  # Remove empty strings
        
        if not normalized_symptoms:
            return {}
        
        # Calculate posterior probability for each disease
        probabilities = {}
        for disease in self.knowledge_base.all_diseases:
            posterior = self.apply_bayes_theorem(disease, normalized_symptoms)
            # Convert to 0-100% confidence score
            confidence = posterior * 100.0
            probabilities[disease] = confidence
        
        return probabilities
