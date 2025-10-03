"""
Inference Engine module for Medical Diagnosis Expert System.
Implements forward and backward chaining algorithms for logical inference.
"""

from typing import List, Dict, Set
from knowledge_base import KnowledgeBase
from utils import normalize_text


class InferenceEngine:
    """
    Implements forward and backward chaining inference algorithms
    for disease diagnosis based on symptoms.
    """
    
    def __init__(self, knowledge_base: KnowledgeBase):
        """
        Initialize Inference Engine with a knowledge base.
        
        Args:
            knowledge_base: KnowledgeBase instance containing rules and data
        """
        self.knowledge_base = knowledge_base
    
    def match_rule(self, rule: Dict, symptoms: List[str]) -> bool:
        """
        Check if a rule's symptoms are a subset of user symptoms.
        
        Args:
            rule: Rule dictionary with 'symptoms' key
            symptoms: List of user-provided symptoms (normalized)
            
        Returns:
            True if all rule symptoms are present in user symptoms
        """
        rule_symptoms = set(rule.get("symptoms", []))
        user_symptoms = set(symptoms)
        
        # Check if rule symptoms are a subset of user symptoms
        return rule_symptoms.issubset(user_symptoms)
    
    def forward_chain(self, symptoms: List[str]) -> List[Dict]:
        """
        Perform forward chaining to find possible diseases based on symptoms.
        
        Args:
            symptoms: List of user-provided symptoms
            
        Returns:
            List of dictionaries with disease, matched_symptoms, and confidence
            Sorted by confidence in descending order
        """
        # Normalize all user symptoms
        normalized_symptoms = [normalize_text(s) for s in symptoms]
        normalized_symptoms = [s for s in normalized_symptoms if s]  # Remove empty strings
        
        if not normalized_symptoms:
            return []
        
        # Convert to set for faster lookups
        symptom_set = set(normalized_symptoms)
        
        # Dictionary to aggregate results by disease
        disease_results = {}
        
        # Get all rules from knowledge base
        rules = self.knowledge_base.get_rules()
        
        # Iterate through all rules
        for rule in rules:
            rule_symptoms = rule.get("symptoms", [])
            rule_symptom_set = set(rule_symptoms)
            disease = rule.get("disease", "")
            base_probability = rule.get("probability", 0.0)
            
            # Check if rule symptoms are subset of user symptoms
            if rule_symptom_set.issubset(symptom_set):
                # Calculate match percentage
                # Confidence based on how many of the user's symptoms match this rule
                match_percentage = len(rule_symptom_set) / len(symptom_set) if len(symptom_set) > 0 else 0.0
                
                # Calculate confidence score (combine match percentage with base probability)
                confidence = (match_percentage * 0.7 + base_probability * 0.3)
                
                # Find which symptoms matched
                matched_symptoms = list(rule_symptom_set)
                
                # Aggregate by disease (handle multiple matching rules for same disease)
                if disease in disease_results:
                    # Update if this rule has higher confidence
                    if confidence > disease_results[disease]["confidence"]:
                        disease_results[disease]["confidence"] = confidence
                        disease_results[disease]["matched_symptoms"] = matched_symptoms
                    else:
                        # Merge matched symptoms
                        existing_symptoms = set(disease_results[disease]["matched_symptoms"])
                        existing_symptoms.update(matched_symptoms)
                        disease_results[disease]["matched_symptoms"] = list(existing_symptoms)
                else:
                    # Add new disease result
                    disease_results[disease] = {
                        "disease": disease,
                        "matched_symptoms": matched_symptoms,
                        "confidence": confidence
                    }
        
        # Convert to list and sort by confidence
        results = list(disease_results.values())
        results.sort(key=lambda x: x["confidence"], reverse=True)
        
        return results

    def backward_chain(self, disease: str, symptoms: List[str]) -> Dict:
        """
        Perform backward chaining to verify if a specific disease is likely
        based on user symptoms.
        
        Args:
            disease: Disease name to verify
            symptoms: List of user-provided symptoms
            
        Returns:
            Dictionary with disease, confirmed, confidence, present_symptoms,
            missing_symptoms, and explanation
        """
        # Normalize disease name and symptoms
        disease_normalized = normalize_text(disease)
        normalized_symptoms = [normalize_text(s) for s in symptoms]
        normalized_symptoms = [s for s in normalized_symptoms if s]  # Remove empty strings
        
        # Convert to set for faster lookups
        user_symptom_set = set(normalized_symptoms)
        
        # Get all rules for the specified disease
        rules = self.knowledge_base.get_rules()
        disease_rules = [rule for rule in rules if rule.get("disease", "") == disease_normalized]
        
        if not disease_rules:
            return {
                "disease": disease,
                "confirmed": False,
                "confidence": 0.0,
                "present_symptoms": [],
                "missing_symptoms": [],
                "explanation": f"Disease '{disease}' not found in knowledge base."
            }
        
        # Collect all required symptoms across all rules for this disease
        all_required_symptoms = set()
        for rule in disease_rules:
            all_required_symptoms.update(rule.get("symptoms", []))
        
        # Find present and missing symptoms
        present_symptoms = list(all_required_symptoms.intersection(user_symptom_set))
        missing_symptoms = list(all_required_symptoms.difference(user_symptom_set))
        
        # Calculate confirmation confidence based on symptom presence
        total_required = len(all_required_symptoms)
        present_count = len(present_symptoms)
        
        if total_required == 0:
            confidence = 0.0
        else:
            confidence = present_count / total_required
        
        # Determine confirmation status
        if confidence >= 0.9:
            confirmed = True
            status = "highly likely"
        elif confidence >= 0.6:
            confirmed = True
            status = "possible"
        else:
            confirmed = False
            status = "unlikely"
        
        # Create explanation
        explanation = (
            f"{present_count} out of {total_required} required symptoms are present. "
            f"Diagnosis is {status}."
        )
        
        return {
            "disease": disease,
            "confirmed": confirmed,
            "confidence": confidence,
            "present_symptoms": present_symptoms,
            "missing_symptoms": missing_symptoms,
            "explanation": explanation
        }
