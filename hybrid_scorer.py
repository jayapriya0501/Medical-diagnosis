"""
Hybrid Scorer Module

This module combines scores from multiple reasoning methods (rule-based, Bayesian, and neural network)
to produce a unified confidence score for disease predictions.
"""

from typing import Dict, List, Optional
from config import RULE_WEIGHT, NN_WEIGHT, TOP_N_RESULTS


class HybridScorer:
    """
    Combines scores from rule-based inference, Bayesian networks, and neural networks
    using a weighted formula to produce final confidence scores.
    """
    
    def __init__(self, rule_weight: float = RULE_WEIGHT, nn_weight: float = NN_WEIGHT):
        """
        Initialize the HybridScorer with configurable weights.
        
        Args:
            rule_weight: Weight for rule-based/Bayesian scores (default: 0.6)
            nn_weight: Weight for neural network scores (default: 0.4)
        """
        self.rule_weight = rule_weight
        self.nn_weight = nn_weight
        
        # Ensure weights sum to 1.0
        total_weight = rule_weight + nn_weight
        if abs(total_weight - 1.0) > 0.001:
            self.rule_weight = rule_weight / total_weight
            self.nn_weight = nn_weight / total_weight
    
    def normalize_scores(self, scores: Dict[str, float]) -> Dict[str, float]:
        """
        Normalize scores to 0-1 range using min-max normalization.
        
        Args:
            scores: Dictionary mapping disease names to raw scores
            
        Returns:
            Dictionary with normalized scores in 0-1 range
        """
        if not scores:
            return {}
        
        min_score = min(scores.values())
        max_score = max(scores.values())
        
        # Handle case where all scores are the same
        if max_score - min_score < 1e-10:
            return {disease: 1.0 for disease in scores}
        
        normalized = {}
        for disease, score in scores.items():
            normalized[disease] = (score - min_score) / (max_score - min_score)
        
        return normalized
    
    def combine_scores(self,
                      rule_scores: Dict[str, float],
                      bayesian_scores: Dict[str, float],
                      nn_scores: Dict[str, float],
                      matched_symptoms: Optional[Dict[str, List[str]]] = None) -> Dict[str, Dict]:
        """
        Combine scores from multiple reasoning methods using weighted formula.
        
        Formula: Final_Score = rule_weight × Rule_Score + nn_weight × NN_Score
        
        Args:
            rule_scores: Scores from forward chaining inference
            bayesian_scores: Scores from Bayesian network (used as rule scores)
            nn_scores: Scores from neural network
            matched_symptoms: Optional dictionary of matched symptoms per disease
            
        Returns:
            Dictionary mapping disease names to score details including:
                - final_score: Combined weighted score (0-1)
                - rule_score: Normalized rule-based score
                - nn_score: Normalized neural network score
                - matched_symptoms: List of matched symptoms (if provided)
        """
        # Normalize all score dictionaries
        norm_rule_scores = self.normalize_scores(rule_scores) if rule_scores else {}
        norm_bayesian_scores = self.normalize_scores(bayesian_scores) if bayesian_scores else {}
        norm_nn_scores = self.normalize_scores(nn_scores) if nn_scores else {}
        
        # Use Bayesian scores as the primary rule scores (more accurate than simple forward chaining)
        primary_rule_scores = norm_bayesian_scores if norm_bayesian_scores else norm_rule_scores
        
        # Collect all unique diseases from all methods
        all_diseases = set()
        all_diseases.update(primary_rule_scores.keys())
        all_diseases.update(norm_nn_scores.keys())
        
        combined = {}
        
        for disease in all_diseases:
            rule_score = primary_rule_scores.get(disease, 0.0)
            nn_score = norm_nn_scores.get(disease, 0.0)
            
            # Handle cases where disease appears in only one method
            if rule_score > 0 and nn_score > 0:
                # Both methods have scores - use weighted combination
                final_score = (self.rule_weight * rule_score) + (self.nn_weight * nn_score)
            elif rule_score > 0:
                # Only rule-based method has score - use it with reduced weight
                final_score = rule_score * 0.7
            elif nn_score > 0:
                # Only neural network has score - use it with reduced weight
                final_score = nn_score * 0.7
            else:
                # No scores (shouldn't happen, but handle gracefully)
                final_score = 0.0
            
            combined[disease] = {
                'final_score': final_score,
                'rule_score': rule_score,
                'nn_score': nn_score,
                'matched_symptoms': matched_symptoms.get(disease, []) if matched_symptoms else []
            }
        
        return combined
    
    def rank_diseases(self,
                     combined_scores: Dict[str, Dict],
                     top_n: int = TOP_N_RESULTS) -> List[Dict]:
        """
        Rank diseases by final confidence score and format results.
        
        Args:
            combined_scores: Dictionary from combine_scores() with score details
            top_n: Number of top diseases to return
            
        Returns:
            List of dictionaries with ranked disease information, each containing:
                - disease: Disease name
                - confidence: Confidence percentage (0-100)
                - rule_score: Rule-based score percentage
                - nn_score: Neural network score percentage
                - matched_symptoms: List of matched symptoms
                - explanation: Text explanation of score components
        """
        # Sort diseases by final score in descending order
        sorted_diseases = sorted(
            combined_scores.items(),
            key=lambda x: x[1]['final_score'],
            reverse=True
        )
        
        # Take top N diseases
        top_diseases = sorted_diseases[:top_n]
        
        # Format results
        results = []
        for rank, (disease, scores) in enumerate(top_diseases, 1):
            # Convert scores to 0-100% confidence range
            confidence = scores['final_score'] * 100
            rule_score_pct = scores['rule_score'] * 100
            nn_score_pct = scores['nn_score'] * 100
            
            # Generate explanation
            explanation = self._generate_explanation(
                rule_score_pct,
                nn_score_pct,
                scores['matched_symptoms']
            )
            
            result = {
                'rank': rank,
                'disease': disease,
                'confidence': round(confidence, 2),
                'rule_score': round(rule_score_pct, 2),
                'nn_score': round(nn_score_pct, 2),
                'matched_symptoms': scores['matched_symptoms'],
                'explanation': explanation
            }
            
            results.append(result)
        
        return results
    
    def _generate_explanation(self,
                            rule_score: float,
                            nn_score: float,
                            matched_symptoms: List[str]) -> str:
        """
        Generate a human-readable explanation of how the score was calculated.
        
        Args:
            rule_score: Rule-based score percentage
            nn_score: Neural network score percentage
            matched_symptoms: List of matched symptoms
            
        Returns:
            Explanation string
        """
        explanation_parts = []
        
        if rule_score > 0:
            explanation_parts.append(f"Rule-based/Bayesian score: {rule_score:.1f}%")
        
        if nn_score > 0:
            explanation_parts.append(f"Neural network score: {nn_score:.1f}%")
        
        if matched_symptoms:
            symptom_count = len(matched_symptoms)
            symptom_text = "symptom" if symptom_count == 1 else "symptoms"
            explanation_parts.append(f"Matched {symptom_count} {symptom_text}")
        
        if not explanation_parts:
            return "No matching evidence found"
        
        return ". ".join(explanation_parts) + "."
