"""
Unit tests for the Hybrid Scorer module
"""

import unittest
from hybrid_scorer import HybridScorer


class TestHybridScorer(unittest.TestCase):
    """Test cases for HybridScorer class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.scorer = HybridScorer(rule_weight=0.6, nn_weight=0.4)
    
    def test_initialization(self):
        """Test HybridScorer initialization"""
        self.assertEqual(self.scorer.rule_weight, 0.6)
        self.assertEqual(self.scorer.nn_weight, 0.4)
    
    def test_initialization_with_normalization(self):
        """Test that weights are normalized if they don't sum to 1.0"""
        scorer = HybridScorer(rule_weight=3.0, nn_weight=2.0)
        self.assertAlmostEqual(scorer.rule_weight, 0.6, places=5)
        self.assertAlmostEqual(scorer.nn_weight, 0.4, places=5)
    
    def test_normalize_scores_basic(self):
        """Test basic score normalization"""
        scores = {'Disease A': 10.0, 'Disease B': 20.0, 'Disease C': 30.0}
        normalized = self.scorer.normalize_scores(scores)
        
        self.assertAlmostEqual(normalized['Disease A'], 0.0)
        self.assertAlmostEqual(normalized['Disease B'], 0.5)
        self.assertAlmostEqual(normalized['Disease C'], 1.0)
    
    def test_normalize_scores_empty(self):
        """Test normalization with empty scores"""
        normalized = self.scorer.normalize_scores({})
        self.assertEqual(normalized, {})
    
    def test_normalize_scores_same_values(self):
        """Test normalization when all scores are the same"""
        scores = {'Disease A': 5.0, 'Disease B': 5.0, 'Disease C': 5.0}
        normalized = self.scorer.normalize_scores(scores)
        
        for disease in normalized:
            self.assertEqual(normalized[disease], 1.0)
    
    def test_combine_scores_both_methods(self):
        """Test score combination when both methods have scores"""
        rule_scores = {'Malaria': 0.8, 'Dengue': 0.6}
        bayesian_scores = {'Malaria': 0.85, 'Dengue': 0.65}
        nn_scores = {'Malaria': 0.7, 'Dengue': 0.5}
        
        combined = self.scorer.combine_scores(rule_scores, bayesian_scores, nn_scores)
        
        self.assertIn('Malaria', combined)
        self.assertIn('Dengue', combined)
        self.assertIn('final_score', combined['Malaria'])
        self.assertIn('rule_score', combined['Malaria'])
        self.assertIn('nn_score', combined['Malaria'])
    
    def test_combine_scores_rule_only(self):
        """Test score combination when only rule-based method has scores"""
        rule_scores = {}
        bayesian_scores = {'Malaria': 0.8}
        nn_scores = {}
        
        combined = self.scorer.combine_scores(rule_scores, bayesian_scores, nn_scores)
        
        self.assertIn('Malaria', combined)
        # Should have reduced weight when only one method
        self.assertLess(combined['Malaria']['final_score'], 0.8)
    
    def test_combine_scores_nn_only(self):
        """Test score combination when only neural network has scores"""
        rule_scores = {}
        bayesian_scores = {}
        nn_scores = {'Dengue': 0.7}
        
        combined = self.scorer.combine_scores(rule_scores, bayesian_scores, nn_scores)
        
        self.assertIn('Dengue', combined)
        # Should have reduced weight when only one method (0.7 reduction factor)
        self.assertAlmostEqual(combined['Dengue']['final_score'], 0.7, places=5)
    
    def test_combine_scores_with_matched_symptoms(self):
        """Test score combination with matched symptoms"""
        rule_scores = {}
        bayesian_scores = {'Malaria': 0.8}
        nn_scores = {'Malaria': 0.7}
        matched_symptoms = {'Malaria': ['fever', 'chills', 'headache']}
        
        combined = self.scorer.combine_scores(
            rule_scores, bayesian_scores, nn_scores, matched_symptoms
        )
        
        self.assertEqual(combined['Malaria']['matched_symptoms'], ['fever', 'chills', 'headache'])
    
    def test_rank_diseases(self):
        """Test disease ranking"""
        combined_scores = {
            'Malaria': {
                'final_score': 0.85,
                'rule_score': 0.9,
                'nn_score': 0.8,
                'matched_symptoms': ['fever', 'chills']
            },
            'Dengue': {
                'final_score': 0.65,
                'rule_score': 0.7,
                'nn_score': 0.6,
                'matched_symptoms': ['fever']
            },
            'Typhoid': {
                'final_score': 0.45,
                'rule_score': 0.5,
                'nn_score': 0.4,
                'matched_symptoms': []
            }
        }
        
        results = self.scorer.rank_diseases(combined_scores, top_n=2)
        
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]['disease'], 'Malaria')
        self.assertEqual(results[0]['rank'], 1)
        self.assertEqual(results[1]['disease'], 'Dengue')
        self.assertEqual(results[1]['rank'], 2)
    
    def test_rank_diseases_confidence_conversion(self):
        """Test that confidence scores are converted to 0-100 range"""
        combined_scores = {
            'Malaria': {
                'final_score': 0.85,
                'rule_score': 0.9,
                'nn_score': 0.8,
                'matched_symptoms': []
            }
        }
        
        results = self.scorer.rank_diseases(combined_scores, top_n=1)
        
        self.assertAlmostEqual(results[0]['confidence'], 85.0, places=1)
        self.assertAlmostEqual(results[0]['rule_score'], 90.0, places=1)
        self.assertAlmostEqual(results[0]['nn_score'], 80.0, places=1)
    
    def test_rank_diseases_explanation(self):
        """Test that explanations are generated"""
        combined_scores = {
            'Malaria': {
                'final_score': 0.85,
                'rule_score': 0.9,
                'nn_score': 0.8,
                'matched_symptoms': ['fever', 'chills']
            }
        }
        
        results = self.scorer.rank_diseases(combined_scores, top_n=1)
        
        self.assertIn('explanation', results[0])
        self.assertIsInstance(results[0]['explanation'], str)
        self.assertGreater(len(results[0]['explanation']), 0)
    
    def test_generate_explanation_with_all_components(self):
        """Test explanation generation with all components"""
        explanation = self.scorer._generate_explanation(
            rule_score=85.0,
            nn_score=75.0,
            matched_symptoms=['fever', 'chills', 'headache']
        )
        
        self.assertIn('Rule-based', explanation)
        self.assertIn('Neural network', explanation)
        self.assertIn('Matched 3 symptoms', explanation)
    
    def test_generate_explanation_no_evidence(self):
        """Test explanation generation with no evidence"""
        explanation = self.scorer._generate_explanation(
            rule_score=0.0,
            nn_score=0.0,
            matched_symptoms=[]
        )
        
        self.assertEqual(explanation, "No matching evidence found")


if __name__ == '__main__':
    unittest.main()
