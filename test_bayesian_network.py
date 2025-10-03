"""
Test script for Bayesian Network module.
"""

from knowledge_base import KnowledgeBase
from bayesian_network import BayesianDiagnosticNetwork


def test_bayesian_network():
    """Test Bayesian Network functionality."""
    print("Testing Bayesian Network module...")
    
    # Initialize knowledge base
    print("\n1. Loading knowledge base...")
    kb = KnowledgeBase()
    kb.load_data()
    print(f"   Loaded {len(kb.all_diseases)} diseases and {len(kb.all_symptoms)} symptoms")
    
    # Initialize Bayesian Network
    print("\n2. Building Bayesian Network...")
    bn = BayesianDiagnosticNetwork(kb)
    print(f"   Calculated prior probabilities for {len(bn.prior_probabilities)} diseases")
    print(f"   Built likelihood table for {len(bn.likelihood_table)} diseases")
    
    # Test prior probabilities
    print("\n3. Testing prior probabilities...")
    sample_diseases = list(kb.all_diseases)[:3]
    for disease in sample_diseases:
        prior = bn.prior_probabilities.get(disease, 0.0)
        print(f"   P({disease}) = {prior:.4f}")
    
    # Test likelihood calculation
    print("\n4. Testing likelihood calculation...")
    if sample_diseases and kb.all_symptoms:
        disease = sample_diseases[0]
        sample_symptoms = list(kb.all_symptoms)[:3]
        for symptom in sample_symptoms:
            likelihood = bn.calculate_likelihood(disease, symptom)
            print(f"   P({symptom} | {disease}) = {likelihood:.4f}")
    
    # Test Bayes' Theorem application
    print("\n5. Testing Bayes' Theorem application...")
    test_symptoms = list(kb.all_symptoms)[:5]
    print(f"   Test symptoms: {test_symptoms}")
    
    if sample_diseases:
        disease = sample_diseases[0]
        posterior = bn.apply_bayes_theorem(disease, test_symptoms)
        print(f"   P({disease} | symptoms) = {posterior:.6f}")
    
    # Test predict method
    print("\n6. Testing predict method...")
    predictions = bn.predict(test_symptoms)
    
    # Sort by confidence and show top 5
    sorted_predictions = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"   Top 5 predictions:")
    for disease, confidence in sorted_predictions:
        print(f"   - {disease}: {confidence:.2f}%")
    
    print("\n✓ All tests completed successfully!")


if __name__ == "__main__":
    test_bayesian_network()
