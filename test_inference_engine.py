"""
Test script for Inference Engine module.
"""

from knowledge_base import KnowledgeBase
from inference_engine import InferenceEngine


def test_forward_chaining():
    """Test forward chaining with sample symptoms."""
    print("=" * 60)
    print("Testing Forward Chaining")
    print("=" * 60)
    
    # Initialize knowledge base
    kb = KnowledgeBase()
    kb.load_data()
    
    # Initialize inference engine
    engine = InferenceEngine(kb)
    
    # Test with sample symptoms
    test_symptoms = ["fever", "cough", "fatigue"]
    print(f"\nInput symptoms: {test_symptoms}")
    
    # Perform forward chaining
    results = engine.forward_chain(test_symptoms)
    
    print(f"\nFound {len(results)} possible diseases:")
    for i, result in enumerate(results[:5], 1):
        print(f"\n{i}. {result['disease']}")
        print(f"   Confidence: {result['confidence']:.2%}")
        print(f"   Matched symptoms: {', '.join(result['matched_symptoms'])}")


def test_backward_chaining():
    """Test backward chaining with a specific disease."""
    print("\n" + "=" * 60)
    print("Testing Backward Chaining")
    print("=" * 60)
    
    # Initialize knowledge base
    kb = KnowledgeBase()
    kb.load_data()
    
    # Initialize inference engine
    engine = InferenceEngine(kb)
    
    # Test with a specific disease
    test_disease = "malaria"
    test_symptoms = ["fever", "chills", "headache"]
    
    print(f"\nQuerying disease: {test_disease}")
    print(f"User symptoms: {test_symptoms}")
    
    # Perform backward chaining
    result = engine.backward_chain(test_disease, test_symptoms)
    
    print(f"\nResult:")
    print(f"  Disease: {result['disease']}")
    print(f"  Confirmed: {result['confirmed']}")
    print(f"  Confidence: {result['confidence']:.2%}")
    print(f"  Present symptoms: {', '.join(result['present_symptoms'])}")
    print(f"  Missing symptoms: {', '.join(result['missing_symptoms'])}")
    print(f"  Explanation: {result['explanation']}")


def test_match_rule():
    """Test the match_rule helper function."""
    print("\n" + "=" * 60)
    print("Testing match_rule Helper")
    print("=" * 60)
    
    # Initialize knowledge base
    kb = KnowledgeBase()
    kb.load_data()
    
    # Initialize inference engine
    engine = InferenceEngine(kb)
    
    # Test rule matching
    test_rule = {
        "disease": "test_disease",
        "symptoms": ["fever", "cough"],
        "probability": 0.5
    }
    
    test_symptoms_1 = ["fever", "cough", "headache"]
    test_symptoms_2 = ["fever", "headache"]
    
    match_1 = engine.match_rule(test_rule, test_symptoms_1)
    match_2 = engine.match_rule(test_rule, test_symptoms_2)
    
    print(f"\nRule symptoms: {test_rule['symptoms']}")
    print(f"User symptoms 1: {test_symptoms_1}")
    print(f"Match: {match_1} (Expected: True)")
    
    print(f"\nUser symptoms 2: {test_symptoms_2}")
    print(f"Match: {match_2} (Expected: False)")


if __name__ == "__main__":
    try:
        test_match_rule()
        test_forward_chaining()
        test_backward_chaining()
        print("\n" + "=" * 60)
        print("All tests completed successfully!")
        print("=" * 60)
    except Exception as e:
        print(f"\nError during testing: {e}")
        import traceback
        traceback.print_exc()
