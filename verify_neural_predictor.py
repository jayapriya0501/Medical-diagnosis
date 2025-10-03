"""Quick verification script for Neural Predictor module."""

print("Verifying Neural Predictor implementation...")
print("-" * 50)

# Test imports
print("\n1. Testing imports...")
try:
    from neural_predictor import NeuralPredictor
    from knowledge_base import KnowledgeBase
    import numpy as np
    print("   ✓ All imports successful")
except ImportError as e:
    print(f"   ✗ Import error: {e}")
    exit(1)

# Test class instantiation
print("\n2. Testing class instantiation...")
try:
    kb = KnowledgeBase()
    predictor = NeuralPredictor(kb)
    print("   ✓ NeuralPredictor instantiated successfully")
except Exception as e:
    print(f"   ✗ Instantiation error: {e}")
    exit(1)

# Verify methods exist
print("\n3. Verifying required methods exist...")
required_methods = [
    'prepare_training_data',
    'split_data',
    'build_model',
    'train',
    'save_model',
    'load_model',
    'encode_symptoms',
    'predict'
]

for method in required_methods:
    if hasattr(predictor, method):
        print(f"   ✓ {method}()")
    else:
        print(f"   ✗ {method}() - MISSING")
        exit(1)

print("\n" + "=" * 50)
print("Neural Predictor module verification complete!")
print("All required components are present.")
print("=" * 50)
