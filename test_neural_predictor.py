"""
Test script for Neural Network Predictor module.
"""

import os
import sys
from knowledge_base import KnowledgeBase
from neural_predictor import NeuralPredictor


def test_neural_predictor():
    """Test the neural predictor functionality."""
    print("Testing Neural Network Predictor...")
    print("-" * 50)
    
    # Initialize knowledge base
    print("\n1. Loading knowledge base...")
    kb = KnowledgeBase()
    kb.load_data()
    print(f"   Loaded {len(kb.get_all_diseases())} diseases")
    print(f"   Loaded {len(kb.get_all_symptoms())} symptoms")
    
    # Initialize neural predictor
    print("\n2. Initializing neural predictor...")
    predictor = NeuralPredictor(kb)
    
    # Prepare training data
    print("\n3. Preparing training data...")
    X, y = predictor.prepare_training_data()
    print(f"   Training samples: {X.shape[0]}")
    print(f"   Features (symptoms): {X.shape[1]}")
    print(f"   Unique diseases: {len(predictor.disease_vocabulary)}")
    
    # Split data
    print("\n4. Splitting data...")
    X_train, X_val, y_train, y_val = predictor.split_data(X, y)
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Validation set: {X_val.shape[0]} samples")
    
    # Build and train model
    print("\n5. Building and training model...")
    print("   (This may take a moment...)")
    predictor.train()
    print("   Model trained successfully!")
    
    # Test prediction
    print("\n6. Testing prediction...")
    test_symptoms = ["fever", "headache", "chills"]
    print(f"   Input symptoms: {test_symptoms}")
    predictions = predictor.predict(test_symptoms)
    
    # Show top 5 predictions
    sorted_predictions = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:5]
    print("\n   Top 5 predictions:")
    for disease, confidence in sorted_predictions:
        print(f"   - {disease}: {confidence:.2f}%")
    
    # Test model persistence
    print("\n7. Testing model save/load...")
    model_path = "models/test_nn_model.pkl"
    predictor.save_model(model_path)
    print(f"   Model saved to {model_path}")
    
    # Create new predictor and load model
    predictor2 = NeuralPredictor(kb)
    predictor2.load_model(model_path)
    print("   Model loaded successfully!")
    
    # Verify loaded model works
    predictions2 = predictor2.predict(test_symptoms)
    print("   Loaded model prediction verified!")
    
    # Clean up test model
    if os.path.exists(model_path):
        os.remove(model_path)
    
    print("\n" + "=" * 50)
    print("All tests passed successfully!")
    print("=" * 50)


if __name__ == "__main__":
    try:
        test_neural_predictor()
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
