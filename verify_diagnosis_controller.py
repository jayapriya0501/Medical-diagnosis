"""
Simple verification script for DiagnosisController.
"""

from diagnosis_controller import DiagnosisController

def main():
    print("=" * 60)
    print("DiagnosisController Verification")
    print("=" * 60)
    
    # Create controller
    print("\n1. Creating DiagnosisController...")
    controller = DiagnosisController()
    print(f"   Initialized: {controller.is_initialized()}")
    
    # Initialize system
    print("\n2. Initializing system...")
    try:
        controller.initialize()
        print("   ✓ System initialized successfully")
    except Exception as e:
        print(f"   ✗ Initialization failed: {e}")
        return
    
    # Get system info
    print("\n3. System Information:")
    info = controller.get_system_info()
    print(f"   - Initialized: {info['initialized']}")
    print(f"   - Neural Network Available: {info['nn_available']}")
    print(f"   - Number of Diseases: {info['num_diseases']}")
    print(f"   - Number of Symptoms: {info['num_symptoms']}")
    print(f"   - Number of Rules: {info['num_rules']}")
    
    # Test diagnosis
    print("\n4. Testing Diagnosis...")
    test_symptoms = ["fever", "cough", "fatigue"]
    print(f"   Symptoms: {test_symptoms}")
    
    try:
        results = controller.diagnose(test_symptoms, top_n=3)
        print(f"   ✓ Diagnosis completed successfully")
        print(f"   Found {len(results)} potential diseases:")
        
        for result in results:
            print(f"\n   Rank {result['rank']}: {result['disease']}")
            print(f"      Confidence: {result['confidence']:.2f}%")
            print(f"      Rule Score: {result['rule_score']:.2f}%")
            print(f"      NN Score: {result['nn_score']:.2f}%")
            print(f"      Matched Symptoms: {', '.join(result['matched_symptoms'][:3])}")
            if result['precautions']:
                print(f"      Precautions: {result['precautions'][0]}")
    except Exception as e:
        print(f"   ✗ Diagnosis failed: {e}")
    
    # Test disease verification
    print("\n5. Testing Disease Verification...")
    test_disease = "malaria"
    test_symptoms_verify = ["fever", "chills", "headache"]
    print(f"   Disease: {test_disease}")
    print(f"   Symptoms: {test_symptoms_verify}")
    
    try:
        result = controller.verify_disease(test_disease, test_symptoms_verify)
        print(f"   ✓ Verification completed successfully")
        print(f"   Confirmed: {result['confirmed']}")
        print(f"   Confidence: {result['confidence']:.2f}%")
        print(f"   Present Symptoms: {', '.join(result['present_symptoms'][:5])}")
        print(f"   Missing Symptoms: {', '.join(result['missing_symptoms'][:5])}")
        print(f"   Explanation: {result['explanation']}")
    except Exception as e:
        print(f"   ✗ Verification failed: {e}")
    
    # Test error handling
    print("\n6. Testing Error Handling...")
    
    # Test with invalid symptoms
    print("   a) Testing with invalid symptoms...")
    try:
        controller.diagnose(["xyz123", "abc456"])
        print("      ✗ Should have raised ValidationError")
    except Exception as e:
        print(f"      ✓ Correctly raised error: {type(e).__name__}")
    
    # Test with empty symptoms
    print("   b) Testing with empty symptoms...")
    try:
        controller.diagnose([])
        print("      ✗ Should have raised ValidationError")
    except Exception as e:
        print(f"      ✓ Correctly raised error: {type(e).__name__}")
    
    # Test with invalid disease
    print("   c) Testing with invalid disease...")
    try:
        controller.verify_disease("nonexistent_disease", ["fever"])
        print("      ✗ Should have raised ValidationError")
    except Exception as e:
        print(f"      ✓ Correctly raised error: {type(e).__name__}")
    
    print("\n" + "=" * 60)
    print("Verification Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
