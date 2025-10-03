"""
Medical Diagnosis Expert System - Command-Line Interface
Main entry point for the interactive CLI application.
"""

import sys
import time
import threading
from typing import List, Optional
from diagnosis_controller import DiagnosisController
from exceptions import DiagnosisError, ValidationError
from utils import normalize_text


def display_welcome() -> None:
    """
    Display welcome banner and instructions for the user.
    """
    banner = """
╔══════════════════════════════════════════════════════════════════════════╗
║                                                                          ║
║          MEDICAL DIAGNOSIS EXPERT SYSTEM                                 ║
║          AI-Powered Symptom Analysis & Disease Prediction                ║
║                                                                          ║
╚══════════════════════════════════════════════════════════════════════════╝

Welcome to the Medical Diagnosis Expert System!

This system uses advanced AI techniques to analyze your symptoms and suggest
possible diseases with confidence scores. It combines:
  • Rule-based reasoning (Forward & Backward Chaining)
  • Probabilistic inference (Bayesian Networks)
  • Machine learning (Neural Networks)

═══════════════════════════════════════════════════════════════════════════

⚠️  IMPORTANT DISCLAIMER:
This system is for EDUCATIONAL and RESEARCH purposes only.
It should NOT be used as a substitute for professional medical advice,
diagnosis, or treatment. Always consult a qualified healthcare provider
for medical concerns.

═══════════════════════════════════════════════════════════════════════════
"""
    print(banner)


def get_user_symptoms() -> List[str]:
    """
    Prompt user for symptoms and parse comma-separated input.
    Validates that at least one symptom is provided.
    
    Returns:
        List of symptom strings entered by user
        
    Raises:
        ValidationError: If no symptoms are provided
    """
    print("\n📋 Enter your symptoms (comma-separated):")
    print("   Example: fever, headache, cough, fatigue")
    print("   Type 'back' to return to main menu\n")
    
    user_input = input("➤ Symptoms: ").strip()
    
    # Check for back command
    if user_input.lower() == 'back':
        return []
    
    # Check if input is empty
    if not user_input:
        raise ValidationError("No symptoms provided. Please enter at least one symptom.")
    
    # Parse comma-separated symptoms
    symptoms = [symptom.strip() for symptom in user_input.split(',')]
    
    # Filter out empty strings
    symptoms = [s for s in symptoms if s]
    
    # Validate that at least one symptom is provided
    if not symptoms:
        raise ValidationError("No valid symptoms provided. Please enter at least one symptom.")
    
    return symptoms


def display_loading_animation(stop_event: threading.Event, message: str = "Analyzing") -> None:
    """
    Display an animated loading indicator with ASCII spinner.
    Runs in a separate thread until stop_event is set.
    
    Args:
        stop_event: Threading event to signal when to stop animation
        message: Message to display alongside the spinner
    """
    spinner_chars = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
    idx = 0
    
    while not stop_event.is_set():
        sys.stdout.write(f'\r{spinner_chars[idx]} {message}...')
        sys.stdout.flush()
        idx = (idx + 1) % len(spinner_chars)
        time.sleep(0.1)
    
    # Clear the line
    sys.stdout.write('\r' + ' ' * (len(message) + 10) + '\r')
    sys.stdout.flush()


def display_results(results: List[dict], show_details: bool = True) -> None:
    """
    Display diagnosis results in a formatted, user-friendly manner.
    Shows rank, disease name, confidence percentage, matched symptoms, and precautions.
    
    Args:
        results: List of diagnosis result dictionaries
        show_details: Whether to show detailed information (matched symptoms, precautions)
    """
    if not results:
        print("\n❌ No matching diseases found for the provided symptoms.")
        print("   Try entering different or more specific symptoms.")
        return
    
    print("\n" + "═" * 78)
    print("                         DIAGNOSIS RESULTS")
    print("═" * 78)
    
    for result in results:
        rank = result.get('rank', 0)
        disease = result.get('disease', 'Unknown')
        confidence = result.get('confidence', 0)
        matched_symptoms = result.get('matched_symptoms', [])
        precautions = result.get('precautions', [])
        
        # Display rank and disease with confidence
        print(f"\n#{rank}. {disease.upper()}")
        print(f"   Confidence: {confidence:.1f}%")
        
        # Display confidence bar
        bar_length = int(confidence / 2)  # Scale to 50 chars max
        bar = '█' * bar_length + '░' * (50 - bar_length)
        print(f"   [{bar}]")
        
        if show_details:
            # Display matched symptoms
            if matched_symptoms:
                print(f"\n   ✓ Matched Symptoms ({len(matched_symptoms)}):")
                for symptom in matched_symptoms:
                    print(f"     • {symptom}")
            
            # Display precautions
            if precautions:
                print(f"\n   💊 Recommended Precautions:")
                for i, precaution in enumerate(precautions, 1):
                    print(f"     {i}. {precaution}")
        
        print("\n" + "─" * 78)
    
    print()


def display_explanation(result: dict) -> None:
    """
    Display detailed explanation of how the diagnosis was reached.
    Shows reasoning breakdown including rule matching, Bayesian probability,
    and neural network contributions.
    
    Args:
        result: Single diagnosis result dictionary
    """
    disease = result.get('disease', 'Unknown')
    confidence = result.get('confidence', 0)
    rule_score = result.get('rule_score', 0)
    nn_score = result.get('nn_score', 0)
    matched_symptoms = result.get('matched_symptoms', [])
    explanation = result.get('explanation', '')
    
    print("\n" + "═" * 78)
    print(f"                    EXPLANATION FOR: {disease.upper()}")
    print("═" * 78)
    
    print(f"\n📊 Overall Confidence: {confidence:.1f}%")
    print(f"\n{explanation}")
    
    print("\n🔍 Score Breakdown:")
    print(f"   • Rule-based Score (Bayesian): {rule_score:.1f}%")
    if nn_score > 0:
        print(f"   • Neural Network Score: {nn_score:.1f}%")
    else:
        print(f"   • Neural Network Score: Not available")
    
    print(f"\n   Final Score = 60% × Rule Score + 40% × NN Score")
    print(f"               = 60% × {rule_score:.1f}% + 40% × {nn_score:.1f}%")
    print(f"               = {confidence:.1f}%")
    
    if matched_symptoms:
        print(f"\n✓ Your symptoms matched {len(matched_symptoms)} symptom(s) for this disease:")
        for symptom in matched_symptoms:
            print(f"   • {symptom}")
    
    print("\n" + "═" * 78 + "\n")


def main_loop(controller: DiagnosisController) -> None:
    """
    Main interactive loop with menu options.
    Provides options for new diagnosis, disease verification, and exit.
    Handles errors gracefully with helpful messages.
    
    Args:
        controller: Initialized DiagnosisController instance
    """
    while True:
        print("\n" + "═" * 78)
        print("                              MAIN MENU")
        print("═" * 78)
        print("\n1. 🔬 New Diagnosis - Analyze symptoms and get disease predictions")
        print("2. 🔍 Verify Disease - Check if you have a specific disease")
        print("3. ℹ️  System Information - View system status and capabilities")
        print("4. ❌ Exit\n")
        
        choice = input("➤ Select an option (1-4): ").strip()
        
        if choice == '1':
            # New diagnosis
            try:
                symptoms = get_user_symptoms()
                
                # Check if user wants to go back
                if not symptoms:
                    continue
                
                print(f"\n✓ Received {len(symptoms)} symptom(s): {', '.join(symptoms)}")
                
                # Start loading animation
                stop_event = threading.Event()
                animation_thread = threading.Thread(
                    target=display_loading_animation,
                    args=(stop_event, "Analyzing symptoms")
                )
                animation_thread.start()
                
                try:
                    # Perform diagnosis
                    results = controller.diagnose(symptoms)
                    
                finally:
                    # Stop animation
                    stop_event.set()
                    animation_thread.join()
                
                # Display results
                display_results(results, show_details=True)
                
                # Ask if user wants detailed explanation
                if results:
                    explain = input("\n➤ Would you like a detailed explanation for any result? (y/n): ").strip().lower()
                    if explain == 'y':
                        rank_input = input("   Enter the rank number (e.g., 1, 2, 3): ").strip()
                        try:
                            rank = int(rank_input)
                            if 1 <= rank <= len(results):
                                display_explanation(results[rank - 1])
                            else:
                                print(f"   ⚠️  Invalid rank. Please enter a number between 1 and {len(results)}.")
                        except ValueError:
                            print("   ⚠️  Invalid input. Please enter a number.")
                
            except ValidationError as e:
                print(f"\n⚠️  Validation Error: {e}")
            except DiagnosisError as e:
                print(f"\n❌ Diagnosis Error: {e}")
            except KeyboardInterrupt:
                print("\n\n⚠️  Operation cancelled by user.")
            except Exception as e:
                print(f"\n❌ Unexpected error: {e}")
                print("   Please try again or contact support if the issue persists.")
        
        elif choice == '2':
            # Verify disease
            try:
                print("\n🔍 Disease Verification")
                disease_name = input("➤ Enter disease name to verify: ").strip()
                
                if not disease_name:
                    print("⚠️  No disease name provided.")
                    continue
                
                symptoms = get_user_symptoms()
                
                # Check if user wants to go back
                if not symptoms:
                    continue
                
                print(f"\n✓ Verifying '{disease_name}' with {len(symptoms)} symptom(s)")
                
                # Start loading animation
                stop_event = threading.Event()
                animation_thread = threading.Thread(
                    target=display_loading_animation,
                    args=(stop_event, "Verifying disease")
                )
                animation_thread.start()
                
                try:
                    # Verify disease
                    result = controller.verify_disease(disease_name, symptoms)
                    
                finally:
                    # Stop animation
                    stop_event.set()
                    animation_thread.join()
                
                # Display verification results
                print("\n" + "═" * 78)
                print("                      VERIFICATION RESULTS")
                print("═" * 78)
                
                disease = result.get('disease', 'Unknown')
                confirmed = result.get('confirmed', False)
                confidence = result.get('confidence', 0)
                present_symptoms = result.get('present_symptoms', [])
                missing_symptoms = result.get('missing_symptoms', [])
                explanation = result.get('explanation', '')
                
                print(f"\nDisease: {disease.upper()}")
                print(f"Status: {'✓ CONFIRMED' if confirmed else '✗ NOT CONFIRMED'}")
                print(f"Confidence: {confidence:.1f}%")
                
                # Display confidence bar
                bar_length = int(confidence / 2)
                bar = '█' * bar_length + '░' * (50 - bar_length)
                print(f"[{bar}]")
                
                print(f"\n{explanation}")
                
                if present_symptoms:
                    print(f"\n✓ Present Symptoms ({len(present_symptoms)}):")
                    for symptom in present_symptoms:
                        print(f"   • {symptom}")
                
                if missing_symptoms:
                    print(f"\n✗ Missing Symptoms ({len(missing_symptoms)}):")
                    for symptom in missing_symptoms:
                        print(f"   • {symptom}")
                
                # Get and display precautions if confirmed
                if confirmed:
                    try:
                        precautions = controller.get_precautions(disease)
                        if precautions:
                            print(f"\n💊 Recommended Precautions:")
                            for i, precaution in enumerate(precautions, 1):
                                print(f"   {i}. {precaution}")
                    except Exception:
                        pass
                
                print("\n" + "═" * 78)
                
            except ValidationError as e:
                print(f"\n⚠️  Validation Error: {e}")
            except DiagnosisError as e:
                print(f"\n❌ Diagnosis Error: {e}")
            except KeyboardInterrupt:
                print("\n\n⚠️  Operation cancelled by user.")
            except Exception as e:
                print(f"\n❌ Unexpected error: {e}")
        
        elif choice == '3':
            # System information
            info = controller.get_system_info()
            
            print("\n" + "═" * 78)
            print("                        SYSTEM INFORMATION")
            print("═" * 78)
            
            print(f"\n✓ System Status: {'Initialized' if info['initialized'] else 'Not Initialized'}")
            print(f"✓ Neural Network: {'Available' if info['nn_available'] else 'Not Available'}")
            print(f"\n📊 Knowledge Base Statistics:")
            print(f"   • Diseases: {info['num_diseases']}")
            print(f"   • Symptoms: {info['num_symptoms']}")
            print(f"   • Rules: {info['num_rules']}")
            
            print("\n🧠 AI Components:")
            print("   • Forward Chaining (Rule-based Inference)")
            print("   • Backward Chaining (Disease Verification)")
            print("   • Bayesian Network (Probabilistic Reasoning)")
            if info['nn_available']:
                print("   • Neural Network (Machine Learning)")
            else:
                print("   • Neural Network (Not Available)")
            
            print("\n" + "═" * 78)
        
        elif choice == '4':
            # Exit
            print("\n" + "═" * 78)
            print("Thank you for using the Medical Diagnosis Expert System!")
            print("Remember: Always consult a healthcare professional for medical advice.")
            print("═" * 78 + "\n")
            sys.exit(0)
        
        else:
            print("\n⚠️  Invalid option. Please select 1, 2, 3, or 4.")


def main():
    """
    Main entry point for the application.
    Initializes the system and starts the interactive loop.
    """
    try:
        # Display welcome message
        display_welcome()
        
        # Initialize the diagnosis controller
        print("🔄 Initializing system...\n")
        controller = DiagnosisController()
        
        # Start loading animation for initialization
        stop_event = threading.Event()
        animation_thread = threading.Thread(
            target=display_loading_animation,
            args=(stop_event, "Loading knowledge base and models")
        )
        animation_thread.start()
        
        try:
            controller.initialize()
        finally:
            stop_event.set()
            animation_thread.join()
        
        print("✓ System initialized successfully!\n")
        
        # Display system info
        info = controller.get_system_info()
        print(f"📊 Loaded {info['num_diseases']} diseases and {info['num_symptoms']} symptoms")
        if info['nn_available']:
            print("🧠 Neural network model loaded")
        else:
            print("⚠️  Neural network not available - using rule-based and Bayesian methods only")
        
        # Start main interactive loop
        main_loop(controller)
        
    except DiagnosisError as e:
        print(f"\n❌ System Error: {e}")
        print("   The system could not be initialized. Please check the data files and try again.")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Program interrupted by user. Exiting...")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Fatal Error: {e}")
        print("   An unexpected error occurred. Please contact support.")
        sys.exit(1)


if __name__ == "__main__":
    main()
