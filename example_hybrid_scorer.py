"""
Example usage of the Hybrid Scorer module
"""

from hybrid_scorer import HybridScorer


def main():
    """Demonstrate HybridScorer functionality"""
    
    # Initialize the scorer
    scorer = HybridScorer(rule_weight=0.6, nn_weight=0.4)
    
    # Example scores from different methods
    rule_scores = {
        'Malaria': 0.75,
        'Dengue': 0.60,
        'Typhoid': 0.45
    }
    
    bayesian_scores = {
        'Malaria': 0.85,
        'Dengue': 0.65,
        'Typhoid': 0.50,
        'Flu': 0.40
    }
    
    nn_scores = {
        'Malaria': 0.80,
        'Dengue': 0.55,
        'Typhoid': 0.48,
        'Flu': 0.35
    }
    
    matched_symptoms = {
        'Malaria': ['fever', 'chills', 'headache', 'sweating'],
        'Dengue': ['fever', 'headache', 'joint_pain'],
        'Typhoid': ['fever', 'weakness'],
        'Flu': ['fever']
    }
    
    # Combine scores
    print("Combining scores from multiple methods...")
    combined = scorer.combine_scores(
        rule_scores,
        bayesian_scores,
        nn_scores,
        matched_symptoms
    )
    
    # Rank diseases
    print("\nRanking diseases by confidence...\n")
    results = scorer.rank_diseases(combined, top_n=5)
    
    # Display results
    print("=" * 80)
    print("DIAGNOSIS RESULTS")
    print("=" * 80)
    
    for result in results:
        print(f"\n{result['rank']}. {result['disease']}")
        print(f"   Overall Confidence: {result['confidence']:.2f}%")
        print(f"   Rule-based Score: {result['rule_score']:.2f}%")
        print(f"   Neural Network Score: {result['nn_score']:.2f}%")
        print(f"   Matched Symptoms: {', '.join(result['matched_symptoms'])}")
        print(f"   Explanation: {result['explanation']}")
    
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
