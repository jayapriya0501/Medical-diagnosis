"""
Utility functions for Medical Diagnosis Expert System.
Provides helper functions for text normalization, validation, and fuzzy matching.
"""

import json
from typing import List, Tuple, Set, Dict, Any
from difflib import SequenceMatcher


def normalize_text(text: str) -> str:
    """
    Normalize text by converting to lowercase, stripping whitespace,
    and replacing underscores with spaces.
    
    Args:
        text: Input text to normalize
        
    Returns:
        Normalized text string
    """
    if not text:
        return ""
    return text.lower().strip().replace("_", " ")


def validate_symptoms(symptoms: List[str], valid_symptoms: Set[str]) -> Tuple[List[str], List[str]]:
    """
    Validate user symptoms against known symptoms in the knowledge base.
    
    Args:
        symptoms: List of user-provided symptoms
        valid_symptoms: Set of valid symptoms from knowledge base
        
    Returns:
        Tuple of (valid_symptoms_list, invalid_symptoms_list)
    """
    valid = []
    invalid = []
    
    for symptom in symptoms:
        normalized = normalize_text(symptom)
        if normalized in valid_symptoms:
            valid.append(normalized)
        else:
            invalid.append(symptom)
    
    return valid, invalid


def find_similar_symptoms(symptom: str, valid_symptoms: Set[str], threshold: float = 0.6, max_results: int = 3) -> List[str]:
    """
    Find similar symptoms using fuzzy string matching.
    
    Args:
        symptom: The symptom to find matches for
        valid_symptoms: Set of valid symptoms from knowledge base
        threshold: Minimum similarity ratio (0.0 to 1.0)
        max_results: Maximum number of suggestions to return
        
    Returns:
        List of similar symptom suggestions
    """
    normalized_symptom = normalize_text(symptom)
    similarities = []
    
    for valid_symptom in valid_symptoms:
        ratio = SequenceMatcher(None, normalized_symptom, valid_symptom).ratio()
        if ratio >= threshold:
            similarities.append((valid_symptom, ratio))
    
    # Sort by similarity ratio in descending order
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    # Return top N similar symptoms
    return [symptom for symptom, _ in similarities[:max_results]]


def format_percentage(value: float) -> str:
    """
    Format a float value as a percentage string.
    
    Args:
        value: Float value between 0 and 1 (or 0 and 100)
        
    Returns:
        Formatted percentage string (e.g., "85.5%")
    """
    # Handle both 0-1 range and 0-100 range
    if value <= 1.0:
        value *= 100
    return f"{value:.1f}%"


def load_json(path: str) -> Dict[str, Any]:
    """
    Load JSON data from a file.
    
    Args:
        path: Path to JSON file
        
    Returns:
        Dictionary containing JSON data
        
    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If file contains invalid JSON
    """
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Dict[str, Any], path: str) -> None:
    """
    Save data to a JSON file.
    
    Args:
        data: Dictionary to save as JSON
        path: Path to output JSON file
    """
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
