"""
Unit tests for main.py CLI functions.
Tests the core CLI functions without requiring user interaction.
"""

import pytest
from unittest.mock import Mock, patch
from main import (
    display_welcome,
    get_user_symptoms,
    display_results,
    display_explanation
)
from exceptions import ValidationError


def test_display_welcome(capsys):
    """Test that welcome banner displays correctly."""
    display_welcome()
    captured = capsys.readouterr()
    
    assert "MEDICAL DIAGNOSIS EXPERT SYSTEM" in captured.out
    assert "DISCLAIMER" in captured.out
    assert "EDUCATIONAL and RESEARCH purposes only" in captured.out


def test_get_user_symptoms_valid_input():
    """Test parsing valid comma-separated symptoms."""
    with patch('builtins.input', return_value='fever, cough, headache'):
        symptoms = get_user_symptoms()
        assert len(symptoms) == 3
        assert 'fever' in symptoms
        assert 'cough' in symptoms
        assert 'headache' in symptoms


def test_get_user_symptoms_with_spaces():
    """Test parsing symptoms with extra spaces."""
    with patch('builtins.input', return_value='  fever  ,  cough  ,  headache  '):
        symptoms = get_user_symptoms()
        assert len(symptoms) == 3
        assert all(s.strip() == s for s in symptoms)  # No leading/trailing spaces


def test_get_user_symptoms_empty_input():
    """Test that empty input raises ValidationError."""
    with patch('builtins.input', return_value=''):
        with pytest.raises(ValidationError):
            get_user_symptoms()


def test_get_user_symptoms_back_command():
    """Test that 'back' command returns empty list."""
    with patch('builtins.input', return_value='back'):
        symptoms = get_user_symptoms()
        assert symptoms == []


def test_display_results_with_data(capsys):
    """Test displaying diagnosis results."""
    results = [
        {
            'rank': 1,
            'disease': 'malaria',
            'confidence': 85.5,
            'matched_symptoms': ['fever', 'chills', 'headache'],
            'precautions': ['Consult doctor', 'Rest', 'Drink fluids']
        },
        {
            'rank': 2,
            'disease': 'dengue',
            'confidence': 72.3,
            'matched_symptoms': ['fever', 'headache'],
            'precautions': ['Consult doctor', 'Monitor platelet count']
        }
    ]
    
    display_results(results, show_details=True)
    captured = capsys.readouterr()
    
    assert 'DIAGNOSIS RESULTS' in captured.out
    assert 'MALARIA' in captured.out
    assert 'DENGUE' in captured.out
    assert '85.5%' in captured.out
    assert '72.3%' in captured.out
    assert 'fever' in captured.out
    assert 'Consult doctor' in captured.out


def test_display_results_empty(capsys):
    """Test displaying empty results."""
    display_results([], show_details=True)
    captured = capsys.readouterr()
    
    assert 'No matching diseases found' in captured.out


def test_display_explanation(capsys):
    """Test displaying detailed explanation."""
    result = {
        'disease': 'malaria',
        'confidence': 85.5,
        'rule_score': 88.0,
        'nn_score': 81.5,
        'matched_symptoms': ['fever', 'chills', 'headache'],
        'explanation': 'Forward chaining matched 3/5 symptoms. Bayesian probability: 88%. Neural network confidence: 81.5%.'
    }
    
    display_explanation(result)
    captured = capsys.readouterr()
    
    assert 'EXPLANATION FOR: MALARIA' in captured.out
    assert '85.5%' in captured.out
    assert '88.0%' in captured.out
    assert '81.5%' in captured.out
    assert 'fever' in captured.out
    assert 'chills' in captured.out
    assert 'headache' in captured.out


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
