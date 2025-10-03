"""
Unit tests for DiagnosisController module.
"""

import pytest
from diagnosis_controller import DiagnosisController
from exceptions import DiagnosisError, ValidationError


def test_initialization():
    """Test that DiagnosisController initializes correctly."""
    controller = DiagnosisController()
    assert not controller.is_initialized()
    
    # Initialize the system
    controller.initialize()
    assert controller.is_initialized()
    
    # Check system info
    info = controller.get_system_info()
    assert info['initialized'] is True
    assert info['num_diseases'] > 0
    assert info['num_symptoms'] > 0
    assert info['num_rules'] > 0


def test_diagnose_with_valid_symptoms():
    """Test diagnosis with valid symptoms."""
    controller = DiagnosisController()
    controller.initialize()
    
    # Test with common cold symptoms
    symptoms = ["runny nose", "sneezing", "cough"]
    results = controller.diagnose(symptoms, top_n=5)
    
    assert len(results) > 0
    assert len(results) <= 5
    
    # Check result structure
    for result in results:
        assert 'rank' in result
        assert 'disease' in result
        assert 'confidence' in result
        assert 'rule_score' in result
        assert 'nn_score' in result
        assert 'matched_symptoms' in result
        assert 'precautions' in result
        assert 'explanation' in result
        assert result['confidence'] >= 0
        assert result['confidence'] <= 100


def test_diagnose_with_empty_symptoms():
    """Test that diagnosis fails with empty symptoms."""
    controller = DiagnosisController()
    controller.initialize()
    
    with pytest.raises(ValidationError):
        controller.diagnose([])


def test_diagnose_with_invalid_symptoms():
    """Test diagnosis with invalid symptoms."""
    controller = DiagnosisController()
    controller.initialize()
    
    # Test with completely invalid symptoms
    with pytest.raises(ValidationError):
        controller.diagnose(["xyz123", "abc456"])


def test_diagnose_before_initialization():
    """Test that diagnosis fails before initialization."""
    controller = DiagnosisController()
    
    with pytest.raises(DiagnosisError):
        controller.diagnose(["fever"])


def test_verify_disease_with_valid_input():
    """Test disease verification with valid input."""
    controller = DiagnosisController()
    controller.initialize()
    
    # Get a known disease from the system
    info = controller.get_system_info()
    if info['num_diseases'] > 0:
        # Test with a common disease
        result = controller.verify_disease("malaria", ["fever", "chills", "headache"])
        
        assert 'disease' in result
        assert 'confirmed' in result
        assert 'confidence' in result
        assert 'present_symptoms' in result
        assert 'missing_symptoms' in result
        assert 'explanation' in result
        assert result['confidence'] >= 0
        assert result['confidence'] <= 100


def test_verify_disease_with_invalid_disease():
    """Test that verification fails with invalid disease."""
    controller = DiagnosisController()
    controller.initialize()
    
    with pytest.raises(ValidationError):
        controller.verify_disease("nonexistent_disease_xyz", ["fever"])


def test_verify_disease_with_empty_symptoms():
    """Test that verification fails with empty symptoms."""
    controller = DiagnosisController()
    controller.initialize()
    
    with pytest.raises(ValidationError):
        controller.verify_disease("malaria", [])


def test_get_precautions():
    """Test retrieving precautions for a disease."""
    controller = DiagnosisController()
    controller.initialize()
    
    # Test with a known disease
    try:
        precautions = controller.get_precautions("malaria")
        assert isinstance(precautions, list)
    except ValidationError:
        # Disease might not exist in the dataset
        pass


def test_get_precautions_invalid_disease():
    """Test that getting precautions fails with invalid disease."""
    controller = DiagnosisController()
    controller.initialize()
    
    with pytest.raises(ValidationError):
        controller.get_precautions("nonexistent_disease_xyz")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
