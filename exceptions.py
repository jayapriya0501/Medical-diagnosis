"""
Custom exception classes for Medical Diagnosis Expert System.
Provides specific exception types for different error scenarios.
"""


class DiagnosisError(Exception):
    """
    Base exception class for all diagnosis system errors.
    All custom exceptions in the system inherit from this class.
    """
    pass


class DataLoadError(DiagnosisError):
    """
    Exception raised when data loading fails.
    
    This includes errors such as:
    - Missing CSV files
    - Corrupted or malformed data files
    - Invalid file formats
    - Empty datasets
    """
    pass


class ModelError(DiagnosisError):
    """
    Exception raised when model operations fail.
    
    This includes errors such as:
    - Neural network training failures
    - Model file not found
    - Model loading errors
    - Prediction errors
    """
    pass


class ValidationError(DiagnosisError):
    """
    Exception raised when input validation fails.
    
    This includes errors such as:
    - Empty symptom lists
    - Invalid symptom names
    - Invalid disease names
    - Malformed input data
    """
    pass
