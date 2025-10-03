"""
Diagnosis Controller module for Medical Diagnosis Expert System.
Orchestrates all components and manages the diagnosis workflow.
"""

import logging
from typing import List, Dict, Optional
from knowledge_base import KnowledgeBase
from inference_engine import InferenceEngine
from bayesian_network import BayesianDiagnosticNetwork
from neural_predictor import NeuralPredictor
from hybrid_scorer import HybridScorer
from exceptions import DiagnosisError, DataLoadError, ModelError, ValidationError
from utils import normalize_text, validate_symptoms, find_similar_symptoms
import config


# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DiagnosisController:
    """
    Orchestrates all components of the medical diagnosis system.
    Manages initialization, diagnosis workflow, and disease verification.
    """
    
    def __init__(self):
        """
        Initialize Diagnosis Controller.
        Components are initialized lazily in the initialize() method.
        """
        # Components
        self.knowledge_base: Optional[KnowledgeBase] = None
        self.inference_engine: Optional[InferenceEngine] = None
        self.bayesian_network: Optional[BayesianDiagnosticNetwork] = None
        self.neural_predictor: Optional[NeuralPredictor] = None
        self.hybrid_scorer: Optional[HybridScorer] = None
        
        # Initialization state
        self._initialized = False
        self._nn_available = False
    
    def initialize(self) -> None:
        """
        Initialize all components by loading data and models.
        Handles initialization errors gracefully with fallback mechanisms.
        
        Raises:
            DiagnosisError: If critical components fail to initialize
        """
        try:
            logger.info("Initializing Medical Diagnosis Expert System...")
            
            # Initialize Knowledge Base
            logger.info("Loading knowledge base...")
            self.knowledge_base = KnowledgeBase()
            self.knowledge_base.load_data()
            logger.info(f"Knowledge base loaded: {len(self.knowledge_base.all_diseases)} diseases, "
                       f"{len(self.knowledge_base.all_symptoms)} symptoms")
            
            # Initialize Inference Engine
            logger.info("Initializing inference engine...")
            self.inference_engine = InferenceEngine(self.knowledge_base)
            logger.info("Inference engine initialized")
            
            # Initialize Bayesian Network
            logger.info("Building Bayesian network...")
            self.bayesian_network = BayesianDiagnosticNetwork(self.knowledge_base)
            logger.info("Bayesian network built")
            
            # Initialize Neural Predictor
            logger.info("Initializing neural predictor...")
            try:
                self.neural_predictor = NeuralPredictor(self.knowledge_base)
                
                # Try to load existing model
                try:
                    self.neural_predictor.load_model()
                    logger.info("Neural network model loaded from disk")
                    self._nn_available = True
                except ModelError:
                    # Model doesn't exist, train a new one
                    logger.info("Training new neural network model...")
                    self.neural_predictor.train()
                    self.neural_predictor.save_model()
                    logger.info("Neural network model trained and saved")
                    self._nn_available = True
                    
            except Exception as e:
                logger.warning(f"Neural predictor initialization failed: {e}")
                logger.warning("System will operate with rule-based and Bayesian methods only")
                self.neural_predictor = None
                self._nn_available = False
            
            # Initialize Hybrid Scorer
            logger.info("Initializing hybrid scorer...")
            self.hybrid_scorer = HybridScorer()
            logger.info("Hybrid scorer initialized")
            
            self._initialized = True
            logger.info("System initialization complete")
            
        except DataLoadError as e:
            logger.error(f"Failed to load data: {e}")
            raise DiagnosisError(f"System initialization failed: {e}")
        except Exception as e:
            logger.error(f"Unexpected error during initialization: {e}")
            raise DiagnosisError(f"System initialization failed: {e}")

    def diagnose(self, symptoms: List[str], top_n: int = None) -> List[Dict]:
        """
        Perform comprehensive diagnosis by orchestrating all components.
        
        Workflow:
        1. Validate and normalize input symptoms
        2. Run forward chaining (rule-based inference)
        3. Run Bayesian inference
        4. Run neural network prediction (if available)
        5. Combine scores using hybrid scorer
        6. Retrieve precautions for top diseases
        7. Format and return comprehensive results
        
        Args:
            symptoms: List of symptom strings provided by user
            top_n: Number of top diseases to return (default from config)
            
        Returns:
            List of diagnosis results, each containing:
                - rank: Ranking position
                - disease: Disease name
                - confidence: Overall confidence percentage
                - rule_score: Rule-based score percentage
                - nn_score: Neural network score percentage
                - matched_symptoms: List of matched symptoms
                - precautions: List of recommended precautions
                - explanation: Detailed explanation of diagnosis
                
        Raises:
            ValidationError: If input validation fails
            DiagnosisError: If diagnosis process fails
        """
        if not self._initialized:
            raise DiagnosisError("System not initialized. Call initialize() first.")
        
        if top_n is None:
            top_n = config.TOP_N_RESULTS
        
        try:
            # Step 1: Validate and normalize input symptoms
            logger.info(f"Processing diagnosis request with {len(symptoms)} symptoms")
            
            if not symptoms:
                raise ValidationError("At least one symptom must be provided")
            
            # Normalize symptoms
            normalized_symptoms = [normalize_text(s) for s in symptoms]
            normalized_symptoms = [s for s in normalized_symptoms if s]
            
            if not normalized_symptoms:
                raise ValidationError("No valid symptoms provided after normalization")
            
            # Validate symptoms against knowledge base
            valid_symptoms, invalid_symptoms = validate_symptoms(
                normalized_symptoms,
                self.knowledge_base.all_symptoms
            )
            
            if not valid_symptoms:
                # Try to suggest similar symptoms
                suggestions = []
                for invalid_symptom in invalid_symptoms[:3]:  # Limit to first 3
                    similar = find_similar_symptoms(invalid_symptom, self.knowledge_base.all_symptoms)
                    if similar:
                        suggestions.extend(similar[:2])  # Top 2 suggestions per symptom
                
                error_msg = f"No valid symptoms found in knowledge base."
                if suggestions:
                    error_msg += f" Did you mean: {', '.join(suggestions[:5])}?"
                
                raise ValidationError(error_msg)
            
            if invalid_symptoms:
                logger.warning(f"Unknown symptoms ignored: {invalid_symptoms}")
            
            logger.info(f"Valid symptoms: {valid_symptoms}")
            
            # Step 2: Run forward chaining
            logger.info("Running forward chaining...")
            forward_chain_results = self.inference_engine.forward_chain(valid_symptoms)
            
            # Extract rule-based scores and matched symptoms
            rule_scores = {}
            matched_symptoms_map = {}
            for result in forward_chain_results:
                disease = result['disease']
                rule_scores[disease] = result['confidence'] * 100  # Convert to 0-100 scale
                matched_symptoms_map[disease] = result['matched_symptoms']
            
            logger.info(f"Forward chaining found {len(rule_scores)} potential diseases")
            
            # Step 3: Run Bayesian inference
            logger.info("Running Bayesian inference...")
            bayesian_scores = self.bayesian_network.predict(valid_symptoms)
            logger.info(f"Bayesian inference computed probabilities for {len(bayesian_scores)} diseases")
            
            # Step 4: Run neural network prediction (if available)
            nn_scores = {}
            if self._nn_available and self.neural_predictor:
                try:
                    logger.info("Running neural network prediction...")
                    nn_scores = self.neural_predictor.predict(valid_symptoms)
                    logger.info(f"Neural network predicted {len(nn_scores)} diseases")
                except Exception as e:
                    logger.warning(f"Neural network prediction failed: {e}")
                    logger.warning("Continuing with rule-based and Bayesian methods only")
            
            # Step 5: Combine scores using hybrid scorer
            logger.info("Combining scores...")
            combined_scores = self.hybrid_scorer.combine_scores(
                rule_scores=rule_scores,
                bayesian_scores=bayesian_scores,
                nn_scores=nn_scores,
                matched_symptoms=matched_symptoms_map
            )
            
            # Rank diseases
            ranked_results = self.hybrid_scorer.rank_diseases(combined_scores, top_n=top_n)
            logger.info(f"Ranked top {len(ranked_results)} diseases")
            
            # Step 6: Retrieve precautions for top diseases
            logger.info("Retrieving precautions...")
            for result in ranked_results:
                disease = result['disease']
                precautions = self.knowledge_base.get_disease_precautions(disease)
                result['precautions'] = precautions
            
            logger.info("Diagnosis complete")
            return ranked_results
            
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Error during diagnosis: {e}")
            raise DiagnosisError(f"Diagnosis failed: {e}")

    def verify_disease(self, disease: str, symptoms: List[str]) -> Dict:
        """
        Verify if a specific disease is likely based on user symptoms.
        Uses backward chaining to check required symptoms.
        
        Args:
            disease: Disease name to verify
            symptoms: List of symptom strings provided by user
            
        Returns:
            Dictionary containing:
                - disease: Disease name
                - confirmed: Boolean indicating if disease is confirmed
                - confidence: Confidence percentage (0-100)
                - present_symptoms: List of required symptoms that are present
                - missing_symptoms: List of required symptoms that are missing
                - explanation: Detailed explanation of verification result
                
        Raises:
            ValidationError: If input validation fails
            DiagnosisError: If verification process fails
        """
        if not self._initialized:
            raise DiagnosisError("System not initialized. Call initialize() first.")
        
        try:
            logger.info(f"Verifying disease: {disease}")
            
            # Validate disease name
            if not disease:
                raise ValidationError("Disease name must be provided")
            
            disease_normalized = normalize_text(disease)
            
            # Check if disease exists in knowledge base
            if disease_normalized not in self.knowledge_base.all_diseases:
                # Try to find similar diseases
                similar_diseases = find_similar_symptoms(
                    disease_normalized,
                    self.knowledge_base.all_diseases,
                    threshold=0.6,
                    max_results=5
                )
                
                error_msg = f"Disease '{disease}' not found in knowledge base."
                if similar_diseases:
                    error_msg += f" Did you mean: {', '.join(similar_diseases)}?"
                
                raise ValidationError(error_msg)
            
            # Validate and normalize symptoms
            if not symptoms:
                raise ValidationError("At least one symptom must be provided")
            
            normalized_symptoms = [normalize_text(s) for s in symptoms]
            normalized_symptoms = [s for s in normalized_symptoms if s]
            
            if not normalized_symptoms:
                raise ValidationError("No valid symptoms provided after normalization")
            
            # Validate symptoms against knowledge base
            valid_symptoms, invalid_symptoms = validate_symptoms(
                normalized_symptoms,
                self.knowledge_base.all_symptoms
            )
            
            if invalid_symptoms:
                logger.warning(f"Unknown symptoms ignored: {invalid_symptoms}")
            
            if not valid_symptoms:
                logger.warning("No valid symptoms provided, verification may be inaccurate")
            
            logger.info(f"Valid symptoms for verification: {valid_symptoms}")
            
            # Run backward chaining
            logger.info("Running backward chaining...")
            result = self.inference_engine.backward_chain(disease_normalized, valid_symptoms)
            
            # Convert confidence to 0-100 scale
            result['confidence'] = result['confidence'] * 100
            
            logger.info(f"Verification complete: {result['confirmed']} "
                       f"(confidence: {result['confidence']:.1f}%)")
            
            return result
            
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Error during disease verification: {e}")
            raise DiagnosisError(f"Disease verification failed: {e}")

    def get_precautions(self, disease: str) -> List[str]:
        """
        Retrieve precautions for a specific disease.
        
        Args:
            disease: Disease name
            
        Returns:
            List of precaution strings
            
        Raises:
            ValidationError: If disease is not found
        """
        if not self._initialized:
            raise DiagnosisError("System not initialized. Call initialize() first.")
        
        disease_normalized = normalize_text(disease)
        
        if disease_normalized not in self.knowledge_base.all_diseases:
            raise ValidationError(f"Disease '{disease}' not found in knowledge base")
        
        return self.knowledge_base.get_disease_precautions(disease_normalized)
    
    def is_initialized(self) -> bool:
        """
        Check if the system is initialized and ready for use.
        
        Returns:
            True if system is initialized, False otherwise
        """
        return self._initialized
    
    def is_neural_network_available(self) -> bool:
        """
        Check if neural network component is available.
        
        Returns:
            True if neural network is available, False otherwise
        """
        return self._nn_available
    
    def get_system_info(self) -> Dict:
        """
        Get information about the system state and capabilities.
        
        Returns:
            Dictionary with system information including:
                - initialized: Whether system is initialized
                - nn_available: Whether neural network is available
                - num_diseases: Number of diseases in knowledge base
                - num_symptoms: Number of symptoms in knowledge base
                - num_rules: Number of rules in knowledge base
        """
        info = {
            'initialized': self._initialized,
            'nn_available': self._nn_available,
            'num_diseases': 0,
            'num_symptoms': 0,
            'num_rules': 0
        }
        
        if self._initialized and self.knowledge_base:
            info['num_diseases'] = len(self.knowledge_base.all_diseases)
            info['num_symptoms'] = len(self.knowledge_base.all_symptoms)
            info['num_rules'] = len(self.knowledge_base.get_rules())
        
        return info
