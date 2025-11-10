import os
import logging
from typing import Optional, Dict, Any
from dotenv import load_dotenv
from logging_config import get_logger

load_dotenv()

# Setup logger for this module
logger = get_logger('config')

class V2Config:
    """Configuration for V2.0 Hybrid Scoring Router"""

    # Scoring weights
    ALPHA: float = float(os.getenv("ROUTER_ALPHA", "0.6"))  # Vector similarity weight
    THRESHOLD: float = float(os.getenv("ROUTER_THRESHOLD", "0.60"))  # Execution threshold

    # Confidence sampling parameters
    NUM_ITERATIONS: int = int(os.getenv("CONFIDENCE_NUM_ITERATIONS", "5"))  # Number of LLM samples
    CONFIDENCE_TEMPERATURE: float = float(os.getenv("CONFIDENCE_TEMPERATURE", "1.0"))  # Sampling temperature

    # Collection names
    RAG_COLLECTION: str = os.getenv("RAG_COLLECTION_NAME", "example_collection")
    SCHEMA_COLLECTION: str = os.getenv("SCHEMA_COLLECTION_NAME", "sql_schemas")

    # Database paths
    DB_PATH: str = os.getenv("DB_PATH", "my_lab.db")
    CHROMA_PATH: str = os.getenv("CHROMA_PATH", "./chroma_db")

    # Router behavior
    ENABLE_V2_ROUTER: bool = os.getenv("ENABLE_V2_ROUTER", "true").lower() == "true"
    ROUTER_VERBOSE: bool = os.getenv("ROUTER_VERBOSE", "true").lower() == "true"

    # Intent Normalization Layer
    ENABLE_INTENT_NORMALIZATION: bool = os.getenv("ENABLE_INTENT_NORMALIZATION", "true").lower() == "true"
    INTENT_NORMALIZATION_VERBOSE: bool = os.getenv("INTENT_NORMALIZATION_VERBOSE", "true").lower() == "true"
    MAX_CONTEXT_ENTRIES: int = int(os.getenv("MAX_CONTEXT_ENTRIES", "10"))  # Maximum context entries to keep
    MAX_ENTITIES: int = int(os.getenv("MAX_ENTITIES", "50"))  # Maximum entities to track

    @classmethod
    def display_config(cls):
        """Display current configuration"""
        print("=" * 60)
        print("V2.0 Hybrid Router Configuration")
        print("=" * 60)
        print(f"Alpha (vector weight):     {cls.ALPHA}")
        print(f"Threshold:                 {cls.THRESHOLD}")
        print(f"Num iterations:            {cls.NUM_ITERATIONS}")
        print(f"Confidence temperature:    {cls.CONFIDENCE_TEMPERATURE}")
        print(f"RAG collection:            {cls.RAG_COLLECTION}")
        print(f"Schema collection:         {cls.SCHEMA_COLLECTION}")
        print(f"V2 Router enabled:         {cls.ENABLE_V2_ROUTER}")
        print(f"Verbose mode:              {cls.ROUTER_VERBOSE}")
        print("-" * 60)
        print("Intent Normalization Layer:")
        print(f"  Enabled:                 {cls.ENABLE_INTENT_NORMALIZATION}")
        print(f"  Verbose:                 {cls.INTENT_NORMALIZATION_VERBOSE}")
        print(f"  Max context entries:     {cls.MAX_CONTEXT_ENTRIES}")
        print(f"  Max entities:            {cls.MAX_ENTITIES}")
        print("=" * 60)

    @classmethod
    def validate(cls) -> bool:
        """Validate configuration parameters"""
        errors = []

        # Validate scoring parameters
        if not 0 <= cls.ALPHA <= 1:
            errors.append(f"ALPHA must be between 0 and 1, got {cls.ALPHA}")

        if not 0 <= cls.THRESHOLD <= 1:
            errors.append(f"THRESHOLD must be between 0 and 1, got {cls.THRESHOLD}")

        if cls.NUM_ITERATIONS < 1:
            errors.append(f"NUM_ITERATIONS must be >= 1, got {cls.NUM_ITERATIONS}")

        if cls.CONFIDENCE_TEMPERATURE <= 0:
            errors.append(f"CONFIDENCE_TEMPERATURE must be > 0, got {cls.CONFIDENCE_TEMPERATURE}")

        # Validate Intent Normalization parameters
        if cls.MAX_CONTEXT_ENTRIES < 1:
            errors.append(f"MAX_CONTEXT_ENTRIES must be >= 1, got {cls.MAX_CONTEXT_ENTRIES}")

        if cls.MAX_ENTITIES < 1:
            errors.append(f"MAX_ENTITIES must be >= 1, got {cls.MAX_ENTITIES}")

        # Validate file paths
        if not cls.DB_PATH:
            errors.append("DB_PATH cannot be empty")

        if not cls.CHROMA_PATH:
            errors.append("CHROMA_PATH cannot be empty")

        if errors:
            logger.error("Configuration validation failed", extra={'errors': errors})
            print("Configuration Errors:")
            for error in errors:
                print(f"  - {error}")
            return False

        logger.info("Configuration validation passed")
        return True

    @classmethod
    def get_safe_config(cls) -> Dict[str, Any]:
        """
        Get configuration with safe defaults for all values

        Returns:
            Dictionary with all configuration values
        """
        return {
            'alpha': cls.ALPHA,
            'threshold': cls.THRESHOLD,
            'num_iterations': cls.NUM_ITERATIONS,
            'confidence_temperature': cls.CONFIDENCE_TEMPERATURE,
            'rag_collection': cls.RAG_COLLECTION,
            'schema_collection': cls.SCHEMA_COLLECTION,
            'db_path': cls.DB_PATH,
            'chroma_path': cls.CHROMA_PATH,
            'enable_v2_router': cls.ENABLE_V2_ROUTER,
            'router_verbose': cls.ROUTER_VERBOSE,
            'enable_intent_normalization': cls.ENABLE_INTENT_NORMALIZATION,
            'intent_normalization_verbose': cls.INTENT_NORMALIZATION_VERBOSE,
            'max_context_entries': cls.MAX_CONTEXT_ENTRIES,
            'max_entities': cls.MAX_ENTITIES
        }

    @classmethod
    def get_recommended_config(cls, use_case: str = "balanced") -> Dict[str, Any]:
        """
        Get recommended configuration for specific use cases

        Args:
            use_case: Use case type ("fast", "balanced", "accurate", "cost_optimized")

        Returns:
            Recommended configuration
        """
        recommendations = {
            "fast": {
                "alpha": 0.7,
                "threshold": 0.65,
                "num_iterations": 3,
                "confidence_temperature": 0.8,
                "description": "Fast response, lower accuracy"
            },
            "balanced": {
                "alpha": 0.6,
                "threshold": 0.75,
                "num_iterations": 5,
                "confidence_temperature": 1.0,
                "description": "Balanced speed and accuracy"
            },
            "accurate": {
                "alpha": 0.5,
                "threshold": 0.8,
                "num_iterations": 8,
                "confidence_temperature": 1.2,
                "description": "High accuracy, slower response"
            },
            "cost_optimized": {
                "alpha": 0.8,
                "threshold": 0.7,
                "num_iterations": 3,
                "confidence_temperature": 0.8,
                "description": "Cost optimized, fewer LLM calls"
            }
        }

        return recommendations.get(use_case, recommendations["balanced"])

    @classmethod
    def check_environment(cls) -> Dict[str, bool]:
        """
        Check environment setup

        Returns:
            Dictionary with environment check results
        """
        checks = {
            'openai_api_key': bool(os.getenv('OPENAI_API_KEY')),
            'deepseek_api_key': bool(os.getenv('DEEPSEEK_API_KEY')),
            'google_api_key': bool(os.getenv('GOOGLE_API_KEY')),
            'database_exists': os.path.exists(cls.DB_PATH),
            'chroma_db_exists': os.path.exists(cls.CHROMA_PATH),
            'env_file_exists': os.path.exists('.env')
        }

        # Log environment status
        for check_name, check_result in checks.items():
            level = 'INFO' if check_result else 'WARNING'
            logger.log(
                getattr(logging, level),
                f"Environment check: {check_name} = {check_result}"
            )

        return checks
