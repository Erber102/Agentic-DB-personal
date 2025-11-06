import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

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
        print("=" * 60)

    @classmethod
    def validate(cls) -> bool:
        """Validate configuration parameters"""
        errors = []

        if not 0 <= cls.ALPHA <= 1:
            errors.append(f"ALPHA must be between 0 and 1, got {cls.ALPHA}")

        if not 0 <= cls.THRESHOLD <= 1:
            errors.append(f"THRESHOLD must be between 0 and 1, got {cls.THRESHOLD}")

        if cls.NUM_ITERATIONS < 1:
            errors.append(f"NUM_ITERATIONS must be >= 1, got {cls.NUM_ITERATIONS}")

        if cls.CONFIDENCE_TEMPERATURE <= 0:
            errors.append(f"CONFIDENCE_TEMPERATURE must be > 0, got {cls.CONFIDENCE_TEMPERATURE}")

        if errors:
            print("Configuration Errors:")
            for error in errors:
                print(f"  - {error}")
            return False

        return True
