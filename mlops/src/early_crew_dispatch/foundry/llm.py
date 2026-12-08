"""
Foundry LLM Module - Deprecated

This module has been consolidated into early_crew_dispatch.utils.llm
Please import from there instead:
    from early_crew_dispatch.utils.llm import LLM
    from early_crew_dispatch.utils.config import get_decision_config
"""

# For backward compatibility, re-export from utils
from early_crew_dispatch.utils.llm import (
    LLM, NO_COMMENT, CONTEXT_PLACEHOLDER, NO_OUTPUT_TOKEN_COUNT_LOGGING, 
    JSON_OUTPUT_FORMAT, FOUNDRY_ENDPOINT_NAME, FOUNDRY_MODEL_DEPLOYMENT_NAME, 
    FOUNDRY_API_KEY
)

__all__ = [
    'LLM', 'NO_COMMENT', 'CONTEXT_PLACEHOLDER', 'NO_OUTPUT_TOKEN_COUNT_LOGGING', 
    'JSON_OUTPUT_FORMAT', 'FOUNDRY_ENDPOINT_NAME', 'FOUNDRY_MODEL_DEPLOYMENT_NAME', 
    'FOUNDRY_API_KEY'
]
