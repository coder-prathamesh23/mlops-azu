"""
Configuration management for Decision-1.1 LLM integration (LOCAL DEVELOPMENT ONLY).

THIS MODULE IS FOR LOCAL DEVELOPMENT ONLY.

For production environments:
- Do NOT use this module
- Do NOT create .env files
- Inject credentials via Azure Key Vault / Azure ML / environment
- Credentials should be managed by infrastructure/DevOps

This module handles credential loading with support for:
- Environment variables (production use: set by container/Azure ML)
- .env file (local development only: .gitignored)
- Graceful fallback with helpful error messages

Security:
- Never commit .env to git (auto-added to .gitignore)
- .env file should NOT exist in production
- API keys come from environment variables in all cases
"""

import os
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# Configuration constants
DECISION_ENDPOINT = "DECISION_ENDPOINT"
DECISION_MODEL = "DECISION_MODEL"
DECISION_API_KEY = "DECISION_1.1_API_KEY"

# Default values
DEFAULT_DECISION_MODEL = "Decision-1.1"
DEFAULT_DECISION_ENDPOINT = "https://aif-central-dslz-westus3.services.ai.azure.com"


def load_env_file(env_path: Optional[str] = None) -> bool:
    """
    Load environment variables from a .env file (LOCAL DEVELOPMENT ONLY).
    
    ⚠️ WARNING: This is for local development only. .env files should NEVER
    exist in production environments. Production credentials are managed by
    Azure ML / container environment variables.
    
    Args:
        env_path: Path to .env file. If None, searches for .env in current directory.
        
    Returns:
        True if .env was found and loaded, False otherwise.
        
    Note:
        - Only loads variables that are not already set in environment
        - .env file is optional for production (uses OS environment variables)
        - .env file is recommended for local development
        - .env file should be in .gitignore
    """
    if env_path is None:
        env_path = ".env"
    
    env_file = Path(env_path)
    
    if not env_file.exists():
        logger.debug(f"No .env file found at {env_path}")
        return False
    
    try:
        with open(env_file, "r") as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and comments
                if not line or line.startswith("#"):
                    continue
                
                # Parse KEY=VALUE format
                if "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip()
                    
                    # Remove quotes if present
                    if value.startswith('"') and value.endswith('"'):
                        value = value[1:-1]
                    elif value.startswith("'") and value.endswith("'"):
                        value = value[1:-1]
                    
                    # Only set if not already in environment (env vars take precedence)
                    if key not in os.environ:
                        os.environ[key] = value
                        logger.debug(f"Loaded {key} from .env file")
        
        logger.info(f"Successfully loaded environment variables from {env_path}")
        return True
        
    except Exception as e:
        logger.warning(f"Error reading .env file at {env_path}: {e}")
        return False


def get_decision_config() -> dict:
    """
    Load and validate Decision-1.1 configuration from environment.
    
    ⚠️ WARNING: For production, do NOT use this function directly.
    This module is for LOCAL DEVELOPMENT only. In production:
    - Credentials are injected by Azure ML / container
    - Use os.environ to access variables directly
    - Never create .env files in production
    
    Priority order:
    1. Environment variables (production: set by container)
    2. .env file (local dev only, auto-gitignored)
    3. Defaults (for DECISION_MODEL)
    
    Returns:
        Dictionary with keys: 'endpoint', 'model', 'api_key'
        
    Raises:
        ValueError: If required configuration is missing
        
    Example:
        # Local development only
        config = get_decision_config()
        endpoint = config['endpoint']
        api_key = config['api_key']
    """
    
    # Try to load .env file if present (doesn't fail if missing)
    # In production, .env should NOT exist
    load_env_file()
    
    # Get configuration values
    endpoint = os.environ.get(DECISION_ENDPOINT)
    model = os.environ.get(DECISION_MODEL, DEFAULT_DECISION_MODEL)
    api_key = os.environ.get(DECISION_API_KEY)
    
    # Validate required fields
    if not endpoint:
        raise ValueError(
            f"Decision-1.1 endpoint not configured. "
            f"Set {DECISION_ENDPOINT} environment variable.\n"
            f"Example: {DEFAULT_DECISION_ENDPOINT}"
        )
    
    if not api_key:
        raise ValueError(
            f"Decision-1.1 API key not configured. "
            f"Set {DECISION_API_KEY} environment variable.\n"
            f"This should be your API key - never commit it to git!"
        )
    
    return {
        "endpoint": endpoint,
        "model": model,
        "api_key": api_key,
    }


def validate_endpoint_url(endpoint: str) -> bool:
    """
    Validate that endpoint URL is properly formatted.
    
    Args:
        endpoint: Endpoint URL to validate
        
    Returns:
        True if valid, False otherwise
    """
    if not endpoint:
        return False
    
    # Must start with https://
    if not endpoint.startswith("https://"):
        logger.warning(f"Endpoint should use HTTPS: {endpoint}")
        return False
    
    # Must have a domain component
    if len(endpoint) < len("https://a"):
        return False
    
    return True


def setup_gitignore_env_file():
    """
    Ensure .env file is in .gitignore to prevent accidental credential commits.
    
    This is a safety helper that adds .env to .gitignore if not already present.
    Should be called once during setup.
    
    Returns:
        True if .gitignore was updated, False if .env was already in .gitignore
    """
    gitignore_path = Path(".gitignore")
    
    if not gitignore_path.exists():
        logger.warning(".gitignore not found. Creating one.")
        gitignore_path.write_text(".env\n")
        logger.info("Created .gitignore with .env entry")
        return True
    
    content = gitignore_path.read_text()
    
    if ".env" in content:
        logger.debug(".env already in .gitignore")
        return False
    
    # Append .env to .gitignore
    with open(gitignore_path, "a") as f:
        f.write("\n.env\n")
    
    logger.info("Added .env to .gitignore")
    return True


def log_config_status():
    """
    Log the current configuration status for debugging.
    
    Shows which variables are set without exposing the actual values.
    """
    endpoint_set = bool(os.environ.get(DECISION_ENDPOINT))
    model_set = bool(os.environ.get(DECISION_MODEL))
    api_key_set = bool(os.environ.get(DECISION_API_KEY))
    
    logger.info(
        f"Decision-1.1 Config Status: "
        f"endpoint={'✓' if endpoint_set else '✗'} "
        f"model={'✓' if model_set else '✗'} "
        f"api_key={'✓' if api_key_set else '✗'}"
    )
