"""
Unit tests for config.py module.

Tests credential loading, validation, and security measures.
"""

import os
import tempfile
from pathlib import Path
import pytest

from config import (
    get_decision_config,
    load_env_file,
    validate_endpoint_url,
    setup_gitignore_env_file,
    DECISION_ENDPOINT,
    DECISION_API_KEY,
    DECISION_MODEL,
    DEFAULT_DECISION_MODEL,
)


class TestConfigLoading:
    """Test configuration loading from environment variables."""
    
    def setup_method(self):
        """Save and clear environment variables before each test."""
        self.original_env = {}
        for key in [DECISION_ENDPOINT, DECISION_API_KEY, DECISION_MODEL]:
            self.original_env[key] = os.environ.get(key)
            if key in os.environ:
                del os.environ[key]
    
    def teardown_method(self):
        """Restore original environment variables after each test."""
        for key, value in self.original_env.items():
            if value is not None:
                os.environ[key] = value
            elif key in os.environ:
                del os.environ[key]
    
    def test_get_decision_config_success(self):
        """Test successful config loading with all variables set."""
        os.environ[DECISION_ENDPOINT] = "https://test.example.com"
        os.environ[DECISION_API_KEY] = "test-key-123"
        os.environ[DECISION_MODEL] = "Decision-1.1"
        
        config = get_decision_config()
        
        assert config["endpoint"] == "https://test.example.com"
        assert config["api_key"] == "test-key-123"
        assert config["model"] == "Decision-1.1"
    
    def test_get_decision_config_missing_endpoint(self):
        """Test that missing endpoint raises ValueError."""
        os.environ[DECISION_API_KEY] = "test-key-123"
        
        with pytest.raises(ValueError, match="endpoint not configured"):
            get_decision_config()
    
    def test_get_decision_config_missing_api_key(self):
        """Test that missing API key raises ValueError."""
        os.environ[DECISION_ENDPOINT] = "https://test.example.com"
        
        with pytest.raises(ValueError, match="API key not configured"):
            get_decision_config()
    
    def test_get_decision_config_default_model(self):
        """Test that model defaults to DEFAULT_DECISION_MODEL."""
        os.environ[DECISION_ENDPOINT] = "https://test.example.com"
        os.environ[DECISION_API_KEY] = "test-key-123"
        # Don't set DECISION_MODEL
        
        config = get_decision_config()
        
        assert config["model"] == DEFAULT_DECISION_MODEL


class TestEnvFileLoading:
    """Test .env file loading functionality."""
    
    def setup_method(self):
        """Save environment variables before each test."""
        self.original_env = {}
        for key in [DECISION_ENDPOINT, DECISION_API_KEY, DECISION_MODEL]:
            self.original_env[key] = os.environ.get(key)
            if key in os.environ:
                del os.environ[key]
    
    def teardown_method(self):
        """Restore environment variables after each test."""
        for key, value in self.original_env.items():
            if value is not None:
                os.environ[key] = value
            elif key in os.environ:
                del os.environ[key]
    
    def test_load_env_file_success(self):
        """Test successful loading of .env file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False) as f:
            f.write(f"{DECISION_ENDPOINT}=https://test.example.com\n")
            f.write(f"{DECISION_API_KEY}=test-key-456\n")
            env_path = f.name
        
        try:
            result = load_env_file(env_path)
            
            assert result is True
            assert os.environ[DECISION_ENDPOINT] == "https://test.example.com"
            assert os.environ[DECISION_API_KEY] == "test-key-456"
        finally:
            Path(env_path).unlink()
    
    def test_load_env_file_missing(self):
        """Test that missing .env file returns False gracefully."""
        result = load_env_file("/nonexistent/path/.env")
        
        assert result is False
    
    def test_load_env_file_with_quotes(self):
        """Test that quoted values in .env are unquoted."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False) as f:
            f.write(f'{DECISION_API_KEY}="test-key-with-quotes"\n')
            env_path = f.name
        
        try:
            load_env_file(env_path)
            
            assert os.environ[DECISION_API_KEY] == "test-key-with-quotes"
        finally:
            Path(env_path).unlink()
    
    def test_load_env_file_ignores_comments(self):
        """Test that comments in .env are ignored."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False) as f:
            f.write("# This is a comment\n")
            f.write(f"{DECISION_ENDPOINT}=https://test.example.com\n")
            f.write(f"# Another comment\n")
            f.write(f"{DECISION_API_KEY}=test-key-789\n")
            env_path = f.name
        
        try:
            load_env_file(env_path)
            
            assert os.environ[DECISION_ENDPOINT] == "https://test.example.com"
            assert os.environ[DECISION_API_KEY] == "test-key-789"
        finally:
            Path(env_path).unlink()
    
    def test_load_env_file_respects_existing_vars(self):
        """Test that existing environment variables take precedence."""
        os.environ[DECISION_ENDPOINT] = "https://existing.com"
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False) as f:
            f.write(f"{DECISION_ENDPOINT}=https://from-file.com\n")
            env_path = f.name
        
        try:
            load_env_file(env_path)
            
            # Existing variable should not be overwritten
            assert os.environ[DECISION_ENDPOINT] == "https://existing.com"
        finally:
            Path(env_path).unlink()


class TestEndpointValidation:
    """Test endpoint URL validation."""
    
    def test_validate_endpoint_valid(self):
        """Test that valid HTTPS endpoints pass validation."""
        assert validate_endpoint_url("https://test.example.com") is True
        assert validate_endpoint_url("https://api.azure.com/v1/endpoint") is True
    
    def test_validate_endpoint_http(self):
        """Test that HTTP (non-HTTPS) endpoints fail validation."""
        assert validate_endpoint_url("http://test.example.com") is False
    
    def test_validate_endpoint_empty(self):
        """Test that empty endpoint fails validation."""
        assert validate_endpoint_url("") is False
        assert validate_endpoint_url(None) is False
    
    def test_validate_endpoint_too_short(self):
        """Test that too-short endpoint fails validation."""
        assert validate_endpoint_url("https://") is False


class TestGitignoreSetup:
    """Test .gitignore setup for .env file."""
    
    def test_gitignore_creation(self):
        """Test that .gitignore is created if missing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            original_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                
                result = setup_gitignore_env_file()
                
                assert result is True
                gitignore = Path(".gitignore")
                assert gitignore.exists()
                assert ".env" in gitignore.read_text()
            finally:
                os.chdir(original_cwd)
    
    def test_gitignore_already_has_env(self):
        """Test that existing .env entry in .gitignore is not duplicated."""
        with tempfile.TemporaryDirectory() as tmpdir:
            original_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                Path(".gitignore").write_text(".env\n")
                
                result = setup_gitignore_env_file()
                
                assert result is False
                # Should not have duplicate entries
                content = Path(".gitignore").read_text()
                assert content.count(".env") == 1
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
