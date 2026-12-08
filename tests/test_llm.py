"""
Unit tests for LLM class supporting both OpenAI and Decision-1.1 modes.

Tests cover:
- Backward compatibility with OpenAI mode (default)
- Decision-1.1 mode initialization and API calls
- Error handling for both modes
- Response format consistency between modes
"""

import json
import pytest
from unittest.mock import patch, Mock, MagicMock
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mlops', 'src', 'early_crew_dispatch', 'inference'))

# Import the LLM class and related functions
# Note: Adjust import path as needed for your project structure
from early_crew_dispatch.inference.llm import LLM, DecisionAPIClient


class TestLLMBackwardCompatibility:
    """Test backward compatibility with existing OpenAI mode."""
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_llm_openai_mode_default(self, mock_openai_class):
        """Verify that decision_mode=False is the default and OpenAI is initialized."""
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client
        
        llm = LLM(
            prompt="Test prompt [[context]]",
            endpoint="https://openai.example.com",
            modelid="gpt-4",
            api_key="test-key"
        )
        
        assert llm.decision_mode is False
        assert llm.client is not None
        assert llm.decision_client is None
        mock_openai_class.assert_called_once()
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_llm_openai_mode_explicit(self, mock_openai_class):
        """Verify decision_mode=False explicitly works."""
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client
        
        llm = LLM(
            prompt="Test prompt [[context]]",
            endpoint="https://openai.example.com",
            modelid="gpt-4",
            api_key="test-key",
            decision_mode=False
        )
        
        assert llm.decision_mode is False
        assert llm.client is not None
        assert llm.decision_client is None
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_llm_missing_api_key_openai_mode(self, mock_openai_class):
        """Verify ValueError raised when OpenAI API key is missing."""
        with pytest.raises(ValueError, match="API key is missing or empty"):
            LLM(
                prompt="Test",
                endpoint="https://openai.example.com",
                modelid="gpt-4",
                api_key="",
                decision_mode=False
            )
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_llm_missing_endpoint_openai_mode(self, mock_openai_class):
        """Verify ValueError raised when OpenAI endpoint is missing."""
        with pytest.raises(ValueError, match="Endpoint is missing"):
            LLM(
                prompt="Test",
                endpoint="",
                modelid="gpt-4",
                api_key="test-key",
                decision_mode=False
            )


class TestLLMDecisionModeInitialization:
    """Test Decision-1.1 mode initialization."""
    
    def test_llm_decision_mode_with_explicit_params(self):
        """Verify Decision mode initializes with explicit parameters."""
        llm = LLM(
            prompt="N/A",
            endpoint="N/A",
            modelid="N/A",
            api_key="N/A",
            decision_mode=True,
            decision_endpoint="https://decision.example.com",
            decision_api_key="decision-key"
        )
        
        assert llm.decision_mode is True
        assert llm.client is None
        assert llm.decision_client is not None
        assert isinstance(llm.decision_client, DecisionAPIClient)
    
    @patch('early_crew_dispatch.inference.llm.get_decision_config')
    def test_llm_decision_mode_with_config_loading(self, mock_get_config):
        """Verify Decision mode loads config from environment."""
        mock_get_config.return_value = {
            "endpoint": "https://decision.example.com",
            "api_key": "decision-key",
            "model": "Decision-1.1"
        }
        
        llm = LLM(
            prompt="N/A",
            endpoint="N/A",
            modelid="N/A",
            api_key="N/A",
            decision_mode=True
        )
        
        assert llm.decision_mode is True
        assert llm.decision_client is not None
        mock_get_config.assert_called_once()
    
    def test_llm_decision_mode_missing_endpoint(self):
        """Verify ValueError when Decision endpoint is missing."""
        with pytest.raises(ValueError, match="Decision endpoint is missing"):
            LLM(
                prompt="N/A",
                endpoint="N/A",
                modelid="N/A",
                api_key="N/A",
                decision_mode=True,
                decision_endpoint=None,
                decision_api_key="key"
            )
    
    def test_llm_decision_mode_missing_api_key(self):
        """Verify ValueError when Decision API key is missing."""
        with pytest.raises(ValueError, match="Decision API key is missing"):
            LLM(
                prompt="N/A",
                endpoint="N/A",
                modelid="N/A",
                api_key="N/A",
                decision_mode=True,
                decision_endpoint="https://decision.example.com",
                decision_api_key=None
            )


class TestLLMOpenAIResponse:
    """Test OpenAI response generation."""
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_get_openai_response_success(self, mock_openai_class):
        """Verify successful OpenAI API call and response."""
        mock_client = MagicMock()
        mock_completion = MagicMock()
        mock_completion.choices[0].message.content = json.dumps({
            "pred_crew_needed": True,
            "pred_crew_explanation": "Pole down",
            "llm": {
                "pole_on_ground": True,
                "pole_broken_or_snapped": False,
                "did_vehicle_hit_pole": False,
                "wire_on_vehicle": False,
                "make_safe_team_requested": False,
                "911_call": False,
                "intersection_blocked": False,
                "multiple_damage_points": False,
                "outage": False
            }
        })
        mock_completion.usage.completion_tokens = 100
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai_class.return_value = mock_client
        
        llm = LLM(
            prompt="Test [[context]]",
            endpoint="https://openai.example.com",
            modelid="gpt-4",
            api_key="test-key",
            decision_mode=False
        )
        
        response = llm.get_llm_response_content("Pole down on main street")
        
        assert isinstance(response, str)
        response_data = json.loads(response)
        assert response_data["pred_crew_needed"] is True
        assert response_data["llm"]["pole_on_ground"] is True
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_get_openai_response_api_error(self, mock_openai_class):
        """Verify error handling for OpenAI API failures."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("API error")
        mock_openai_class.return_value = mock_client
        
        llm = LLM(
            prompt="Test [[context]]",
            endpoint="https://openai.example.com",
            modelid="gpt-4",
            api_key="test-key",
            decision_mode=False
        )
        
        with pytest.raises(Exception, match="API error"):
            llm.get_llm_response_content("Test comment")


class TestLLMDecisionResponse:
    """Test Decision-1.1 response generation."""
    
    @patch('early_crew_dispatch.inference.llm.DecisionAPIClient')
    def test_get_decision_response_success(self, mock_decision_client_class):
        """Verify successful Decision API call and response."""
        mock_decision_client = MagicMock()
        mock_decision_client.call_decision_api.return_value = {
            "pole_on_ground": True,
            "pole_broken_or_snapped": False,
            "did_vehicle_hit_pole": False,
            "wire_on_vehicle": False,
            "make_safe_team_requested": False,
            "911_call": False,
            "intersection_blocked": False,
            "multiple_damage_points": False
        }
        mock_decision_client_class.return_value = mock_decision_client
        
        with patch('early_crew_dispatch.inference.llm.DecisionAPIClient', mock_decision_client_class):
            llm = LLM(
                prompt="N/A",
                endpoint="N/A",
                modelid="N/A",
                api_key="N/A",
                decision_mode=True,
                decision_endpoint="https://decision.example.com",
                decision_api_key="decision-key"
            )
            llm.decision_client = mock_decision_client
            
            response = llm.get_llm_response_content("Pole down on main street")
            
            assert isinstance(response, str)
            response_data = json.loads(response)
            assert response_data["pred_crew_needed"] is True
            assert response_data["llm"]["pole_on_ground"] is True
            mock_decision_client.call_decision_api.assert_called_once()
    
    @patch('early_crew_dispatch.inference.llm.DecisionAPIClient')
    def test_get_decision_response_api_error(self, mock_decision_client_class):
        """Verify error handling for Decision API failures."""
        mock_decision_client = MagicMock()
        mock_decision_client.call_decision_api.side_effect = ValueError("401: Unauthorized")
        mock_decision_client_class.return_value = mock_decision_client
        
        with patch('early_crew_dispatch.inference.llm.DecisionAPIClient', mock_decision_client_class):
            llm = LLM(
                prompt="N/A",
                endpoint="N/A",
                modelid="N/A",
                api_key="N/A",
                decision_mode=True,
                decision_endpoint="https://decision.example.com",
                decision_api_key="decision-key"
            )
            llm.decision_client = mock_decision_client
            
            with pytest.raises(ValueError):
                llm.get_llm_response_content("Test comment")


class TestLLMResponseConsistency:
    """Test that both modes produce consistent output format."""
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_response_format_matches_schema_openai(self, mock_openai_class):
        """Verify OpenAI response matches expected JSON schema."""
        mock_client = MagicMock()
        mock_completion = MagicMock()
        mock_completion.choices[0].message.content = json.dumps({
            "pred_crew_needed": True,
            "pred_crew_explanation": "Pole down",
            "llm": {
                "pole_on_ground": True,
                "pole_broken_or_snapped": False,
                "did_vehicle_hit_pole": False,
                "wire_on_vehicle": False,
                "make_safe_team_requested": False,
                "911_call": False,
                "intersection_blocked": False,
                "multiple_damage_points": False
            }
        })
        mock_completion.usage.completion_tokens = 100
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai_class.return_value = mock_client
        
        llm = LLM(
            prompt="Test [[context]]",
            endpoint="https://openai.example.com",
            modelid="gpt-4",
            api_key="test-key",
            decision_mode=False
        )
        
        response = llm.get_llm_response_content("Test comment")
        response_data = json.loads(response)
        
        # Verify required fields
        assert "pred_crew_needed" in response_data
        assert "pred_crew_explanation" in response_data
        assert "llm" in response_data
        assert isinstance(response_data["pred_crew_needed"], bool)
        assert isinstance(response_data["pred_crew_explanation"], str)
        assert isinstance(response_data["llm"], dict)
        
        # Verify LLM fields
        required_llm_fields = [
            "pole_on_ground", "pole_broken_or_snapped", "did_vehicle_hit_pole",
            "wire_on_vehicle", "make_safe_team_requested", "911_call",
            "intersection_blocked", "multiple_damage_points", "outage"
        ]
        for field in required_llm_fields:
            assert field in response_data["llm"]
            assert isinstance(response_data["llm"][field], bool)
    
    @patch('early_crew_dispatch.inference.llm.DecisionAPIClient')
    def test_response_format_matches_schema_decision(self, mock_decision_client_class):
        """Verify Decision response matches expected JSON schema."""
        mock_decision_client = MagicMock()
        mock_decision_client.call_decision_api.return_value = {
            "pole_on_ground": True,
            "pole_broken_or_snapped": False,
            "did_vehicle_hit_pole": False,
            "wire_on_vehicle": False,
            "make_safe_team_requested": False,
            "911_call": False,
            "intersection_blocked": False,
            "multiple_damage_points": False,
            "outage": False,
            "pred_crew_needed": True
        }
        mock_decision_client_class.return_value = mock_decision_client
        
        with patch('early_crew_dispatch.inference.llm.DecisionAPIClient', mock_decision_client_class):
            llm = LLM(
                prompt="N/A",
                endpoint="N/A",
                modelid="N/A",
                api_key="N/A",
                decision_mode=True,
                decision_endpoint="https://decision.example.com",
                decision_api_key="decision-key"
            )
            llm.decision_client = mock_decision_client
            
            response = llm.get_llm_response_content("Test comment")
            response_data = json.loads(response)
            
            # Verify required fields (same as OpenAI)
            assert "pred_crew_needed" in response_data
            assert "pred_crew_explanation" in response_data
            assert "llm" in response_data
            assert isinstance(response_data["pred_crew_needed"], bool)
            assert isinstance(response_data["pred_crew_explanation"], str)
            assert isinstance(response_data["llm"], dict)
            
            # Verify LLM fields
            required_llm_fields = [
                "pole_on_ground", "pole_broken_or_snapped", "did_vehicle_hit_pole",
                "wire_on_vehicle", "make_safe_team_requested", "911_call",
                "intersection_blocked", "multiple_damage_points", "outage"
            ]
            for field in required_llm_fields:
                assert field in response_data["llm"]
                assert isinstance(response_data["llm"][field], bool)


class TestLLMRoutingLogic:
    """Test routing between OpenAI and Decision modes."""
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_routing_to_openai_mode(self, mock_openai_class):
        """Verify routing calls _get_openai_response in OpenAI mode."""
        mock_client = MagicMock()
        mock_completion = MagicMock()
        mock_completion.choices[0].message.content = json.dumps({
            "pred_crew_needed": False,
            "pred_crew_explanation": "No crew needed",
            "llm": {
                "pole_on_ground": False,
                "pole_broken_or_snapped": False,
                "did_vehicle_hit_pole": False,
                "wire_on_vehicle": False,
                "make_safe_team_requested": False,
                "911_call": False,
                "intersection_blocked": False,
                "multiple_damage_points": False,
                "outage": False
            }
        })
        mock_completion.usage.completion_tokens = 50
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai_class.return_value = mock_client
        
        llm = LLM(
            prompt="Test [[context]]",
            endpoint="https://openai.example.com",
            modelid="gpt-4",
            api_key="test-key",
            decision_mode=False
        )
        
        response = llm.get_llm_response_content("Test")
        assert mock_client.chat.completions.create.called
    
    @patch('early_crew_dispatch.inference.llm.DecisionAPIClient')
    def test_routing_to_decision_mode(self, mock_decision_client_class):
        """Verify routing calls _get_decision_response in Decision mode."""
        mock_decision_client = MagicMock()
        mock_decision_client.call_decision_api.return_value = {
            "pole_on_ground": False,
            "pole_broken_or_snapped": False,
            "did_vehicle_hit_pole": False,
            "wire_on_vehicle": False,
            "make_safe_team_requested": False,
            "911_call": False,
            "intersection_blocked": False,
            "multiple_damage_points": False,
            "outage": False,
            "pred_crew_needed": False
        }
        mock_decision_client_class.return_value = mock_decision_client
        
        with patch('early_crew_dispatch.inference.llm.DecisionAPIClient', mock_decision_client_class):
            llm = LLM(
                prompt="N/A",
                endpoint="N/A",
                modelid="N/A",
                api_key="N/A",
                decision_mode=True,
                decision_endpoint="https://decision.example.com",
                decision_api_key="decision-key"
            )
            llm.decision_client = mock_decision_client
            
            response = llm.get_llm_response_content("Test")
            assert mock_decision_client.call_decision_api.called


class TestConversionMethod:
    """Test convert_decision_to_json_response method."""
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_convert_decision_to_json_crew_needed_true(self, mock_openai_class):
        """Verify crew_needed=True when pole on ground."""
        mock_openai_class.return_value = MagicMock()
        llm = LLM(
            prompt="Test",
            endpoint="https://openai.example.com",
            modelid="gpt-4",
            api_key="test-key"
        )
        
        decision_results = {
            "pole_on_ground": True,
            "pole_broken_or_snapped": False,
            "did_vehicle_hit_pole": False,
            "wire_on_vehicle": False,
            "make_safe_team_requested": False,
            "911_call": False,
            "intersection_blocked": False,
            "multiple_damage_points": False
        }
        
        response_json = llm.convert_decision_to_json_response(decision_results)
        response_data = json.loads(response_json)
        
        assert response_data["pred_crew_needed"] is True
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_convert_decision_to_json_crew_needed_false(self, mock_openai_class):
        """Verify crew_needed=False when no issues."""
        mock_openai_class.return_value = MagicMock()
        llm = LLM(
            prompt="Test",
            endpoint="https://openai.example.com",
            modelid="gpt-4",
            api_key="test-key"
        )
        
        decision_results = {
            "pole_on_ground": False,
            "pole_broken_or_snapped": False,
            "did_vehicle_hit_pole": False,
            "wire_on_vehicle": False,
            "make_safe_team_requested": False,
            "911_call": False,
            "intersection_blocked": False,
            "multiple_damage_points": False
        }
        
        response_json = llm.convert_decision_to_json_response(decision_results)
        response_data = json.loads(response_json)
        
        assert response_data["pred_crew_needed"] is False
    
    @patch('early_crew_dispatch.inference.llm.OpenAI')
    def test_convert_decision_to_json_with_explanation(self, mock_openai_class):
        """Verify custom explanation is preserved."""
        mock_openai_class.return_value = MagicMock()
        llm = LLM(
            prompt="Test",
            endpoint="https://openai.example.com",
            modelid="gpt-4",
            api_key="test-key"
        )
        
        decision_results = {
            "pole_on_ground": True,
            "pole_broken_or_snapped": False,
            "did_vehicle_hit_pole": False,
            "wire_on_vehicle": False,
            "make_safe_team_requested": False,
            "911_call": False,
            "intersection_blocked": False,
            "multiple_damage_points": False
        }
        
        custom_explanation = "Critical pole situation"
        response_json = llm.convert_decision_to_json_response(decision_results, explanation=custom_explanation)
        response_data = json.loads(response_json)
        
        assert response_data["pred_crew_explanation"] == custom_explanation


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
