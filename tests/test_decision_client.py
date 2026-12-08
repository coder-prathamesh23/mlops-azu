"""
Unit tests for DecisionAPIClient class.

Tests the Decision-1.1 API client with mocked responses.
No real API calls are made - all responses are mocked.
"""

import json
import pytest
from unittest.mock import patch, MagicMock, mock_open
import urllib.error

from llm import DecisionAPIClient, DECISION_PROBABILITY_THRESHOLD


class TestDecisionAPIClientInitialization:
    """Test DecisionAPIClient initialization."""
    
    def test_init_with_all_params(self):
        """Test initialization with all parameters."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key",
            model="Decision-1.1",
            timeout=60
        )
        
        assert client.endpoint == "https://test.example.com"
        assert client.api_key == "test-key"
        assert client.model == "Decision-1.1"
        assert client.timeout == 60
        assert client.api_url == "https://test.example.com/providers/microsoft/v1/systemone"
    
    def test_init_strips_trailing_slash(self):
        """Test that trailing slash is removed from endpoint."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com/",
            api_key="test-key"
        )
        
        assert client.endpoint == "https://test.example.com"
        assert client.api_url == "https://test.example.com/providers/microsoft/v1/systemone"
    
    def test_init_default_model(self):
        """Test that model defaults to Decision-1.1."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key"
        )
        
        assert client.model == "Decision-1.1"


class TestDecisionAPIClientQuestions:
    """Test question building functionality."""
    
    def test_build_questions_dict(self):
        """Test that questions dict has correct structure."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key"
        )
        
        questions = client._build_questions_dict()
        
        # Verify all expected questions are present
        expected_keys = {
            "pole_on_ground",
            "pole_broken_or_snapped",
            "did_vehicle_hit_pole",
            "wire_on_vehicle",
            "make_safe_team_requested",
            "911_call",
            "intersection_blocked",
            "multiple_damage_points",
        }
        
        assert set(questions.keys()) == expected_keys
        
        # Verify each question has correct structure
        for key, question in questions.items():
            assert question["type"] == "noul"
            assert "instructions" in question
            assert isinstance(question["instructions"], str)
    
    def test_build_request_body(self):
        """Test that request body is correctly formatted."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key",
            model="Decision-1.1"
        )
        
        request_body = client._build_request_body("Test incident comment")
        
        assert request_body["model"] == "Decision-1.1"
        assert request_body["state"] == "Test incident comment"
        assert "questions" in request_body
        assert len(request_body["questions"]) == 8


class TestProbabilityConversion:
    """Test probability to boolean conversion."""
    
    def test_convert_probability_above_threshold(self):
        """Test that probability above threshold converts to True."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key"
        )
        
        result = client._convert_probability_to_boolean(0.6)
        assert result is True
        
        result = client._convert_probability_to_boolean(0.99)
        assert result is True
    
    def test_convert_probability_below_threshold(self):
        """Test that probability below threshold converts to False."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key"
        )
        
        result = client._convert_probability_to_boolean(0.3)
        assert result is False
        
        result = client._convert_probability_to_boolean(0.1)
        assert result is False
    
    def test_convert_probability_at_threshold(self):
        """Test that probability exactly at threshold converts to True."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key"
        )
        
        # At threshold should be True
        result = client._convert_probability_to_boolean(DECISION_PROBABILITY_THRESHOLD)
        assert result is True


class TestResponseParsing:
    """Test API response parsing."""
    
    def test_parse_valid_response(self):
        """Test parsing a valid Decision API response."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key"
        )
        
        response_json = {
            "model": "Decision-1.1",
            "answers": {
                "pole_on_ground": {"type": "noul", "noul": 0.9},
                "pole_broken_or_snapped": {"type": "noul", "noul": 0.1},
                "did_vehicle_hit_pole": {"type": "noul", "noul": 0.3},
                "wire_on_vehicle": {"type": "noul", "noul": 0.7},
                "make_safe_team_requested": {"type": "noul", "noul": 0.2},
                "911_call": {"type": "noul", "noul": 0.8},
                "intersection_blocked": {"type": "noul", "noul": 0.4},
                "multiple_damage_points": {"type": "noul", "noul": 0.6},
            },
            "usage": {"prompt_tokens": 100, "completion_tokens": 50}
        }
        
        response_text = json.dumps(response_json)
        parsed = client._parse_response(response_text)
        
        # Verify conversion with 0.5 threshold
        assert parsed["pole_on_ground"] is True  # 0.9 >= 0.5
        assert parsed["pole_broken_or_snapped"] is False  # 0.1 < 0.5
        assert parsed["did_vehicle_hit_pole"] is False  # 0.3 < 0.5
        assert parsed["wire_on_vehicle"] is True  # 0.7 >= 0.5
        assert parsed["make_safe_team_requested"] is False  # 0.2 < 0.5
        assert parsed["911_call"] is True  # 0.8 >= 0.5
        assert parsed["intersection_blocked"] is False  # 0.4 < 0.5
        assert parsed["multiple_damage_points"] is True  # 0.6 >= 0.5
    
    def test_parse_invalid_json(self):
        """Test that invalid JSON raises ValueError."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key"
        )
        
        with pytest.raises(ValueError, match="Invalid JSON"):
            client._parse_response("not valid json {")
    
    def test_parse_missing_answers_field(self):
        """Test that response without 'answers' field raises ValueError."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key"
        )
        
        response_json = {
            "model": "Decision-1.1",
            "usage": {"prompt_tokens": 100}
        }
        
        with pytest.raises(ValueError, match="missing 'answers'"):
            client._parse_response(json.dumps(response_json))


class TestAPICall:
    """Test actual API call functionality with mocked HTTP."""
    
    @patch('urllib.request.urlopen')
    def test_call_decision_api_success(self, mock_urlopen):
        """Test successful API call with mocked response."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key-123"
        )
        
        # Mock successful response
        response_json = {
            "model": "Decision-1.1",
            "answers": {
                "pole_on_ground": {"type": "noul", "noul": 0.9},
                "pole_broken_or_snapped": {"type": "noul", "noul": 0.8},
                "did_vehicle_hit_pole": {"type": "noul", "noul": 0.1},
                "wire_on_vehicle": {"type": "noul", "noul": 0.7},
                "make_safe_team_requested": {"type": "noul", "noul": 0.2},
                "911_call": {"type": "noul", "noul": 0.9},
                "intersection_blocked": {"type": "noul", "noul": 0.3},
                "multiple_damage_points": {"type": "noul", "noul": 0.85},
            },
            "usage": {"prompt_tokens": 500, "completion_tokens": 100}
        }
        
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps(response_json).encode('utf-8')
        mock_response.status = 200
        mock_response.__enter__.return_value = mock_response
        mock_response.__exit__.return_value = False
        mock_urlopen.return_value = mock_response
        
        # Call API
        result = client.call_decision_api("Wire on ground at Main and 5th")
        
        # Verify result
        assert result["pole_on_ground"] is True
        assert result["pole_broken_or_snapped"] is True
        assert result["did_vehicle_hit_pole"] is False
        assert result["wire_on_vehicle"] is True
        assert result["make_safe_team_requested"] is False
        assert result["911_call"] is True
        assert result["intersection_blocked"] is False
        assert result["multiple_damage_points"] is True
        
        # Verify request was made correctly
        mock_urlopen.assert_called_once()
        call_args = mock_urlopen.call_args
        request = call_args[0][0]
        assert request.full_url == "https://test.example.com/providers/microsoft/v1/systemone"
        assert request.get_header("Api-key") == "test-key-123"
    
    @patch('urllib.request.urlopen')
    def test_call_decision_api_401_error(self, mock_urlopen):
        """Test handling of 401 authentication error."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="invalid-key"
        )
        
        # Mock 401 response
        mock_urlopen.side_effect = urllib.error.HTTPError(
            "https://test.example.com/api",
            401,
            "Unauthorized",
            {},
            None
        )
        
        with pytest.raises(ValueError, match="authentication failed"):
            client.call_decision_api("Test comment")
    
    @patch('urllib.request.urlopen')
    def test_call_decision_api_403_error(self, mock_urlopen):
        """Test handling of 403 permission error (private endpoint issue)."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="valid-key"
        )
        
        # Mock 403 response
        mock_urlopen.side_effect = urllib.error.HTTPError(
            "https://test.example.com/api",
            403,
            "Forbidden",
            {},
            None
        )
        
        with pytest.raises(ValueError, match="access forbidden|private endpoint"):
            client.call_decision_api("Test comment")
    
    @patch('urllib.request.urlopen')
    def test_call_decision_api_network_error(self, mock_urlopen):
        """Test handling of network connection errors."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key"
        )
        
        # Mock network error
        mock_urlopen.side_effect = urllib.error.URLError("Connection refused")
        
        with pytest.raises(ValueError, match="Could not reach"):
            client.call_decision_api("Test comment")


class TestEndToEnd:
    """End-to-end tests with mocked API responses."""
    
    @patch('urllib.request.urlopen')
    def test_full_incident_analysis_flow(self, mock_urlopen):
        """Test complete flow from incident comment to decision."""
        client = DecisionAPIClient(
            endpoint="https://test.example.com",
            api_key="test-key",
            model="Decision-1.1"
        )
        
        # Scenario: Pole on ground with wire on vehicle and multiple damage
        incident = "Pole on ground at Main and 5th. Wire on vehicle. Multiple damage points reported."
        
        response_json = {
            "model": "Decision-1.1",
            "answers": {
                "pole_on_ground": {"type": "noul", "noul": 0.95},
                "pole_broken_or_snapped": {"type": "noul", "noul": 0.3},
                "did_vehicle_hit_pole": {"type": "noul", "noul": 0.7},
                "wire_on_vehicle": {"type": "noul", "noul": 0.9},
                "make_safe_team_requested": {"type": "noul", "noul": 0.2},
                "911_call": {"type": "noul", "noul": 0.8},
                "intersection_blocked": {"type": "noul", "noul": 0.4},
                "multiple_damage_points": {"type": "noul", "noul": 0.92},
            },
            "usage": {"prompt_tokens": 300, "completion_tokens": 80}
        }
        
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps(response_json).encode('utf-8')
        mock_response.status = 200
        mock_response.__enter__.return_value = mock_response
        mock_response.__exit__.return_value = False
        mock_urlopen.return_value = mock_response
        
        # Call API
        result = client.call_decision_api(incident)
        
        # Verify all conditions that would indicate crew needed
        assert result["pole_on_ground"] is True
        assert result["wire_on_vehicle"] is True
        assert result["multiple_damage_points"] is True
        assert result["911_call"] is True
        # Conditions that wouldn't necessarily need crew
        assert result["pole_broken_or_snapped"] is False
        assert result["make_safe_team_requested"] is False
        assert result["intersection_blocked"] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
