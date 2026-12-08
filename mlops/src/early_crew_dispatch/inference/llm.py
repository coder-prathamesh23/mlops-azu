import concurrent.futures
import threading
import random
import json
import urllib.request
import urllib.error
import os

import pandas as pd

import openai
# from openai import AzureOpenAI
from openai import OpenAI

import logging
logger = logging.getLogger(__name__)

NO_COMMENT = "No comment"
CONTEXT_PLACEHOLDER = "[[context]]"
NO_OUTPUT_TOKEN_COUNT_LOGGING = "do_not_log_output_tokens"


FOUNDRY_ENDPOINT_NAME = "FOUNDRY-ENDPOINT"
FOUNDRY_MODEL_DEPLOYMENT_NAME = "FOUNDRY-DEPLOYMENT-NAME"
FOUNDRY_API_KEY = "FOUNDRY-API-KEY"

# Decision-1.1 configuration
DECISION_PROBABILITY_THRESHOLD = 0.5


class DecisionAPIClient:
    """
    Custom HTTP client for Microsoft Decision-1.1 API.
    
    Decision-1.1 is NOT OpenAI-compatible. It uses a different API structure:
    - Endpoint: /providers/microsoft/v1/systemone
    - Request format: {model, state, questions}
    - Response format: {model, answers, usage}
    - Answer types include 'noul' (probability 0-1), 'choice', 'score'
    
    Uses Bearer token authentication via Microsoft Entra ID (recommended by Microsoft).
    This client handles the custom HTTP communication and response parsing.
    """
    
    def __init__(self, endpoint: str, model: str, access_token: str, timeout: int = 30):
        """
        Initialize Decision API client.
        
        Args:
            endpoint: Base endpoint URL (e.g., https://aif-central-dslz-westus3.services.ai.azure.com)
            model: Model deployment name (e.g., "Microsoft-Decision-1.1")
            access_token: Bearer token for authentication (from Azure Identity)
            timeout: Request timeout in seconds
        """
        self.endpoint = endpoint.rstrip('/')
        self.model = model
        self.access_token = access_token
        self.timeout = timeout
        
        # Construct full API URL
        self.api_url = f"{self.endpoint}/providers/microsoft/v1/systemone"
    
    def _build_questions_dict(self) -> dict:
        """
        Build the structured questions dict for Decision-1.1.
        
        Returns:
            Dictionary of questions with type specifications
        """
        return {
            "pole_on_ground": {
                "type": "noul",
                "instructions": "Is a pole on the ground (not leaning or unstable, but actually on the ground)?"
            },
            "pole_broken_or_snapped": {
                "type": "noul",
                "instructions": "Is there a broken or snapped pole?"
            },
            "did_vehicle_hit_pole": {
                "type": "noul",
                "instructions": "Did a vehicle hit a pole?"
            },
            "wire_on_vehicle": {
                "type": "noul",
                "instructions": "Is there a wire on a vehicle?"
            },
            "make_safe_team_requested": {
                "type": "noul",
                "instructions": "Is a 'make safe team' or emergency safety team requested?"
            },
            "911_call": {
                "type": "noul",
                "instructions": "Did this call originate from 911?"
            },
            "intersection_blocked": {
                "type": "noul",
                "instructions": "Is a road, street or intersection blocked? This must be by a heavy object, such as a tree or pole."
            },
            "multiple_damage_points": {
                "type": "noul",
                "instructions": "Are there multiple damage points?"
            },
            "outage": {
                "type": "noul",
                "instructions": "Is there an outage?"
            },
            "pred_crew_needed": {
                "type": "noul",
                "instructions": "Determine whether a situation is severe enough to require a foreign crew to be dispatched. In most cases, the answer will be False -- PSE can send out a single serviceman to fix the issue. Foreign crews are only required when the work is significant enough for several individuals, or the materials required are too much for a single worker. In other words, be very conservative with answering True, as the crews are a very limited resource. *Non Outages do NOT need a crew!* IMPORTANT NOTES: Any secondary issues usually do not need crews, unless there is a broken pole or damaged transformer. Burning odors also do not need crews as they are usually handled by PSE workers. Any 911 call with road blocked typically means a crew is needed. If a transformer \"blows\", that does not mean a crew is needed. Do not call for a crew unless there is clearly a damaged transformer."
            }
        }
    
    def _build_request_body(self, incident_comment: str) -> dict:
        """
        Build request body for Decision-1.1 API.
        
        Args:
            incident_comment: The incident description/comment to analyze
            
        Returns:
            Dictionary formatted for Decision API
        """
        return {
            "model": self.model,
            "state": incident_comment,
            "questions": self._build_questions_dict()
        }
    
    def _convert_probability_to_boolean(self, probability: float) -> bool:
        """
        Convert Decision-1.1 probability (0-1) to boolean using threshold.
        
        Args:
            probability: Probability value from Decision API (0.0 to 1.0)
            
        Returns:
            True if probability >= DECISION_PROBABILITY_THRESHOLD, False otherwise
        """
        return probability >= DECISION_PROBABILITY_THRESHOLD
    
    def _parse_response(self, response_text: str) -> dict:
        """
        Parse Decision-1.1 API response and convert to expected format.
        
        Args:
            response_text: Raw JSON response from Decision API
            
        Returns:
            Dictionary with parsed answers converted to boolean values
            
        Raises:
            ValueError: If response format is invalid
        """
        try:
            response_data = json.loads(response_text)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in Decision API response: {response_text}")
            raise ValueError(f"Decision API returned invalid JSON: {e}")
        
        if "answers" not in response_data:
            logger.error(f"Decision API response missing 'answers' field: {response_data}")
            raise ValueError("Decision API response missing 'answers' field")
        
        # Parse the answers object and convert probabilities to booleans
        parsed_answers = {}
        answers = response_data["answers"]
        
        for question_key, answer_data in answers.items():
            if isinstance(answer_data, dict) and "noul" in answer_data:
                # Convert probability to boolean using threshold
                probability = float(answer_data["noul"])
                parsed_answers[question_key] = self._convert_probability_to_boolean(probability)
                logger.debug(f"{question_key}: {probability:.2f} → {parsed_answers[question_key]}")
            else:
                logger.warning(f"Unexpected answer format for {question_key}: {answer_data}")
                parsed_answers[question_key] = False
        
        return parsed_answers
    
    def call_decision_api(self, incident_comment: str) -> dict:
        """
        Call Decision-1.1 API with incident comment.
        
        Args:
            incident_comment: The incident description to analyze
            
        Returns:
            Dictionary with boolean values for each decision question
            
        Raises:
            ValueError: If API call fails or response is invalid
            urllib.error.URLError: If network request fails
        """
        # Build request
        request_body = self._build_request_body(incident_comment)
        request_json = json.dumps(request_body).encode('utf-8')
        
        # Create request with Bearer token authentication
        req = urllib.request.Request(
            self.api_url,
            data=request_json,
            headers={
                "Authorization": f"Bearer {self.access_token}",
                "Content-Type": "application/json",
                "Accept": "application/json"
            }
        )
        
        try:
            logger.debug(f"Calling Decision API: {self.api_url}")
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                response_text = response.read().decode('utf-8')
                logger.debug(f"Decision API response status: {response.status}")
                
                # Parse and convert response
                parsed_answers = self._parse_response(response_text)
                return parsed_answers
        
        except urllib.error.HTTPError as e:
            error_body = e.read().decode('utf-8') if e.fp else "No response body"
            logger.error(f"Decision API HTTP Error {e.code}: {error_body}")
            
            if e.code == 401:
                raise ValueError("Decision API authentication failed (401). Check Bearer token.")
            elif e.code == 403:
                raise ValueError("Decision API access forbidden (403). Check permissions or use private endpoint.")
            else:
                raise ValueError(f"Decision API returned HTTP {e.code}: {error_body}")
        
        except urllib.error.URLError as e:
            logger.error(f"Decision API network error: {e.reason}")
            raise ValueError(f"Could not reach Decision API: {e.reason}")
        
        except Exception as e:
            logger.error(f"Unexpected error calling Decision API: {e}")
            raise ValueError(f"Decision API call failed: {e}")


# No comment edge case result
NO_COMMENT_RESULT = {
    "pred_crew_needed": False,
    "pred_crew_explanation": "No usable incident comment was provided.",
    "llm": {
        "pole_on_ground": False,
        "pole_broken_or_snapped": False,
        "did_vehicle_hit_pole": False,
        "wire_on_vehicle": False,
        "make_safe_team_requested": False,
        "911_call": False,
        "intersection_blocked": False,
        "multiple_damage_points": False,
        "outage": False,
    },
}


# Defining the JSON output
JSON_OUTPUT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "llm_incident_report_summary",
        "schema": {
            "type": "object",
            "properties": {
                "pred_crew_needed": {"type": "boolean"},
                "llm": {
                    "type": "object",
                    "properties": {
                        "pole_on_ground":           {"type": "boolean"},
                        "pole_broken_or_snapped":   {"type": "boolean"},
                        "did_vehicle_hit_pole":     {"type": "boolean"},
                        "wire_on_vehicle":          {"type": "boolean"},
                        "make_safe_team_requested": {"type": "boolean"},
                        "911_call":                 {"type": "boolean"},
                        "intersection_blocked":     {"type": "boolean"},
                        "multiple_damage_points":   {"type": "boolean"},
                        "outage":                   {"type": "boolean"}
                    },
                    "required": [
                        "pole_on_ground", "pole_broken_or_snapped", "did_vehicle_hit_pole", "wire_on_vehicle", 
                        "make_safe_team_requested", "911_call", "intersection_blocked", "multiple_damage_points", "outage"],
                    "additionalProperties": False
                },
                "pred_crew_explanation": {"type": "string"}
            },
            "required": ["pred_crew_needed", "pred_crew_explanation", "llm"],
            "additionalProperties": False
        },
        "strict": True
    }
}


class LLM:
    def __init__(
        self, 
        prompt: str, 
        endpoint: str, 
        modelid: str, 
        api_key: str, 
        chunk_size: int = 100, 
        max_requests = 10, 
        openai_retries = 7,
        temperature: float = 0.0, 
        max_completion_tokens: int = 300, 
        top_p: float = 1.0, 
        output_token_count_log_path: str = NO_OUTPUT_TOKEN_COUNT_LOGGING,
        decision_mode: bool = True,
        decision_endpoint: str = None,
        decision_model: str = "Microsoft-Decision-1.1",
        decision_access_token: str = None
    ):
        """
        Constructor for the LLM class.
        
        Supports two modes:
        - OpenAI mode (decision_mode=False): Uses standard OpenAI API
        - Decision mode (decision_mode=True): Uses Microsoft Decision-1.1 API with Bearer token auth
        
        When decision_mode=True, Decision-specific parameters must be provided. The access token
        should be obtained from Azure Identity (DefaultAzureCredential).
        
        Args:
            prompt: Prompt template for OpenAI mode (not used in Decision mode)
            endpoint: OpenAI endpoint (not used in Decision mode)
            modelid: OpenAI model ID (not used in Decision mode)
            api_key: OpenAI API key (not used in Decision mode)
            chunk_size: Batch size for multithreading
            max_requests: Max retry attempts
            openai_retries: OpenAI client retry attempts
            temperature: OpenAI temperature parameter
            max_completion_tokens: OpenAI max tokens
            top_p: OpenAI top_p parameter
            output_token_count_log_path: Optional path to log output tokens
            decision_mode: If True, use Decision-1.1 instead of OpenAI
            decision_endpoint: Decision-1.1 Foundry endpoint (required if decision_mode=True)
            decision_model: Decision-1.1 model deployment name (default: "Microsoft-Decision-1.1")
            decision_access_token: Bearer token from Azure Identity (required if decision_mode=True)
        """
        self.decision_mode = decision_mode
        self.chunk_size = chunk_size
        self.max_requests = max_requests
        self.openai_retries = openai_retries
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens
        self.top_p = top_p
        self.output_token_count_log_path = output_token_count_log_path
        self.thread_lock = threading.Lock()
        self.results = pd.DataFrame()
        
        # Clear output token path if a file path was passed in
        if self.output_token_count_log_path != NO_OUTPUT_TOKEN_COUNT_LOGGING:
            self.output_token_counts = []
            logger.info(f"Storing output token counts from LLM responses to {self.output_token_count_log_path}")

        # Initialize based on mode
        if decision_mode:
            # Decision-1.1 mode with Bearer token authentication
            logger.info("Initializing LLM in Decision-1.1 mode")
            self.prompt = None
            self.endpoint = None
            self.modelid = None
            self.api_key = None
            self.client = None
            
            # Validate required parameters
            if not decision_endpoint:
                raise ValueError("decision_endpoint is required when decision_mode=True")
            if not decision_access_token:
                raise ValueError("decision_access_token is required when decision_mode=True. Use Azure Identity to get a Bearer token.")
            
            # Initialize Decision client with Bearer token
            self.decision_client = DecisionAPIClient(
                endpoint=decision_endpoint,
                model=decision_model,
                access_token=decision_access_token
            )
        else:
            # OpenAI mode (default)
            logger.info("Initializing LLM in OpenAI mode")
            self.prompt = prompt
            self.endpoint = endpoint
            self.modelid = modelid
            self.api_key = api_key
            self.decision_client = None
            
            if not api_key:
                raise ValueError("API key is missing or empty")
            if not endpoint:
                raise ValueError("Endpoint is missing")

            self.client = OpenAI(
                api_key=api_key,
                base_url=endpoint,
                max_retries=self.openai_retries
            )

    def _get_openai_response(self, context: str) -> str:
        """
        Query OpenAI API for incident analysis.
        
        Args:
            context: Incident comment/description
            
        Returns:
            JSON string with incident analysis results
            
        Raises:
            Exception: If OpenAI API call fails
        """
        # Reformat to add the context
        model_prompt = self.prompt.replace(CONTEXT_PLACEHOLDER, context)

        # Get the model response and format to plain text
        try:
            completion = self.client.chat.completions.create(
                model=self.modelid,
                messages=[
                    {
                        "role": "user",
                        "content": model_prompt,
                    }
                ],
                temperature=self.temperature,
                max_completion_tokens=self.max_completion_tokens,
                top_p=self.top_p,
                response_format=JSON_OUTPUT_FORMAT
            )
        
        except Exception as e:
            logger.info("LLM Call Failed.")
            logger.info(f"ENDPOINT: {self.endpoint}")
            logger.info(f"MODEL ID: {self.modelid}")
            logger.error(f"ERROR: {e}")
            raise

        # If storing the output token counts, append them to the exist list
        if self.output_token_count_log_path != NO_OUTPUT_TOKEN_COUNT_LOGGING:
            output_tokens = completion.usage.completion_tokens
            with self.thread_lock:
                self.output_token_counts.append(output_tokens)
        
        return completion.choices[0].message.content

    def _get_decision_response(self, context: str) -> str:
        """
        Query Decision-1.1 API for incident analysis.
        
        Args:
            context: Incident comment/description
            
        Returns:
            JSON string with incident analysis results
            
        Raises:
            ValueError: If Decision API call fails or response is invalid
        """
        try:
            # Call Decision API
            decision_results = self.decision_client.call_decision_api(context)
            
            # Convert to JSON response format
            json_response = self.convert_decision_to_json_response(
                decision_results,
                explanation=""
            )
            
            logger.debug(f"Decision API analysis complete: crew_needed={decision_results}")
            return json_response
            
        except ValueError as e:
            logger.error(f"Decision API error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in Decision API call: {e}")
            raise ValueError(f"Decision API call failed: {e}")

    def get_llm_response_content(self, context: str) -> str:
        """
        Query the LLM for incident analysis (routes to Decision or OpenAI based on mode).
        
        Args:
            context: Incident comment/description
            
        Returns:
            JSON string with incident analysis results
            
        Raises:
            Exception: If API call fails
        """
        if self.decision_mode:
            return self._get_decision_response(context)
        else:
            return self._get_openai_response(context)

    def convert_decision_to_json_response(self, decision_results: dict, explanation: str = "") -> str:
        """
        Convert Decision-1.1 API results to JSON format matching the expected LLM output.
        
        Args:
            decision_results: Dictionary from DecisionAPIClient with boolean values
            explanation: Optional explanation for why crew is/isn't needed
            
        Returns:
            JSON string in the format expected by populate_results()
            
        Note:
            Uses pred_crew_needed directly from Decision API (the model's reasoning).
            Falls back to False if pred_crew_needed not in results.
        """
        # Use Decision API's crew decision directly (the model's reasoning)
        crew_needed = decision_results.get("pred_crew_needed", False)
        
        response_dict = {
            "pred_crew_needed": crew_needed,
            "pred_crew_explanation": explanation or ("Crew needed due to incident severity" if crew_needed else "Single serviceman sufficient"),
            "llm": {
                "pole_on_ground": decision_results.get("pole_on_ground", False),
                "pole_broken_or_snapped": decision_results.get("pole_broken_or_snapped", False),
                "did_vehicle_hit_pole": decision_results.get("did_vehicle_hit_pole", False),
                "wire_on_vehicle": decision_results.get("wire_on_vehicle", False),
                "make_safe_team_requested": decision_results.get("make_safe_team_requested", False),
                "911_call": decision_results.get("911_call", False),
                "intersection_blocked": decision_results.get("intersection_blocked", False),
                "multiple_damage_points": decision_results.get("multiple_damage_points", False),
                "outage": decision_results.get("outage", False),
            }
        }
        
        return json.dumps(response_dict)

    def prompt_llm(self, text_col: pd.Series, index: int = 0) -> str:
        """
        Description: Takes in a DataFrame, extracts a text value, and makes a call to an LLM.
        """
        assert isinstance(text_col, pd.Series), "Error: not right datatype"

        text = str(text_col.iloc[index]).lstrip()

        # retries for exponential retries
        retries = 0

        # Quickly take care of useless cases
        if not text or text == "nan" or text == "":
            return NO_COMMENT
        else:
            while retries < self.max_requests:
                try:
                    llm_p = self.get_llm_response_content(context=text)
                    return llm_p
                except openai.RateLimitError as e:

                    # Try the request again if the maximum number of retries has not been hit
                    # Using a maximum retry count prevents infinite loops
                    retries += 1
                    if retries < self.max_requests:
                        logger.info(f"OpenAI retry limit hit, but total retry limit not yet reached. Resubmitting request ({self.max_requests - retries} attempts remaining).")
                    else:
                        error_text = f"Maximum number of retries reached! {self.max_requests} requests were tried, with {self.openai_retries} attempts per request"
                        logger.error(error_text)
                        raise ValueError(error_text)

                except Exception as e:
                    logger.error("ERROR:", e)
                    raise

    def multi_thread(
        self, function, series: pd.Series, chunk_size: int, start_index: int = 0
    ):
        """
        Description: Multithreads the prompt_llm function.
        """
        # Define the argument
        end_index = start_index + chunk_size
        if end_index > len(series):  # set limit on function
            end_index = len(series)

        args = range(start_index, end_index)

        # Create a ThreadPoolExecutor
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Submit the function with different arguments to the executor
            futures = [executor.submit(function, series, index=arg) for arg in list(args)]

            # Get the results
            results = [(i + start_index, j.result()) for i, j in enumerate(futures)]

        return results


    def populate_results(self, results: list):

        """
        Populate the result DataFrame and normalize the LLM JSON output.
        Empty comments are assigned a complete default response so that
        all expected LLM feature columns exist, even when an entire batch
        contains no usable comments.
        """

        import copy
        import json
        llm_extract = []

        for response in results:
            # Empty-comment response
            if response == NO_COMMENT:
                data = copy.deepcopy(NO_COMMENT_RESULT)
            # Support a dictionary if prompt_llm is changed later to
            # return parsed structured output directly.
            elif isinstance(response, dict):
                data = response

            # Normal LLM response
            else:
                try:
                    data = json.loads(response)
                except json.JSONDecodeError as original_error:
                    # Retain the existing recovery attempt for responses
                    # truncated near the end of the explanation.
                    try:
                        fixed_response = response + "\"}"
                        data = json.loads(fixed_response)
                        logger.warning(
                            "Fixed incomplete JSON response. The explanation "
                            "may have been truncated because the completion-token "
                            "limit is %s. Original error: %s",
                            self.max_completion_tokens,
                            original_error,
                        )
                    except json.JSONDecodeError as final_error:
                        logger.error(
                            "The LLM response contains incomplete or invalid JSON. "
                            "Response: %r",
                            response,
                            exc_info=True,
                        )

                        raise ValueError(
                            "The LLM response is incomplete or invalid. "
                            "Consider increasing max_completion_tokens."
                        ) from final_error
            llm_extract.append(data)
        normalized_results = pd.json_normalize(llm_extract)

        expected_llm_columns = [
            "pred_crew_needed",
            "pred_crew_explanation",
            "llm.pole_on_ground",
            "llm.pole_broken_or_snapped",
            "llm.did_vehicle_hit_pole",
            "llm.wire_on_vehicle",
            "llm.make_safe_team_requested",
            "llm.911_call",
            "llm.intersection_blocked",
            "llm.multiple_damage_points",
        ]

        missing_columns = [
            column
            for column in expected_llm_columns
            if column not in normalized_results.columns
        ]

        if missing_columns:
            raise ValueError(
                "Normalized LLM results are missing expected columns: "
                f"{missing_columns}. Returned columns: "
                f"{normalized_results.columns.tolist()}"
            )

        return (
            pd.concat(
                [
                    self.results.reset_index(),
                    normalized_results.reset_index(drop=True),
                ],
                axis=1,
            )
            .set_index("incidentuid")
        )


    def retrieve(self):
        """
        Description: Retrieves an existing set of results from the LLM
        TODO: this is not yet setup, and is a placeholder if functionality is desired later.
        """
        return []

    def analysis(self, call_comments: pd.Series, new: bool = True) -> pd.Series:
        """
        Description: Performs primary LLM analysis using a given system prompt.
        Returns a thorough dataset with extracted features from the comments.
        """
        if not new:
            return self.retrieve()  # TODO does nothing right now
        else:
            call_comments = call_comments.fillna("")  # Remove float types

            # Reset the output tokens
            if self.output_token_count_log_path != NO_OUTPUT_TOKEN_COUNT_LOGGING:
                self.output_token_counts = []  

            answers = []
            start = 0
            stop = len(call_comments)
            for idx in range(start, stop, self.chunk_size):
                if idx % self.chunk_size == 0 and idx != 0:
                    logger.info(f"Analyzed {idx} comments")
                answers.extend(
                    self.multi_thread(
                        function=self.prompt_llm, 
                        series=call_comments, 
                        chunk_size=self.chunk_size, 
                        start_index=idx)
                )                

            logger.info(f"Finished! Analyzed {str(stop)} comments")
            self.results = pd.DataFrame() # reset
            self.results["call_comments"] = call_comments
            llm_results = [a[1] for a in answers]
            self.results["llm_json"] = llm_results
            self.results = self.populate_results(llm_results)

            # Save the output tokens if requested
            if self.output_token_count_log_path != NO_OUTPUT_TOKEN_COUNT_LOGGING:
                pd.DataFrame(self.output_token_counts, columns=["output_tokens"]).to_csv(self.output_token_count_log_path, index=False)
                logger.info(f"Saved output token counts to {self.output_token_count_log_path}")

            return self.results
