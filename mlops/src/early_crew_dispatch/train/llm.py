"""
llm.py

Description:
    Provides functionality for interacting with a hosted LLM endpoint
    to analyze outage incident comments and generate structured features.
    The module supports parallel processing, retry handling, JSON schema
    validation, token usage tracking, and transformation of LLM responses
    into tabular datasets for downstream machine learning workflows.
"""

# =========================================================
# Import necessary libraries
# =========================================================
import json
import re
import concurrent.futures
import threading
import random
import pandas as pd
import logging
import openai
from openai import OpenAI

# =========================================================
# Setting up logger
# =========================================================
logger = logging.getLogger(__name__)

NO_COMMENT = "No comment"
CONTEXT_PLACEHOLDER = "[[context]]"
NO_OUTPUT_TOKEN_COUNT_LOGGING = "do_not_log_output_tokens"

FOUNDRY_ENDPOINT_NAME = "FOUNDRY-ENDPOINT" # Base URL for the OpenAI / Azure OpenAI endpoint
FOUNDRY_MODEL_DEPLOYMENT_NAME = "FOUNDRY-DEPLOYMENT-NAME" # Model deployment identifier
FOUNDRY_API_KEY = "FOUNDRY-API-KEY" # API key used for authentication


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
                        "multiple_damage_points":   {"type": "boolean"}
                    },
                    "required": [
                        "pole_on_ground", "pole_broken_or_snapped", "did_vehicle_hit_pole", "wire_on_vehicle", 
                        "make_safe_team_requested", "911_call", "intersection_blocked", "multiple_damage_points"],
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
        self, prompt: str, endpoint: str, modelid: str, api_key: str, chunk_size: int = 100, max_requests = 10, openai_retries = 7,
        temperature: float = 0.0, max_completion_tokens: int = 300, top_p: float = 1.0, output_token_count_log_path: str = NO_OUTPUT_TOKEN_COUNT_LOGGING
        ):
        
        """
        Description:
            Initializes an LLM client and configures parameters used for
            processing incident comments. Supports configurable retry policies,
            token tracking, and response generation settings.

        Input:
            prompt (str):
                Prompt template used to guide the LLM response.

            endpoint (str):
                Base URL of the LLM endpoint.

            modelid (str):
                Identifier of the deployed model to query.

            api_key (str):
                API key used for authentication.

            chunk_size (int):
                Number of records processed in a batch.

            max_requests (int):
                Maximum number of request resubmissions after rate-limit
                failures.

            openai_retries (int):
                Number of retry attempts performed by the OpenAI client for
                a single request.

            temperature (float):
                Sampling temperature used for response generation.

            max_completion_tokens (int):
                Maximum number of tokens allowed in generated responses.

            top_p (float):
                Nucleus sampling parameter used during generation.

            output_token_count_log_path (str):
                File path used to store completion token counts. If disabled,
                token usage is not recorded.

        Output:
            None.
            Initializes the LLM client and associated runtime state.
        """
        self.endpoint= endpoint
        self.prompt = prompt
        self.modelid = modelid
        self.chunk_size = chunk_size
        self.max_requests = max_requests
        self.openai_retries = openai_retries
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens
        self.top_p = top_p
        self.output_token_count_log_path = output_token_count_log_path
        self.api_key = api_key

        # Clear output token path if a file path was passed in
        if self.output_token_count_log_path != NO_OUTPUT_TOKEN_COUNT_LOGGING:
            self.output_token_counts = []
            logger.info(f"Storing output token counts from LLM responses to {self.output_token_count_log_path}")

        if not api_key:
            raise ValueError("API key is missing or empty")

        if not endpoint:
            raise ValueError("Endpoint is missing")

        self.client = OpenAI(
            api_key=api_key,
            base_url=endpoint,
            max_retries=self.openai_retries
        )

        self.thread_lock = threading.Lock()  # Currently only used with output token logging, but may be useful elsewhere

        self.results = pd.DataFrame()

    def get_llm_response_content(self, context:str):
        """
        Description:
            Submits a prompt and incident context to the configured LLM and
            retrieves the generated JSON response.

        Input:
            context (str):
                Incident comment or text context to be analyzed by the LLM.

        Output:
            str:
                JSON-formatted response returned by the LLM.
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
            # logger.info(f"KEY PRESENT: {self.api_key}")
            # logger.error(f"LLM call failed | endpoint={self.client.azure_endpoint} model={self.modelid}")
            logger.error(f"ERROR: {e}")
            raise

        # input_tokens = completion.usage.prompt_tokens

        # If storing the output token counts, append them to the exist list
        if self.output_token_count_log_path != NO_OUTPUT_TOKEN_COUNT_LOGGING:
            output_tokens = completion.usage.completion_tokens
            with self.thread_lock:
                self.output_token_counts.append(output_tokens)
        return completion.choices[0].message.content

    def prompt_llm(self, text_col: pd.Series, index: int = 0) -> str:
        """
        Description:
            Extracts a text value from the specified position in a pandas
            Series and submits it to the LLM. Includes retry handling for
            rate limiting and transient request failures.

        Input:
            text_col (pd.Series):
                Series containing incident comments or textual input data.

            index (int):
                Position of the text entry to process.

        Output:
            str:
                JSON-formatted LLM response or a predefined value indicating
                that no comment was available for analysis.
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
        Description:
            Executes a supplied function concurrently across a subset of
            records using a thread pool, allowing multiple LLM requests to
            run in parallel.

        Input:
            function (callable):
                Function to execute for each record.

            series (pd.Series):
                Collection of text values to process.

            chunk_size (int):
                Number of records to process in the current batch.

            start_index (int):
                Starting index within the series.

        Output:
            list:
                List of tuples containing record indices and corresponding
                function results.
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
        Description:
            Parses, validates, and normalizes JSON responses returned by the
            LLM. Structured fields are extracted and merged into a pandas
            DataFrame suitable for downstream analysis and model training.

        Input:
            results (list):
                List of JSON response strings returned by the LLM.

        Output:
            pd.DataFrame:
                DataFrame containing normalized LLM-generated features and
                metadata indexed by incident identifier.
        """

        llm_extract = []
        for r in results:
            if r != NO_COMMENT:
                try:
                    data = json.loads(r)

                except json.JSONDecodeError as e:
                    # If all keys present, then the JSON is valid but incomplete, so close the explanation and JSON string and log this
                    try:
                        fixed_response = r + "\"}"
                        data = json.loads(fixed_response)
                        logger.warning(f"Fixed incomplete JSON response (token limit of {self.max_completion_tokens} was too low). Explanation may be cutoff.\nFull JSONDecodeError text:\n{e}")
                    
                    # TODO could implement additional logic for handling incomplete boolean data
                    except json.JSONDecodeError as e:
                        error_text = f"The JSON response is incomplete and missing fields. Please raise the 'max_compmletions_tokens' variable.\nResponse: {r}:\nFull JSONDecodeError text:\n{e}"
                        logger.error(error_text)
                        raise Exception(error_text)
                        
                except Exception as e:
                    logger.error(e)
                    raise
            else:
                data = r
            llm_extract.append(data)
        
        return pd.concat([
                    self.results.reset_index(),
                    pd.json_normalize(llm_extract)
                  ], axis=1
                 ).set_index("incidentuid")

    def retrieve(self):
        """
        Description:
            Placeholder method intended for retrieving previously generated
            LLM results from a persistent store. Currently not implemented.

        Input:
            None.

        Output:
            list:
                Empty list placeholder until retrieval functionality is
                implemented.
        """

        return []

    def analysis(self, call_comments: pd.Series, new: bool = True) -> pd.Series:
        """
        Description:
            Performs end-to-end LLM analysis on outage incident comments.
            Comments are processed in batches, submitted to the LLM,
            transformed into structured features, and stored in a results
            DataFrame.

        Input:
            call_comments (pd.Series):
                Collection of incident comments to analyze.

            new (bool):
                Indicates whether new LLM analysis should be performed.
                If False, existing results are retrieved through the
                retrieve() method.

        Output:
            pd.DataFrame:
                Dataset containing structured LLM-generated features,
                predictions, explanations, and associated metadata.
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
