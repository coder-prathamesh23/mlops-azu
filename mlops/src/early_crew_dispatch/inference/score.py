"""
score.py

Description:
    Executes batch inference using a deployed Azure ML Batch Endpoint.
    The script submits preprocessed inference data to the configured
    endpoint deployment, monitors execution, retrieves prediction
    output locations, and passes prediction artifacts to downstream
    pipeline components.
"""
# =========================================================
# Import necessary libraries
# =========================================================
import argparse
import logging
import os
import sys
import time
import json

from azure.ai.ml import MLClient
from azure.ai.ml import Input
from azureml.core import Workspace, Run
from azure.identity import ClientSecretCredential, DefaultAzureCredential

# =========================================================
# Setting up logger
# =========================================================
logger = logging.getLogger(__name__)

# =========================================================
# Azure ML environment configuration
# =========================================================

try:
    # Works when running remotely inside an Azure ML Pipeline
    run = Run.get_context(allow_offline=False)
    ws = run.experiment.workspace
except AttributeError:
    # Fallback: Works when running locally on your computer with a config.json
    ws = Workspace.from_config()


keyvault = ws.get_default_keyvault()

def get_vault_secret(secret_name):
    secret_value = keyvault.get_secret(name=secret_name)
    logger.info("Secret retrieved successfully!")
    return secret_value

# =========================================================
# Fetch values from Azure Key Vault
# =========================================================
current_sub_id = ws.subscription_id.strip().lower()
ENV_MAPPING = {
    "f956ebe7-509b-41be-8dc2-6310517151c1": "DEV-SP2",
    "6b92cf8c-b6d5-49b0-9e4e-955730029fb4": "QA-SP2",
    "f8c03143-1254-442a-b504-2aae5a9c3310": "PROD-SP2"
}
 
# Find the prefix, defaulting to DEV-SP2 if not matched
ENV_PREFIX = ENV_MAPPING.get(current_sub_id, "DEV-SP2")
AZ_TENANT_ID = get_vault_secret(f"{ENV_PREFIX}-TENANT-ID")
AZ_CLIENT_ID = get_vault_secret(f"{ENV_PREFIX}-CLIENT-ID")
AZ_CLIENT_SECRET = get_vault_secret(f"{ENV_PREFIX}-CLIENT-SECRET")

# =========================================================
# Dynamically map them to OS Environment Variables
# =========================================================
os.environ["AZ_TENANT_ID"] = AZ_TENANT_ID if AZ_TENANT_ID else ""
os.environ["AZ_CLIENT_ID"] = AZ_CLIENT_ID if AZ_CLIENT_ID else ""
os.environ["AZ_CLIENT_SECRET"]  = AZ_CLIENT_SECRET  if AZ_CLIENT_SECRET  else ""

# =========================================================
# Get from OS Environment Variables
# =========================================================
AZ_TENANT_ID = os.getenv("AZ_TENANT_ID")
AZ_CLIENT_ID = os.getenv("AZ_CLIENT_ID")
AZ_CLIENT_SECRET = os.getenv("AZ_CLIENT_SECRET")


def parse_args():
    """
    Description:
        Parses command-line arguments required for batch scoring.

    Input:
        None.
        Values are supplied through command-line parameters.

    Output:
        argparse.Namespace:
            Namespace containing the input dataset path and
            output artifact location.
    """

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_data",
        required=True,
        type=str,
        help="Input inference dataset"
    )

    parser.add_argument(
        "--subscription_id",
        required=True,
        help="Workspace Subscription Id"
    )

    parser.add_argument(
        "--resource_group",
        required=True,
        help="Resorce Group Name"
    )

    parser.add_argument(
        "--workspace_name",
        required=True,
        help="Workspace Name"
    )

    parser.add_argument(
        "--parameters",
        required=True,
        help="Model parameters"
    )
    
    parser.add_argument(
        "--output_data",
        required=True,
        type=str,
        help="Output Prediction Artifact"
    )

    parser.add_argument(
        "--skip_flag",
        required=True,
        type=str,
        help="Step skip flag"
    )

    return parser.parse_args()


def get_step_skip_flag(flag_dir_path, filename="status.txt", default=False):
    """
    Reads a step execution status flag from a file path.

    Returns True if the file contains 'true' (case-insensitive), 
    otherwise returns False or the specified default value.
    """
    file_path = os.path.join(flag_dir_path, filename)
    if not os.path.exists(file_path):
        return default
    with open(file_path, "r") as f:
        return f.read().strip().lower() == "true"



def main(args):
    """
    Description:
        Executes the end-to-end scoring workflow. This includes
        authenticating with Azure ML, invoking the configured
        batch endpoint deployment, monitoring execution,
        retrieving prediction outputs, and writing the
        prediction output location for downstream processing.

    Input:
        args (argparse.Namespace):
            Parsed command-line arguments containing the
            inference dataset path and output destination.

    Output:
        None.
        Writes the final prediction output URI to the
        specified output file location.
    """

    # Step skip flag
    skip_flag = get_step_skip_flag(args.skip_flag, default=False)
    if skip_flag:
        logger.info("Skip variable resolved to True! Running custom fallback path...")

        with open(os.path.join(args.output_data, "status.txt"), "w") as f:
            f.write("True")
            
        sys.exit(0)


    logger.info("=" * 80)
    logger.info("PIPELINE SCORE COMPONENT STARTED")
    logger.info("=" * 80)

    logger.info(
        f"Input data path: {args.input_data}"
    )

    logger.info(
        f"Output data path: {args.output_data}"
    )

    logger.info(
        f"Workspace: {args.workspace_name}"
    )

    # =========================================================
    # Create Azure ML client
    # =========================================================
    ml_client = MLClient(
        credential=ClientSecretCredential(
            tenant_id=AZ_TENANT_ID,
            client_id=AZ_CLIENT_ID,
            client_secret=AZ_CLIENT_SECRET
        ),
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace_name
    )

    # =========================================================
    # Submit batch inference request
    # =========================================================

    ENV_TO_SUFFIX = {"QA-SP2": "qa", "PROD-SP2": "prod"}
    env = ENV_TO_SUFFIX.get(ENV_PREFIX, "dev")

    parameters = json.loads(args.parameters)
    endpoint_name = f"{parameters.get('endpoint_name')}-{env}"

    logger.info(
        f"Invoking endpoint: {endpoint_name}"
    )
    input_file_path = os.path.join(args.input_data, "processed_inference_data.parquet")
    try:
        batch_job = ml_client.batch_endpoints.invoke(
            endpoint_name=endpoint_name,
            input=Input(
                path=input_file_path,
                type="uri_file"
            ),
            deployment_name=parameters.get('deployment_name'),
            output_path=args.output_data
        )
        logger.info(f"Batch job started: {batch_job.name}")
       
        import time
        while True:
            job_details = ml_client.jobs.get(batch_job.name)
            if job_details.status in ["Completed", "Failed", "Canceled"]:
                break
 
            logger.info(f"Job status: {job_details.status}. Waiting...")
            time.sleep(30)
 
        if job_details.status == "Completed":
            os.makedirs(args.output_data, exist_ok=True)

            ml_client.jobs.download(
                name=batch_job.name,
                download_path=args.output_data,
                output_name="score"
            )
 
            logger.info(f"Download complete. Checking directory: {os.listdir(args.output_data)}")
        else:
            raise RuntimeError(f"Batch job failed with status: {job_details.status}")
 
 
    except Exception as e:
        logger.error(f"Execution failed: {e}")
 


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO
    )

    args = parse_args()

    main(args)
