"""
register.py

Description:
    Registers a trained MLflow model in an Azure ML Registry and records
    registration results for downstream pipeline components. The script
    authenticates to Azure, creates or updates a model asset in the
    configured registry, and writes registration metadata to an output file.
"""

# =========================================================
# Import necessary libraries
# =========================================================

import json
import argparse
import os
import logging
from azure.ai.ml import MLClient  
from azure.ai.ml.entities import Model
from azure.ai.ml.constants import AssetTypes
from azure.identity import DefaultAzureCredential

from azure.keyvault.secrets import SecretClient
from azureml.core import Workspace, Run
from azure.identity import ClientSecretCredential

# =========================================================
# Setup and initialize Logger
# =========================================================
logger = logging.getLogger(__name__)


def parse_args():
    """
    Description:
        Parses command-line arguments required for model registration,
        including model location, output paths, and the target model name.

    Input:
        None.
        Values are supplied through command-line parameters.

    Output:
        argparse.Namespace:
            Namespace containing all parsed registration parameters.
    """

    parser = argparse.ArgumentParser(
        description="Register model in Azure ML registry"
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--evaluation_output")
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--registered_model_name", default="early_crew_dispatch_prediction_model")
    return parser.parse_args()

def get_credential():
    """
    Description:
        Creates an Azure ClientSecretCredential using credentials supplied
        through from vault. The credential is used to authenticate
        against Azure resources such as Azure ML Registry.

    Input:
        None.
        Required values are retrieved from vault:
            - AZURE_TENANT_ID
            - AZURE_CLIENT_ID
            - AZURE_CLIENT_SECRET

    Output:
        ClientSecretCredential:
            Authenticated Azure credential object used for service
            authentication.
    """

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
        print("Secret retrieved successfully!")
        return secret_value

    # Dynamically pull credentials
    AZ_TENANT_ID = get_vault_secret("DEV-SP2-TENANT-ID")
    AZ_CLIENT_ID = get_vault_secret("DEV-SP2-CLIENT-ID")
    AZ_CLIENT_SECRET = get_vault_secret("DEV-SP2-CLIENT-SECRET")


    return ClientSecretCredential(
        tenant_id=AZ_TENANT_ID,
        client_id=AZ_CLIENT_ID,
        client_secret=AZ_CLIENT_SECRET
    )
    


def register_model(args, credential):
    """
    Description:
        Registers an MLflow model in the configured Azure ML Registry.
        If a model with the same name already exists, Azure ML creates
        a new version under that model name.

    Input:
        args (argparse.Namespace):
            Parsed command-line arguments containing the model path and
            registered model name.

        credential (ClientSecretCredential):
            Authenticated Azure credential used to connect to the registry.

    Output:
        str:
            Version number assigned to the registered model in Azure ML.
    """

    reg_client = MLClient(
        credential=credential,
        registry_name="central-ml-registry"
    )

    model_entity = Model(
        name=args.registered_model_name,
        path=args.model_path,
        type=AssetTypes.MLFLOW_MODEL,
        description=f"Early Crew Dispatch Prediction Model. Run: {os.getenv('AZUREML_RUN_ID', 'local')}"
    )

    logger.info(f"Registering model: {args.registered_model_name}")

    reg_model = reg_client.models.create_or_update(model_entity)

    logger.info(f"Model registered successfully. Version: {reg_model.version}")
    return reg_model.version


def write_output(args, reg_version):
    """
    Description:
        Writes model registration results to a JSON output file. This file
        is consumed by downstream Azure ML pipeline steps and must be
        generated even if model registration fails.

    Input:
        args (argparse.Namespace):
            Parsed command-line arguments containing the output file path.

        reg_version (str):
            Registered model version returned by Azure ML. A value of
            "Failed" indicates that registration was unsuccessful.

    Output:
        None.
        Creates a JSON file containing registration status and model
        version information.
    """

    # REQUIRED for downstream pipeline steps
    with open(args.output_path, "w") as f:
        json.dump(
            {
                "status": "registered" if reg_version != "Failed" else "failed",
                "registry_version": reg_version
            }, f
        )

def main():
    """
    Description:
        Executes the end-to-end model registration workflow. This includes
        parsing input arguments, authenticating to Azure, registering the
        trained model in Azure ML Registry, handling registration failures,
        and generating output metadata for downstream pipeline components.

    Input:
        None.
        Configuration is supplied through command-line arguments and
        environment variables.

    Output:
        None.
        Model registration results are written to the configured output
        file and registration metadata is logged.
    """

    args = parse_args()

    credential = get_credential()
    reg_version = "Failed"

    try:
        reg_version = register_model(args, credential)
    except Exception:
        logger.exception("Model registration failed")

    write_output(args, reg_version)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO
    )
    main()
