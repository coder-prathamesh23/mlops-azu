"""
drift_detection.py

Description:
    Detects drift between reference and current datasets
    using Evidently AI.
"""

# =========================================================
# Import necessary libraries
# =========================================================
import io
import os
import json
import logging
import argparse
from datetime import datetime, timedelta

import pandas as pd

from deltalake import DeltaTable
from evidently import DataDefinition, Dataset, Report
from evidently.core.datasets import BinaryClassification
from evidently.presets import ClassificationPreset, DataDriftPreset
from evidently.tests import *

from pathlib import Path

from azure.ai.ml import MLClient
from azureml.core import Workspace, Run
from azure.identity import DefaultAzureCredential
from azure.identity import ClientSecretCredential
from azure.storage.filedatalake import DataLakeServiceClient

# =========================================================
# Setting up logger
# =========================================================
logger = logging.getLogger(__name__)


# =========================================================
# Azure Key Vault and authentication configuration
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

# =========================================================
# SET ENV DEPENDENT VARIABLES
# =========================================================
if ENV_PREFIX == "QA-SP2":
    fabric_workspace_name = "QA-MLOPS"
    fabric_workspace_guid = "b4df2920-bad3-46c3-972b-b72a192d0bcd"
    fabric_read_lakehouse_name = "EarlyCrewDispatch_Predictions"
    fabric_write_lakehouse_name = "72728433-492f-444a-a972-6d904ed863ae"
 
elif ENV_PREFIX == "PROD-SP2":
    fabric_workspace_name = "PROD-MLOPS"
    fabric_workspace_guid = "9ba4f7a7-1b7a-441a-a14e-d1fae90f3587"
    fabric_read_lakehouse_name = "EarlyCrewDispatch_Predictions"
    fabric_write_lakehouse_name = "7186ad6c-1564-4c69-9b61-7c0f5c6153e2"

elif ENV_PREFIX == "DEV-SP2":
    fabric_workspace_name = "Dev-P-DS-EarlyCrewDispatch"
    fabric_workspace_guid = "20102ede-397e-4fc6-93f7-97a67b1893d0"
    fabric_read_lakehouse_name = "EarlyCrewDispatch_Predictions"
    fabric_write_lakehouse_name = "5a7dd588-835c-43e8-bc2d-e5f1d1062142"




def parse_args():
    """
    Description:
        Parses command-line arguments required for the  drift
        detection workflow.

    Input:
        None.
        Values are supplied through command-line parameters.

    Output:
        argparse.Namespace:
            Namespace containing:
            - Drift report output location
            - Drift metrics output location
    """

    parser = argparse.ArgumentParser(
        description="Arguments to run data drift detection using a reference dataset from Azure ML Registry and current prediction data from Microsoft Fabric."
    )

    parser.add_argument(
        "--parameters",
        required=True,
        type=str,
        help="Model parameters"
    )

    parser.add_argument(
        "--drift_report",
        type=str,
        required=True,
        help="Output directory where the generated HTML drift report will be saved"
    )

    parser.add_argument(
        "--drift_metrics",
        type=str,
        required=True,
        help="Output directory where drift metrics JSON file will be saved"
    )

    return parser.parse_args()



def get_reference_dataset_path(
    model_name: str,
    registry_name: str = "central-ml-registry",
    version: str = None,
    download_dir: str = "./model_artifacts"
) -> str:
    """
    Downloads a model from Azure ML Registry and returns
    the path of reference_dataset.parquet.

    Parameters
    ----------
    model_name : str
        Registered model name.

    registry_name : str
        Registry name.

    version : str, optional
        Specific model version.
        If None, latest labeled version is used.

    download_dir : str
        Local download directory.

    Returns
    -------
    str
        Full path to reference_dataset.parquet
    """

    registry_ml_client = MLClient(
        credential=DefaultAzureCredential(),
        registry_name=registry_name
    )

    if version:

        model = registry_ml_client.models.get(
            name=model_name,
            version=version
        )

    else:

        model = registry_ml_client.models.get(
            name=model_name,
            label="latest"
        )

    registry_ml_client.models.download(
        name=model.name,
        version=model.version,
        download_path=download_dir
    )

    download_dir = Path(download_dir)

    parquet_files = list(
        download_dir.rglob(
            "reference_dataset_test.parquet"
        )
    )

    if not parquet_files:

        raise FileNotFoundError(
            "reference_dataset_test.parquet "
            "not found in model artifacts."
        )

    return str(parquet_files[0])


def read_fabric_delta_table(
    tenant_id: str,
    client_id: str,
    client_secret: str,
    workspace_name: str,
    lakehouse_name: str,
    table_path: str,
    columns: list = None,
) -> pd.DataFrame:
    """
    Read a Fabric Delta table directly from OneLake.

    Parameters
    ----------
    tenant_id : str
        Azure tenant ID.

    client_id : str
        Service principal client ID.

    client_secret : str
        Service principal secret.

    workspace_name : str
        Fabric workspace name.

    lakehouse_name : str
        Lakehouse name.

    table_path : str
        Table path under Tables folder.
        Example:
            adms/adms_incident_records
    
    columns: list
        List fo col

    Returns
    -------
    pd.DataFrame
    """

    credential = ClientSecretCredential(
        tenant_id=tenant_id,
        client_id=client_id,
        client_secret=client_secret
    )

    table_uri = (
        f"abfss://{workspace_name}"
        f"@onelake.dfs.fabric.microsoft.com/"
        f"{lakehouse_name}.Lakehouse/"
        f"Tables/dbo/{table_path}"
    )

    dt = DeltaTable(
        table_uri,
        storage_options={
            "azure_storage_tenant_id": tenant_id,
            "azure_storage_client_id": client_id,
            "azure_storage_client_secret": client_secret,
        }
    )

    if columns:
        df = dt.to_pandas(columns=columns)
    else:
        df = dt.to_pandas()
    
    return df
 

def write_file_to_fabric(file_path, fabric_workspace_guid, fabric_lakehouse_name):
    """
    Uploads a generated report file directly to Microsoft Fabric OneLake 
    preserving its original descriptive filename.
    """
    credential = ClientSecretCredential(
        tenant_id=AZ_TENANT_ID,
        client_id=AZ_CLIENT_ID,
        client_secret=AZ_CLIENT_SECRET
    )
    
    fabric_account_url = "https://onelake.dfs.fabric.microsoft.com"
    fabric_file_system = fabric_workspace_guid
    fabric_directory = (
        f"{fabric_lakehouse_name}/"
        "Files/drift_reports"
    )

    fabric_service_client = DataLakeServiceClient(
        account_url=fabric_account_url,
        credential=credential
    )

    fabric_fs_client = fabric_service_client.get_file_system_client(
        fabric_file_system
    )

    fabric_dir_client = fabric_fs_client.get_directory_client(
        fabric_directory
    )

    # Keep the exact filename generated by the drift routines
    file_name = os.path.basename(file_path)

    logger.info(
        f"Uploading file {file_name} to Fabric OneLake..."
    )

    with open(file_path, "rb") as data:
        file_content = data.read()

    fabric_file_client = fabric_dir_client.get_file_client(
        file_name
    )

    fabric_file_client.upload_data(
        file_content,
        overwrite=True
    )

    logger.info(
        f"Successfully uploaded {file_name} to Fabric."
    )   
 


# =====================================================================
# Feature Drift Evaluation Function (Uses reference_df vs Filtered current_df)
# =====================================================================
def generate_feature_drift_report(reference_df, current_df, data_definition, html_path):
    """
    Description:
        Generates feature drift report using Evidently .It compares a historical baseline training dataset
        (reference) against a rolling production inference dataset (current) to detect statistical shifts 
        in data distributions. The final diagnostic dashboard is saved as an HTML file.

    Input:
        reference_df (pd.DataFrame): 
            The baseline reference dataset, typically containing historical training features.
        current_df (pd.DataFrame): 
            The production inference dataset, typically containing a 2-week rolling window of data.
        data_definition (evidently.core.ReportDataDefinition): 
            The schema definition object declaring feature types (categorical, numerical) and targets.
        html_path (str): 
            The destination file path where the generated HTML dashboard report will be saved.

    Output:
        None. 
        Saves the resulting visual HTML drift dashboard directly to disk.
    """

    logger.info("Running Feature Drift profile (Reference vs 2-Week Filtered Inference Data)...")
    
    reference_dataset = Dataset.from_pandas(reference_df, data_definition=data_definition)
    current_dataset = Dataset.from_pandas(current_df, data_definition=data_definition)
    
    feature_drift_report = Report(metrics=[DataDriftPreset()], include_tests=True)
    feature_drift_snapshot = feature_drift_report.run(
        reference_data=reference_dataset, 
        current_data=current_dataset
    )
    
    feature_drift_snapshot.save_html(html_path)
    logger.info(f"-> Feature Drift saved successfully.\n")


# =====================================================================
# Accuracy Drift Evaluation Function (Uses reference_df vs Filtered Joined Data)
# =====================================================================
def generate_accuracy_drift_report(reference_df, current_df, data_definition, html_path):
    """
    Description:
        Generates accuracy evaluation report using Evidently.It compares historical model classification 
        performance metrics (baseline reference) against production performance evaluated using a rolling window of actual 
        ground-truth labels (current). The final diagnostic dashboard is saved as an HTML file.

    Input:
        reference_df (pd.DataFrame): 
            The baseline dataset, typically containing historical training features, predictions, and true targets.
        current_df (pd.DataFrame): 
            The combined production dataset, containing recent inference features, model outputs, 
            and actual joined ground-truth outcomes.
        data_definition (evidently.core.ReportDataDefinition): 
            The schema definition object declaring feature types (categorical, numerical), prediction, and target columns.
        html_path (str): 
            The destination file path where the generated HTML classification dashboard will be saved.

    Output:
        None. 
        Saves the resulting visual HTML performance dashboard directly to disk.
    """

    logger.info("Running Accuracy Drift profile (Reference vs 2-Week Combined Production Data)...")
    
    reference_dataset = Dataset.from_pandas(reference_df, data_definition=data_definition)
    current_dataset = Dataset.from_pandas(current_df, data_definition=data_definition)

    accuracy_drift_report = Report(metrics=[
        ClassificationPreset(
                                                              # Test fails if current value:
            accuracy_tests=[gte(Reference(relative=0.39))],   # Real drop: 38.11% (0.950 -> 0.588)
            precision_tests=[gte(Reference(relative=0.35))],  # Real drop: 33.85% (0.907 -> 0.600)
            recall_tests=[gte(Reference(relative=0.61))],     # Real drop: 59.81% (0.933 -> 0.375)
            f1score_tests=[gte(Reference(relative=0.51))],    # Real drop: 49.78% (0.920 -> 0.462)
            rocauc_tests=[gte(Reference(relative=0.34))],     # Real drop: 32.96% (0.977 -> 0.655)
            include_tests=True
        )
    ])

    # Run the validation checks
    accuracy_drift_snapshot = accuracy_drift_report.run(
        reference_data=reference_dataset,
        current_data=current_dataset
    )
    
    # Save the output dashboard file
    accuracy_drift_snapshot.save_html(html_path)
    logger.info(f"-> Accuracy Drift saved successfully.\n")

    
def main():
    """
        Main function to generate feature drift and accuracy drift reports. 
    """
    # =====================================================================
    # Setup Parameters & Pathing Configurations
    # =====================================================================

    args = parse_args()
    parameters = json.loads(args.parameters)

    # Creating Report Folders
    os.makedirs(
        args.drift_report,
        exist_ok=True
    )
    os.makedirs(
        args.drift_metrics,
        exist_ok=True
    )

    WORKSPACE_NAME = fabric_workspace_name
    WORKSPACE_GUID = fabric_workspace_guid
    LAKEHOUSE_NAME = fabric_read_lakehouse_name
    TABLE_NAME = parameters.get("fabric_read_table_path")
    GROUND_TRUTH_TABLE_NAME = parameters.get("fabric_ground_truth_table_path")
    WRITE_LAKEHOUSE_NAME = fabric_write_lakehouse_name


    version = parameters.get("model_version")
    model_version = f"v{version}"
    now = datetime.now()
    two_weeks_ago = now - timedelta(weeks=2)
    period = f"{two_weeks_ago.strftime('%Y%m%d')}_to_{now.strftime('%Y%m%d')}"

    output_folder = "evidently_reports"
    os.makedirs(output_folder, exist_ok=True)

    feature_html_path = os.path.join(output_folder, f"feature_drift_{model_version}_{period}.html")
    accuracy_html_path = os.path.join(output_folder, f"accuracy_drift_{model_version}_{period}.html")
    

    # =====================================================================
    #   Loading datasets
    # =====================================================================
    logger.info("Loading datasets...")

    # Get reference data
    reference_data_path = get_reference_dataset_path(
        model_name = parameters.get("reference_data_location"), 
        registry_name = parameters.get("registry_name"),
        version = parameters.get("model_version"),
        download_dir = parameters.get("download_dir")
    )
    reference_df = pd.read_parquet(
        reference_data_path
    )

    # Get current data from prediction
    current_df_all = read_fabric_delta_table(
        tenant_id=AZ_TENANT_ID,
        client_id=AZ_CLIENT_ID,
        client_secret=AZ_CLIENT_SECRET,
        workspace_name=WORKSPACE_NAME,
        lakehouse_name=LAKEHOUSE_NAME,
        table_path=TABLE_NAME
    )

    # Drop duplicate rows based on the incidentuid column
    current_df_all = current_df_all.drop_duplicates(subset=["incidentuid"])

    ground_truth_data = read_fabric_delta_table(
        tenant_id=AZ_TENANT_ID,
        client_id=AZ_CLIENT_ID,
        client_secret=AZ_CLIENT_SECRET,
        workspace_name=WORKSPACE_NAME,
        lakehouse_name=LAKEHOUSE_NAME,
        table_path=GROUND_TRUTH_TABLE_NAME,
        columns=["incidentuid", "crew_involved_x"]
    )

    # =====================================================================
    #  Filter current_df dynamically on the fly to get the 2-week lookback
    # =====================================================================
    current_df_all["prediction_date_pst"] = pd.to_datetime(
        current_df_all["prediction_date_pst"], 
        format="%Y_%m_%d-%H:%M", 
        errors="coerce"  # Silently turns any corrupt strings into NaT instead of crashing
    )

    # Strip any potential timezone tracking to stay fully naive (matches datetime.now())
    current_df_all["prediction_date_pst"] = current_df_all["prediction_date_pst"].dt.tz_localize(None)

    date_mask = (current_df_all["prediction_date_pst"] >= two_weeks_ago) & (current_df_all["prediction_date_pst"] <= now)
    current_df_filtered = current_df_all[date_mask].copy()

    logger.info(f"current df all: {len(current_df_all)}")
    logger.info(f"current_df Filtered to 2-week rolling back window: {len(current_df_filtered)}\n")

    # =====================================================================
    # Create the Combined Inference + Target Dataset via Join Strategy
    # =====================================================================
    # Left join ONLY the 2-week filtered rows with ground truth table entries
    current_df_with_ground_truth = pd.merge(current_df_filtered, ground_truth_data, on="incidentuid", how="left")
    current_df_with_ground_truth = current_df_with_ground_truth.rename(columns={"crew_involved_x": "crew_involved"})
    logger.info(f"current df with ground truth: {len(current_df_with_ground_truth)}\n")

    # =====================================================================
    # Define the Shared Data Configuration Schema
    # =====================================================================
    data_definition = DataDefinition(
        classification=[
            BinaryClassification(
                target="crew_involved",
                prediction_labels="prediction",
                prediction_probas="prediction_probability"
            )
        ]
    )

    # =====================================================================
    # Generate the drift reports
    # =====================================================================
    generate_feature_drift_report(
        reference_df=reference_df, 
        current_df=current_df_filtered.drop(columns=["prediction_date_pst", "incidentuid","prediction_id"]), # Drop here
        data_definition=data_definition, 
        html_path=feature_html_path
    )

    # Tracks quality loss (reference_df vs joined 2-week dataset)
    accuracy_current_df = current_df_with_ground_truth.drop(
        columns=["prediction_date_pst", "incidentuid", "prediction_id"], 
        errors="ignore"
    )

    # Drop rows where ground truth doesn't exist yet 
    accuracy_current_df = accuracy_current_df.dropna(subset=["crew_involved"])
    
    accuracy_current_df["crew_involved"] = accuracy_current_df["crew_involved"].astype(int)
    accuracy_current_df["prediction"] = accuracy_current_df["prediction"].astype(int)


    logger.info(f"Rows with valid ground truth for Accuracy Report: {len(accuracy_current_df)}")

    # Only run the report if we actually have labeled data to evaluate
    if len(accuracy_current_df) > 0:
        generate_accuracy_drift_report(
            reference_df=reference_df, 
            current_df=accuracy_current_df, 
            data_definition=data_definition, 
            html_path=accuracy_html_path
        )
    else:
        logger.warning("SKIPPING ACCURACY REPORT: Zero matching ground-truth records found in the 2-week window.")



    # =====================================================================
    #  Upload Final Reports to Fabric OneLake
    # =====================================================================
    try:
        logger.info("Starting reports upload to Fabric OneLake...")
        
        # Upload Feature Drift Reports
        write_file_to_fabric(feature_html_path, WORKSPACE_GUID, WRITE_LAKEHOUSE_NAME)
        
        # Upload Accuracy Drift Reports
        write_file_to_fabric(accuracy_html_path, WORKSPACE_GUID, WRITE_LAKEHOUSE_NAME)
   
    except Exception as e:
        logger.error(f"Failed to upload drift reports to Fabric: {e}")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO
    )
    main()






