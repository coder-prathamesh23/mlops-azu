"""
model_card_utils.py

Description:
    Provides utility functions for generating model cards in PDF format.
    The module supports conversion of matplotlib visualizations into
    Base64-encoded images and creation of standardized PDF model cards
    containing model metadata, evaluation metrics, and visualizations.
"""

# =========================================================
# Import necessary libraries
# =========================================================
import base64
import io
import logging
import os

from datetime import datetime
from xhtml2pdf import pisa
from azure.storage.filedatalake import DataLakeServiceClient
from azure.identity import ClientSecretCredential
from azureml.core import Workspace, Run
from azure.ai.ml import MLClient

# =========================================================
# Setting up logger
# =========================================================
logger = logging.getLogger(__name__)


MODEL_NAME = "early_crew_dispatch_model" 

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
    
    keyvault = ws.get_default_keyvault()

    def get_vault_secret(secret_name):
        secret_value = keyvault.get_secret(name=secret_name)
        print("Secret retrieved successfully!")
        return secret_value

    # Dynamically pull credentials
    AZ_TENANT_ID = get_vault_secret(f"{ENV_PREFIX}-TENANT-ID")
    AZ_CLIENT_ID = get_vault_secret(f"{ENV_PREFIX}-CLIENT-ID")
    AZ_CLIENT_SECRET = get_vault_secret(f"{ENV_PREFIX}-CLIENT-SECRET")


    return ClientSecretCredential(
        tenant_id=AZ_TENANT_ID,
        client_id=AZ_CLIENT_ID,
        client_secret=AZ_CLIENT_SECRET
    )

def Central_Registry_acces(model_name):
    """
    Fetches the latest registered model version from the Central ML Registry.
    Args:
        model_name (str): The specific name of the model asset to query in 
            the central registry (e.g., "early_crew_dispatch_model").
    Returns:
        Model or None
    """   

    # Initialize explicit SP authentication
    credential = get_credential()
    
    # Initialize the return variable
    latest_model = None
    
    try:
        reg_client = MLClient(
            credential=credential,
            registry_name="central-ml-registry"
        )       
        # Get the final item in the list
        all_models = list(reg_client.models.list(name=model_name))
        if all_models:
            latest_model = all_models[0]
            logger.info(f"Confirmed in Registry Backend -> Name: {latest_model.name}, Version: {latest_model.version}")
        else:
            logger.info("No versions found.")           
    except Exception as e:
        logger.info(f"Error: {e}")
    return latest_model


def write_file_to_fabric(
    file_path,
    fabric_workspace_name,
    fabric_lakehouse_name,
    model_name=MODEL_NAME, 
    extension=".pdf"
):
    """
    Uploads a single file to Microsoft Fabric OneLake.
    """

    fabric_account_url = "https://onelake.dfs.fabric.microsoft.com"
    fabric_file_system = fabric_workspace_name

    fabric_directory = (
        f"{fabric_lakehouse_name}/"
        "Files/model_cards"
    )

    fabric_service_client = DataLakeServiceClient(
        account_url=fabric_account_url,
        credential=get_credential()
    )

    fabric_fs_client = (
        fabric_service_client
        .get_file_system_client(fabric_file_system)
    )

    fabric_dir_client = (
        fabric_fs_client
        .get_directory_client(fabric_directory)
    )

    latest_model = Central_Registry_acces(model_name)
    if latest_model is None:
        logger.warning("No model found in central registry. Defaulting to version 1.")
        model_version = "1"
    else:
        model_version = str(int(latest_model.version) + 1)

    file_name = os.path.basename(file_path)

    # Add extension if missing
    base_name, current_extension = os.path.splitext(file_name)
    actual_extension = current_extension if current_extension else extension
    file_name = f"Model_card_{model_name}_v{model_version}{actual_extension}"

    logger.info(
        f"Uploading file {file_name} to Fabric..."
    )

    with open(file_path, "rb") as data:
        file_content = data.read()

    fabric_file_client = (
        fabric_dir_client
        .get_file_client(file_name)
    )

    fabric_file_client.upload_data(
        file_content,
        overwrite=True
    )

    logger.info(
        f"Successfully uploaded {file_name} to Fabric."
    )    



def fig_to_base64(fig):
    """
    Description:
        Converts a matplotlib figure into a Base64-encoded string for
        embedding directly into HTML documents and PDF model cards.

    Input:
        fig (matplotlib.figure.Figure):
            Matplotlib figure object containing a visualization.

    Output:
        str:
            Base64-encoded representation of the figure image.
    """
    buf = io.BytesIO()

    fig.savefig(
        buf,
        format="png",
        bbox_inches="tight"
    )

    buf.seek(0)

    image_base64 = base64.b64encode(
        buf.read()
    ).decode("utf-8")

    buf.close()

    return image_base64


def create_model_card(
    model_card_data,
    output_path,
    fabric_workspace_name,
    fabric_write_lakehouse_name
):
    """
    Description:
        Generates a PDF model card containing model metadata,
        performance metrics, and visualizations. The model card
        is rendered as HTML and converted into PDF format using
        xhtml2pdf.

    Input:
        model_card_data (dict):
            Dictionary containing model metadata, evaluation metrics,
            and visualizations.

            Example:
                {
                    "model_name": "Fraud Detection",

                    "model_type": "XGBoost Classifier",

                    "use_case": "Fraud Prediction",

                    "metrics": {
                        "Accuracy": 0.94,
                        "Precision": 0.91,
                        "Recall": 0.89
                    },

                    "visualizations": {
                        "Confusion Matrix": cm_img,
                        "ROC Curve": roc_img
                    }
                }

        output_path (str):
            Destination path where the generated PDF model card
            will be saved.

    Output:
        None.
        A PDF model card is generated and written to the specified
        output location.
    """

    model_name = model_card_data.get(
        "model_name",
        "Unknown Model"
    )

    model_type = model_card_data.get(
        "model_type",
        "Not Provided"
    )

    use_case = model_card_data.get(
        "use_case",
        "Not Provided"
    )

    metrics = model_card_data.get(
        "metrics",
        {}
    )

    visualizations = model_card_data.get(
        "visualizations",
        {}
    )

    # =========================================================
    # Build metrics table dynamically
    # =========================================================
    metrics_rows = ""

    for metric_name, metric_value in metrics.items():
        if isinstance(metric_value, float):
            display_value = f"{metric_value:.4f}"
        else:
            display_value = str(metric_value)

        metrics_rows += f"""
        <tr>
            <td>{metric_name}</td>
            <td class="metric">{display_value}</td>
        </tr>
        """

    # =========================================================
    # Build visualizations dynamically
    # =========================================================
    visualization_sections = ""

    for viz_name, viz_img in visualizations.items():
        if viz_img:
            visualization_sections += f"""
            <h2>{viz_name}</h2>
            <img 
                class="model-image"
                src="data:image/png;base64,{viz_img}"
            />
            """

    # =========================================================
    # Generate HTML content
    # =========================================================
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>{model_name} Model Card</title>
        <style>
        body {{
            font-family: Segoe UI, Arial, sans-serif;
            margin: 40px;
        }}

        h1 {{
            color: #0078D4;
        }}

        table {{
            border-collapse: collapse;
            width: 80%;
        }}

        th, td {{
            border: 1px solid #cccccc;
            padding: 10px;
            text-align: left;
        }}

        th {{
            background-color: #f3f2f1;
        }}

        .metric {{
            font-weight: bold;
            color: #0078D4;
        }}

        .model-image {{
            width: 70%;
            max-width: 400px;
            height: auto;
            display: block;
            margin: 20px auto;
            border: 1px solid #cccccc;
            border-radius: 6px;
        }}

        </style>
    </head>

    <body>
        <h1>{model_name} Model Card</h1>

        <p>
            <b>Generated:</b>
            {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")}
        </p>

        <h2>Model Overview</h2>

        <table>

            <tr>
                <th>Property</th>
                <th>Value</th>
            </tr>

            <tr>
                <td>Model Type</td>
                <td>{model_type}</td>
            </tr>

            <tr>
                <td>Use Case</td>
                <td>{use_case}</td>
            </tr>

        </table>

        <br>

        <h2>Performance Metrics</h2>

        <table>

            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>

            {metrics_rows}

        </table>

        <br>

        {visualization_sections}

    </body>

    </html>
    """

    # =========================================================
    # Generate PDF model card
    # =========================================================
    # output_dir = os.path.dirname(output_path)
    # if output_dir:
    #     os.makedirs(output_dir, exist_ok=True)

    # if not os.path.exists(output_dir):
    #     os.makedirs(output_dir)

    logger.info(
        f"Received output_path: {output_path}"
    )

    # logger.info(
    #     f"output_dir={output_dir}, "
    #     f"isdir={os.path.isdir(output_dir)}, "
    #     f"isfile={os.path.isfile(output_dir)}"
    # )
    
    with open(output_path, "wb") as pdf_file:
        pisa.CreatePDF(
            html,
            dest=pdf_file
        )

    write_file_to_fabric(output_path, fabric_workspace_name, fabric_write_lakehouse_name)

    logger.info(
        f"Model card generated at: {output_path}"
    )
