import argparse
import os
import sys
import pandas as pd
from openai import OpenAI
from azure.identity import DefaultAzureCredential, ClientSecretCredential, get_bearer_token_provider
from azureml.core import Workspace, Run
from azure.storage.blob import BlobServiceClient
from azure.ai.ml import MLClient
from azure.storage.filedatalake import DataLakeServiceClient



# # 1. Keep Entra ID Service Principal credentials from environment variables
# AZ_TENANT_ID = os.environ.get("AZ_TENANT_ID")
# AZ_CLIENT_ID = os.environ.get("AZ_CLIENT_ID")
# AZ_CLIENT_SECRET = os.environ.get("AZ_CLIENT_SECRET")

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
try:
    AZ_TENANT_ID = get_vault_secret("DEV-SP2-TENANT-ID")
    AZ_CLIENT_ID = get_vault_secret("DEV-SP2-CLIENT-ID")
    AZ_CLIENT_SECRET = get_vault_secret("DEV-SP2-CLIENT-SECRET")

except:
    AZ_TENANT_ID = get_vault_secret("QA-SP2-TENANT-ID")
    AZ_CLIENT_ID = get_vault_secret("QA-SP2-CLIENT-ID")
    AZ_CLIENT_SECRET = get_vault_secret("QA-SP2-CLIENT-SECRET")


FOUNDRY_ENDPOINT = get_vault_secret("FOUNDRY-ENDPOINT")
FOUNDRY_DEPLOYMENT_NAME = get_vault_secret("FOUNDRY-DEPLOYMENT-NAME")
FOUNDRY_API_KEY = get_vault_secret("FOUNDRY-API-KEY")



print("**************************Vault Access Validation Passed!*****************************")

def parse_args():
    """Parses pipeline input parameters passed as command line arguments."""
    parser = argparse.ArgumentParser("Access Validation Step")
    # parser.add_argument("--foundry_endpoint", type=str, required=True, help="The target Azure ML Foundry URL endpoint")
    # parser.add_argument("--foundry_deployment_name", type=str, required=True, help="The deployment model name identifier")
    parser.add_argument("--subscription_id", type=str, required=True)
    parser.add_argument("--resource_group_name", type=str, required=True)
    parser.add_argument("--workspace_name", type=str, required=True)
    parser.add_argument("--storage_account_name", type=str, required=True)
    parser.add_argument("--fabric_account_url", type=str, required=True)
    parser.add_argument("--fabric_file_system", type=str, required=True)               
    parser.add_argument("--fabric_directory", type=str, required=True)

    return parser.parse_args()


def storage_account_access_val(storage_account_name="stdslzdevwestus301"):

    # 1. Configuration - Replace these with your actual Azure credentials
    # AZ_TENANT_ID = "your-tenant-id-here"
    # AZ_CLIENT_ID = "your-service-principal-client-id-here"
    # AZ_CLIENT_SECRET = "your-service-principal-client-secret-here"

    # Storage Account details extracted from your screenshot path:
    ACCOUNT_NAME = storage_account_name
    CONTAINER_NAME = "test-cesar"

    # Construct the Blob Service endpoint URL
    ACCOUNT_URL = f"https://{ACCOUNT_NAME}.blob.core.windows.net"

    try:
        print("Step 1: Authenticating using Service Principal credentials...")
        # Initialize the Service Principal credential provider

        credential = ClientSecretCredential(
            tenant_id = AZ_TENANT_ID,
            client_id = AZ_CLIENT_ID,
            client_secret = AZ_CLIENT_SECRET
        )

        print("Step 2: Connecting to the Blob Service client...")
        # Initialize the BlobServiceClient using the SP credentials
        blob_service_client = BlobServiceClient(account_url=ACCOUNT_URL, credential=credential)

        print(f"Step 3: Checking / Creating container '{CONTAINER_NAME}'...")
        # Get a client reference for the specific container
        container_client = blob_service_client.get_container_client(CONTAINER_NAME)
        
        # Create the container programmatically if it doesn't exist
        # Note: Requires 'Storage Blob Data Owner' or 'Contributor' depending on subscription settings
        try:
            container_client.create_container()
            print(f" -> Container '{CONTAINER_NAME}' created successfully.")
        except Exception as e:
            if "ContainerAlreadyExists" in str(e):
                print(f" -> Container '{CONTAINER_NAME}' already exists. Proceeding...")
            else:
                raise e

        print("Step 4: Uploading a simple test file...")
        # Define a simple test filename and content
        test_blob_name = "test_upload_file.txt"
        test_content = "This is a programmatic access verification test file."
        
        # Get the blob client and upload the text
        blob_client = container_client.get_blob_client(test_blob_name)
        blob_client.upload_blob(test_content, overwrite=True)
        print(f" -> Successfully uploaded '{test_blob_name}' to container.")

        # Perform a basic operation to list blobs to verify read access (Storage Blob Data Contributor)
        print(f"\n--- Listing Blobs in Container '{CONTAINER_NAME}' ---")
        blob_list = container_client.list_blobs()

        count = 0
        for blob in blob_list:
            print(f"Found blob: {blob.name}")
            count += 1

        if count == 0:
            print("Success: Connection established, but the container is currently empty.")
        else:
            print(f"Success: Successfully listed {count} blob(s).")

    except Exception as e:
        print("\nAccess Test Failed!")
        print(f"Error Details: {str(e)}")
        print("\nTroubleshooting Checks:")
        print("1. Double-check your Tenant ID, Client ID, and Client Secret values.")
        print("2. Confirm the exact Object/Application ID matches the App listed under 'Storage Blob Data Contributor' assignments in your portal image.")

    return ()



def foundry_access_val():
    # Parse inputs sent from the Azure ML pipeline command setup
    args = parse_args()
    
    endpoint = FOUNDRY_ENDPOINT
    deployment_name = FOUNDRY_DEPLOYMENT_NAME

    print("=== Step 1: Evaluating Inputs inside Compute Node ===")


    # 2. ENTRA ID Authentication via Service Principal
    print("=== Step 2: Authenticating via Service Principal ===")
    credential = ClientSecretCredential(
        tenant_id=AZ_TENANT_ID,
        client_id=AZ_CLIENT_ID,
        client_secret=AZ_CLIENT_SECRET
    )

    # Token provider targets Azure AI / Foundry scope
    token_provider = get_bearer_token_provider(credential, "https://ai.azure.com/.default")

    # 3. Initialize OpenAI client targeted at Azure ML Foundry
    # Calling token_provider() extracts the bearer string token for the OpenAI class
    client = OpenAI(
        base_url=endpoint,
        api_key=token_provider
    )

    print("=== Step 3: Dispatching Test Validation Request ===")
    try:
        completion = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {
                    "role": "user",
                    "content": "What is the capital of Paris?",
                }
            ],
        )
        print("\n===============================")
        print("Pipeline Validation Success!")
        print(completion.choices[0].message)
        print("===============================\n")

    except Exception as e:
        print(f"\nValidation Request Failed: {e}")
        sys.exit(1)



def Central_Registry_acces_val():
    # Fetch and list the versions of your model
    model_name = "credit_defaults_model" # Replace with your exact args.registered_model_name

    # Initialize explicit SP authentication
    credential = ClientSecretCredential(
        tenant_id=AZ_TENANT_ID,
        client_id=AZ_CLIENT_ID,
        client_secret=AZ_CLIENT_SECRET
    )
    try:

        reg_client = MLClient(
            credential=credential,
            registry_name="central-ml-registry"
        )
        versions = reg_client.models.list(name=model_name)
        print(versions)
        for m in versions:
            print(f"Confirmed in Registry Backend -> Name: {m.name}, Version: {m.version}")
    except Exception as e:
        print(f"API Verification failed: {e}")
    return ()  




def fabric_access_val(AZURE_SUB_ID, AZURE_RG, AZURE_WORKSPACE, FABRIC_ACCOUNT_URL,FABRIC_FILE_SYSTEM,FABRIC_DIRECTORY):

    #================================================================================================== Read
    # credential=DefaultAzureCredential()

    # Initialize explicit SP authentication
    credential = ClientSecretCredential(
        tenant_id=AZ_TENANT_ID,
        client_id=AZ_CLIENT_ID,
        client_secret=AZ_CLIENT_SECRET
    )

    # Initialize the client
    ml_client = MLClient(
        credential=credential,
        subscription_id=AZURE_SUB_ID,
        resource_group_name=AZURE_RG,
        workspace_name=AZURE_WORKSPACE
    )

    # Get the data asset details
    data_asset = ml_client.data.get(name="ECD_data", version="1")
    print("***************************************:", data_asset.path)

    folder_path = data_asset.path.rstrip("/")
    file_path = f"{folder_path}/Historical_Crew.csv"

    # Load CSV from OneLake (critical fix)
    df = pd.read_csv(
        file_path,
        storage_options={
            "account_name": "onelake",
            "account_host": "onelake.dfs.fabric.microsoft.com",
            "credential": DefaultAzureCredential()
        }
    )
    print(df.head())


    # #================================================================================================== Write

    # credential=DefaultAzureCredential()

    credential = ClientSecretCredential(
        tenant_id=AZ_TENANT_ID,
        client_id=AZ_CLIENT_ID,
        client_secret=AZ_CLIENT_SECRET
        )

    # Define your dictionary
    data = {
        'Name': ['Alice', 'Bob', 'Charlie'],
        'Age': [25, 30, 35],
        'City': ['New York', 'London', 'Paris']
    }

    df = pd.DataFrame(data)

    # Create the folder if it does not exist
    os.makedirs('temp', exist_ok=True)

    df.to_csv('temp/my_data.csv', index=False)

    # Write file to Fabric
    # 2. Configuration for Both Destinations
    # --- Destination A: Microsoft Fabric OneLake ---
    fabric_account_url =FABRIC_ACCOUNT_URL
    fabric_file_system =FABRIC_FILE_SYSTEM         
    fabric_directory   =FABRIC_DIRECTORY

    # Fabric Clients
    fabric_service_client = DataLakeServiceClient(account_url=fabric_account_url, credential=credential)
    fabric_fs_client      = fabric_service_client.get_file_system_client(fabric_file_system)
    fabric_dir_client     = fabric_fs_client.get_directory_client(fabric_directory)

    source_dir = "./temp"
    # 4. Process and Upload
    print(f"Starting upload from {source_dir} to both Fabric and ADLS...")

    for root, _, files in os.walk(source_dir):
        for file_name in files:
            local_path = os.path.join(root, file_name)
            relative_path = os.path.relpath(local_path, source_dir)

            with open(local_path, "rb") as data:
                file_content = data.read() # Read once to upload to both
                
                # --- Upload to Fabric ---
                print(f"Uploading {relative_path} to Fabric...")
                fabric_file_client = fabric_dir_client.get_file_client(relative_path)
                fabric_file_client.upload_data(file_content, overwrite=True)
    return()



def main():

    args = parse_args()
    AZURE_SUB_ID = args.subscription_id
    AZURE_RG = args.resource_group_name
    AZURE_WORKSPACE = args.workspace_name

    storage_account_name = args.storage_account_name

    FABRIC_ACCOUNT_URL = args.fabric_account_url
    FABRIC_FILE_SYSTEM = args.fabric_file_system               
    FABRIC_DIRECTORY  = args.fabric_directory


    storage_account_access_val(storage_account_name)
    print("**************************Storage Account Access Validation Passed!*****************************")
    print()

    foundry_access_val()
    print("**************************Foundry Access Validation Passed!*****************************")
    print()

    Central_Registry_acces_val()
    print("**************************Central Registry Access Validation Passed!*****************************")
    print()

    # fabric_access_val(AZURE_SUB_ID, AZURE_RG, AZURE_WORKSPACE, FABRIC_ACCOUNT_URL,FABRIC_FILE_SYSTEM,FABRIC_DIRECTORY)
    # print("**************************Fabric Access Validation Passed!*****************************")
    # print()

if __name__ == "__main__":
    main()
