import argparse
import sys
from azure.ai.ml import MLClient
from azure.ai.ml import load_batch_endpoint, load_batch_deployment
from azure.identity import DefaultAzureCredential

def parse_args():
    """Parses command-line arguments for the batch endpoint deployment pipeline."""
    parser = argparse.ArgumentParser(description="Deploy Batch Endpoint and Deployment")
    parser.add_argument("--subscription_id", type=str, required=True, help="Azure Subscription ID")
    parser.add_argument("--resource_group", type=str, required=True, help="Azure Resource Group Name")
    parser.add_argument("--workspace_name", type=str, required=True, help="Azure ML Workspace Name")
    parser.add_argument("--endpoint_yaml", type=str, required=True, help="Path to the endpoint YAML configuration file")
    parser.add_argument("--deployment_yaml", type=str, required=True, help="Path to the deployment YAML configuration file")
    return parser.parse_args()


def main():
    args = parse_args()

    # DefaultAzureCredential will capture your AzureCLI@2 token from DevOps seamlessly
    credential = DefaultAzureCredential()

    print("***************************************************************:",args.resource_group)


    # Authenticate directly into your target workspace environment
    # Note: Hardcoded resource group ensures 'None' from DevOps parameters is safely ignored
    ml_client = MLClient(
        credential=credential,
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace_name
    )

    # ====================================================================
    # 1. CREATE OR UPDATE BATCH ENDPOINT
    # ====================================================================
    print(f"\nLoading endpoint configuration from: {args.endpoint_yaml}")
    endpoint_config = load_batch_endpoint(source=args.endpoint_yaml)
    
    # Force object metadata to target resource group to bypass backend mismatch errors
    endpoint_config.resource_group = args.resource_group
    
    print(f"Deploying/Updating Batch Endpoint: {endpoint_config.name}...")
    endpoint_poller = ml_client.batch_endpoints.begin_create_or_update(endpoint_config)
    endpoint_poller.result()  # Blocks and waits for Azure fabric to finish creation
    
    print(f"Endpoint '{endpoint_config.name}' is ready.")

    # ====================================================================
    # 2. CREATE OR UPDATE BATCH DEPLOYMENT
    # ====================================================================
    print(f"\nLoading deployment configuration from: {args.deployment_yaml}")
    deployment_config = load_batch_deployment(source=args.deployment_yaml)
    
    # Synchronize infrastructure deployment scope parameters
    deployment_config.resource_group = args.resource_group
    deployment_config.endpoint_name = endpoint_config.name
    
    print(f"Deploying/Updating Batch Deployment: {deployment_config.name}...")
    deployment_poller = ml_client.batch_deployments.begin_create_or_update(deployment_config)
    deployment_poller.result()  # Blocks and waits for infrastructure to spin up

    # ====================================================================
    # 3. SET AS DEFAULT DEPLOYMENT
    # ====================================================================
    print(f"\nSetting '{deployment_config.name}' as the default deployment...")
    
    # Refresh metadata scope completely to wipe out any cached hidden configs
    endpoint_config.default_deployment = deployment_config.name
    endpoint_config.resource_group = args.resource_group
    
    final_endpoint_poller = ml_client.batch_endpoints.begin_create_or_update(endpoint_config)
    final_endpoint_poller.result()

    print("\nAll batch endpoint and deployment operations completed successfully!")


if __name__ == "__main__":
    main()
