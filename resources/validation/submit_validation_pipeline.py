# resources/validation/submit_validation_pipeline.py
import argparse
import os
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient, command, Input, Output
from azure.ai.ml.dsl import pipeline

def parse_args():
    parser = argparse.ArgumentParser("Submit Validation Pipeline")
    parser.add_argument("--experiment_name", type=str, default="Access-Validation-Experiment")
    parser.add_argument("--compute_name", type=str, required=True)
    parser.add_argument("--environment_name", type=str, required=True)
    parser.add_argument("--subscription_id", type=str, required=True)
    parser.add_argument("--resource_group_name", type=str, required=True)
    parser.add_argument("--workspace_name", type=str, required=True)
    parser.add_argument("--storage_account_name", type=str, required=True)
    parser.add_argument("--fabric_account_url", type=str, required=True)
    parser.add_argument("--fabric_file_system", type=str, required=True)               
    parser.add_argument("--fabric_directory", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    # DefaultAzureCredential will capture your AzureCLI@2 token from DevOps seamlessly
    credential = DefaultAzureCredential()

    # Authenticate directly into your target workspace environment
    ml_client = MLClient(
        credential=credential,
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group_name,
        workspace_name=args.workspace_name
    )

    # Locate the runner script directory 
    parent_dir = os.path.dirname(os.path.abspath(__file__))
    code_path = os.path.join(parent_dir, "run")


    ###################################### # environment=f"azureml:{args.environment_name}:5.5",
    # Pipeline Step Definition
    ######################################
    validation_step_component = command(
        name="resources_access_validation_step",
        display_name="Access Validation Step",
        code=code_path,
        command="python resources_access_validation.py \
            --subscription_id ${{inputs.subscription_id}} \
            --resource_group_name ${{inputs.resource_group_name}} \
            --workspace_name ${{inputs.workspace_name}} \
            --storage_account_name ${{inputs.storage_account_name}} \
            --fabric_account_url ${{inputs.fabric_account_url}} \
            --fabric_file_system ${{inputs.fabric_file_system}} \
            --fabric_directory ${{inputs.fabric_directory}}",
        environment=f"azureml:{args.environment_name}:2",
        inputs={ 
            "subscription_id": Input(type="string"),
            "resource_group_name": Input(type="string"),
            "workspace_name": Input(type="string"),
            "storage_account_name": Input(type="string"),
            "fabric_account_url": Input(type="string"),
            "fabric_file_system": Input(type="string"),
            "fabric_directory": Input(type="string")
        },
        # environment_variables={
        #     "AZ_TENANT_ID": os.environ.get("AZ_TENANT_ID"),
        #     "AZ_CLIENT_ID": os.environ.get("AZ_CLIENT_ID"),
        #     "AZ_CLIENT_SECRET": os.environ.get("AZ_CLIENT_SECRET")
        # }
    )

    ######################################
    # Construct DSL Pipeline Structure
    ######################################
    @pipeline(description="Pipeline to validate infrastructure connectivity.")
    def validation_pipeline(
        subscription_id, 
        resource_group_name, 
        workspace_name, 
        storage_account_name, 
        fabric_account_url, 
        fabric_file_system, 
        fabric_directory
    ):
        # Bind inputs directly to the runner node step
        validation_run = validation_step_component(
            subscription_id=subscription_id,
            resource_group_name=resource_group_name,
            workspace_name=workspace_name,
            storage_account_name=storage_account_name,
            fabric_account_url=fabric_account_url,
            fabric_file_system=fabric_file_system,
            fabric_directory=fabric_directory
        )
        return {}

    # Initialize the specific job instance configuration
    pipeline_job = validation_pipeline(
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group_name,
        workspace_name=args.workspace_name,
        storage_account_name=args.storage_account_name,
        fabric_account_url=args.fabric_account_url,
        fabric_file_system=args.fabric_file_system,
        fabric_directory=args.fabric_directory
    )


    # -------------------------------------
    from azure.core.exceptions import ResourceNotFoundError
    from azure.ai.ml.entities import AzureBlobDatastore

    # --- AUTOMATED SELF-HEALING BLOCK ---
    try:
        # Check if the required default datastore exists in the workspace control plane
        ml_client.datastores.get("workspaceblobstore")
        print("Datastore 'workspaceblobstore' check passed.")
    except ResourceNotFoundError:
        print("WARNING: 'workspaceblobstore' is missing from Workspace metadata! Re-registering now...")
        
        # Automatically recreate it using Identity Auth to respect the Managed Network
        recovered_store = AzureBlobDatastore(
            name="workspaceblobstore",
            description="Automated recovery datastore utilizing Identity authentication over secure endpoints.",
            account_name="stdslzqawestus301",  # Matches your active storage account
            container_name="azureml",          # Standard backend container name
            is_default=True,
            credentials={"type": "identity"}   # Bypasses access key blocks on private links
        )
        ml_client.datastores.create_or_update(recovered_store)
        print("SUCCESS: Default datastore automatically restored.")
    # -------------------------------------


    # Assign target compute configurations and parameters
    pipeline_job.settings.default_compute = args.compute_name
    pipeline_job.settings.default_datastore = "workspaceblobstore"
    pipeline_job.settings.force_rerun = True 

    print(f"Submitting validation job to experiment: {args.experiment_name}...")
    
    # Submit job and execute stream loop output in logs
    pipeline_job = ml_client.jobs.create_or_update(
        pipeline_job,
        experiment_name=args.experiment_name
    )

    print(f"Pipeline job submitted. Job Name: {pipeline_job.name}")
    ml_client.jobs.stream(pipeline_job.name)

if __name__ == "__main__":
    main()
