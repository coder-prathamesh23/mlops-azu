"""
inference_pipeline.py

Description:
    Creates and submits the Early Crew Dispatch inference pipeline.
    The pipeline orchestrates preprocessing, scoring, and postprocessing
    components to generate predictions from incoming outage incident
    data and persist prediction results to Microsoft Fabric.
"""

# =========================================================
# Import necessary libraries
# =========================================================
import argparse
import logging
import os
import yaml
import json

from azure.ai.ml import MLClient, Input
from azure.ai.ml.dsl import pipeline
from azure.ai.ml.entities import (
    JobSchedule,
    RecurrenceTrigger,
    RecurrencePattern
)
from azureml.core import Workspace
from azure.identity import ClientSecretCredential, DefaultAzureCredential
from azure.keyvault.secrets import SecretClient

# =========================================================
# Setting up logger
# =========================================================
logger = logging.getLogger(__name__)

# ==================================================
# Define SP Credentials
# ==================================================
credential = DefaultAzureCredential()


def parse_args():
    """
    Description:
        Parses command-line arguments required to build and
        submit the inference pipeline.

    Input:
        None.
        Values are supplied through command-line parameters.

    Output:
        argparse.Namespace:
            Namespace containing Azure ML workspace,
            Fabric, storage, endpoint, and deployment
            configuration settings.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subscription_id",
        required=True,
        help='Subscription Id'
    )

    parser.add_argument(
        "--resource_group",
        required=True,
        help="Resource Group"
    )

    parser.add_argument(
        "--workspace_name",
        required=True,
        help="Workspace Name"
    )

    parser.add_argument(
        "--experiment_name",
        required=True,
        help="Experiment Name to be Displayed in Pipeline"
    )

    parser.add_argument(
        "--compute_name",
        required=True,
        help="Compute cluster name where the pipeline/job will run."
    )

    return parser.parse_args()


def main():
    """
    Description:
        Authenticates with Azure ML, loads component
        configurations, dynamically builds inference
        pipelines for enabled models, submits jobs,
        and monitors execution.

    Input:
        None.
        Configuration is supplied through command-line
        arguments and YAML configuration files.

    Output:
        None.
        One or more inference pipeline jobs are submitted
        to Azure ML and monitored until completion.
    """
    args = parse_args()

    ml_client = MLClient(
        credential=credential,
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace_name
    )


    # Locate the absolute folder path of training_pipeline.py
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Build the exact absolute path to config.yaml
    config_path = os.path.normpath(os.path.join(script_dir, "..", "src", "config.yaml"))

    # 3. Open the file using the dynamic absolute path
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)


    models = config.get("models", {})

    jobs_submitted = []

    # ==================================================
    # LOOP OVER MODELS
    # ==================================================
    for model_name, model_cfg in models.items():
        logger.info(f"Model: {model_name}, Config: {model_cfg}")

        mode = model_cfg.get("mode", "Not Found")
        if mode != "on":
            logger.warning(
                f"Skipping model '{model_name}' because mode='{mode}'."
            )
            continue

        logger.info(f"\n======Building pipeline for: {model_name}======")
        components_version = model_cfg.get("inference", {}).get("components_version")
        
        preprocess_component = model_cfg.get("inference", {}).get("components").get("preprocess").get("name")
        score_component = model_cfg.get("inference", {}).get("components").get("score").get("name")
        postprocess_component = model_cfg.get("inference", {}).get("components").get("postprocess").get("name")

        parameters = model_cfg.get("inference", {}).get("parameters")
        parameters = json.dumps(parameters)
        

        preprocess_component = ml_client.components.get(
            name = preprocess_component,
            version=components_version
        )

        score_component = ml_client.components.get(
            name=score_component,
            version=components_version
        )

        postprocess_component = ml_client.components.get(
            name=postprocess_component,
            version=components_version
        )

        @pipeline(
            description=f"{model_name} Inference Pipeline"
        )
        def inference_pipeline():
            prep_job = preprocess_component(
                parameters=parameters
            )

            score_job = score_component(
                processed_data=prep_job.outputs.processed_data,
                skip_flag=prep_job.outputs.skip_flag,
                subscription_id=args.subscription_id,
                resource_group=args.resource_group,
                workspace_name=args.workspace_name,
                parameters=parameters
            )

            post_job = postprocess_component(
                predictions=score_job.outputs.predictions,
                skip_flag=prep_job.outputs.skip_flag,                
                parameters=parameters
            )

            return {
                "predictions":
                    post_job.outputs.final_output
            }

        pipeline_job = inference_pipeline()
        
        pipeline_job.settings.default_compute = (
            args.compute_name
        )

        pipeline_job.settings.default_datastore = (
            "workspaceblobstore"
        )
        pipeline_job.settings.force_rerun = True
        
        # Create trigger
        trigger = RecurrenceTrigger(
            frequency="minute",
            interval=60,
            time_zone="UTC"
        )

        # Create schedule using configured pipeline_job
        schedule = JobSchedule(
            name=f"{model_name}-schedule",
            trigger=trigger,
            create_job=pipeline_job
        )

        # Immediate run
        submitted_job = ml_client.jobs.create_or_update(
            pipeline_job,
            experiment_name=args.experiment_name
        )

        # Future scheduled runs
        ml_client.schedules.begin_create_or_update(
            schedule
        ).result()

        logger.info(
            f"Pipeline Submitted: {submitted_job.name}"
        )

        ml_client.jobs.stream(
            submitted_job.name
        )



if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO
    )

    main()
