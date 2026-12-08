"""
training_pipeline.py

Description:
    Creates and submits Azure ML training pipelines based on model
    configurations defined in config.yaml. The script retrieves required
    secrets, loads registered components, builds preprocessing, training,
    evaluation, and registration workflows, and submits pipeline jobs
    for enabled models.
"""

# =========================================================
# Import necessary libraries
# =========================================================
import argparse
import logging
import os
import yaml
import json

from azure.ai.ml import load_component, MLClient, Input
from azure.ai.ml.dsl import pipeline
from azure.ai.ml.entities import Environment
from azureml.core import Workspace
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import ClientSecretCredential, DefaultAzureCredential
from azure.keyvault.secrets import SecretClient

# ==================================================
# Setting up logger
# ==================================================
logger = logging.getLogger(__name__)


# ==================================================
# Define SP Credentials
# ==================================================
credential = DefaultAzureCredential()



# ==================================================
# ARGS
# ==================================================
def parse_args():
    """
    Description:
        Parses command-line arguments required to connect to an Azure ML
        workspace and submit pipeline jobs.

    Input:
        None.
        Values are supplied through command-line parameters.

    Output:
        argparse.Namespace:
            Namespace containing Azure ML workspace information,
            experiment configuration, and compute target settings.
    """

    parser = argparse.ArgumentParser()

    parser.add_argument("--subscription_id", type=str, required=True)
    parser.add_argument("--resource_group", type=str, required=True)
    parser.add_argument("--workspace_name", type=str, required=True)
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--compute_name", type=str, required=True)
    return parser.parse_args()

# ==================================================
# MAIN
# ==================================================
def main():
    """
    Description:
        Loads model configuration settings, authenticates to Azure ML,
        retrieves registered pipeline components, dynamically constructs
        model-specific training pipelines, and submits pipeline jobs for
        all enabled models defined in config.yaml.

    Input:
        None.
        Configuration is provided through command-line arguments,
        Azure Key Vault secrets, and config.yaml.

    Output:
        None.
        Pipeline jobs are submitted to Azure ML and associated metadata
        is logged for monitoring and tracking purposes.
    """

    args = parse_args()

    ml_client = MLClient(
        credential,
        args.subscription_id,
        args.resource_group,
        args.workspace_name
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

        raw_data_asset = model_cfg.get("raw_data_asset")

        components_version = model_cfg.get("training", {}).get("components_version")
        preprocess_component = model_cfg.get("training", {}).get("components").get("preprocess").get("name")
        train_component = model_cfg.get("training", {}).get("components").get("train").get("name")
        evaluate_component = model_cfg.get("training", {}).get("components").get("evaluate").get("name")
        register_component = model_cfg.get("training", {}).get("components").get("register").get("name")

        parameters = model_cfg.get("training", {}).get("parameters")
        parameters = json.dumps(parameters)

        prep_component = ml_client.components.get(
            name=preprocess_component,
            version=components_version
        )

        train_component = ml_client.components.get(
            name=train_component,
            version=components_version
        )

        eval_component = ml_client.components.get(
            name=evaluate_component,
            version=components_version
        )

        reg_component = ml_client.components.get(
            name=register_component,
            version=components_version
        )  

        # ==================================================
        # DEFINE PIPELINE PER MODEL
        # ==================================================
        @pipeline(description=f"{model_name} Pipeline")
        def model_pipeline():                    
            """
            Description:
                Defines an end-to-end Azure ML training pipeline consisting of
                preprocessing, model training, model evaluation, and model
                registration steps.

            Input:
                None.
                Pipeline inputs and component dependencies are configured within
                the pipeline definition.

            Output:
                dict:
                    Dictionary containing model artifacts and evaluation outputs
                    generated by the training pipeline.
            """

            # PREPROCESS
            prep_job = prep_component(
                raw_data=Input(
                    path=raw_data_asset, # Folder path where data is referenced in azureml
                    type="uri_folder",
                    mode="ro_mount"  
                )
            )

            # TRAIN
            train_job = train_component(
                train_data=prep_job.outputs.processed_data # Data folder where preprocessed data is stored
            )

            # EVALUATE
            eval_job = eval_component(
                model_input=train_job.outputs.model_output, # model_input is folder path where model and its artifacts are stored
                test_data=train_job.outputs.model_output, # test_data is folder path where test_data is stored               
                parameters=parameters
            )

            # REGISTER
            reg_job = reg_component(
                model_path=train_job.outputs.model_output, # model_path is folder path where model and its artifacts are stored
                evaluation_output=eval_job.outputs.evaluation_output, # the evaluate json file path in case we want to store the evaluation.json
                registered_model_name=f"{model_name}_model" # model name with which to save the model
            )

            return {
                "model_output": train_job.outputs.model_output,
                "evaluation_output": eval_job.outputs.evaluation_output
            }

        # Instantiate pipeline
        pipeline_job = model_pipeline()
        pipeline_job.display_name = f"{model_name}_training_pipeline"
        pipeline_job.settings.default_compute = args.compute_name
        pipeline_job.settings.default_datastore = "workspaceblobstore"
        pipeline_job.settings.force_rerun = True

        # Submit job
        job = ml_client.jobs.create_or_update(
            pipeline_job,
            experiment_name=args.experiment_name
        )

        logger.info(f"\n======Submitted pipeline for {model_name}: {job.name}======")

        jobs_submitted.append(job.name)

    # ==================================================
    # PRINT SUMMARY
    # ==================================================
    logger.info("\n\n Pipelines submitted:\n\n")
    for j in jobs_submitted:
        logger.info(f" - {j}")


# ==================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO
    )
    main()
