"""
drift_detection_pipeline.py

Description:
    Builds and submits the Drift Detection Pipeline.
"""
import argparse
import json
import logging
import os
import yaml


from azure.ai.ml import MLClient, Input
from azure.ai.ml.dsl import pipeline

from azure.identity import DefaultAzureCredential
from azureml.core import Workspace

from azure.ai.ml.entities import (
    JobSchedule,
    RecurrenceTrigger,
    RecurrencePattern
)

# =========================================================
# Setting up logger
# =========================================================
logger = logging.getLogger(__name__)

# ==================================================
# Define SP Credentials
# ==================================================
credential = DefaultAzureCredential()


# ==================================================
# Arguments
# ==================================================

def parse_args():
    """
    Description:
        Parses command-line arguments required to configure and
        submit the Azure ML Drift Detection Pipeline. The provided
        arguments define Azure ML workspace settings, reference
        model information, Microsoft Fabric data source details,
        and pipeline execution parameters.

    Input:
        None.
        Values are supplied through command-line parameters.

    Output:
        argparse.Namespace:
            Namespace containing:
            - Azure subscription, resource group, and workspace
              information.
            - Azure ML experiment and compute configuration.
            - Reference model details used to retrieve the
              baseline dataset from Azure ML Registry.
            - Microsoft Fabric workspace, lakehouse, and Delta
              table information used to retrieve current
              prediction data.
            - Local model artifact download configuration.

    Notes:
        - The reference dataset is retrieved from a registered
          Azure ML model artifact.
        - Current prediction data is read from a Microsoft
          Fabric Lakehouse Delta table.
        - If model_version is not supplied, the drift detection
          component uses the latest labeled model version.
    """

    parser = argparse.ArgumentParser(
        description="Parameters Required to Submit Azure ML Drift Detection Pipeline"
    )

    parser.add_argument(
        "--subscription_id",
        required=True,
        help="Azure subscription ID containing the Azure ML workspace"
    )

    parser.add_argument(
        "--resource_group",
        required=True,
        help="Azure resource group where the Azure ML workspace is deployed"
    )

    parser.add_argument(
        "--workspace_name",
        required=True,
        help="Azure ML workspace name used for pipeline execution"
    )

    parser.add_argument(
        "--experiment_name",
        required=True,
        help="Azure ML experiment name under which the pipeline run will be tracked"
    )

    parser.add_argument(
        "--compute_name",
        required=True,
        help="Azure ML compute cluster used to execute the drift detection pipeline"
    )

    return parser.parse_args()


# ==================================================
# Main
# ==================================================

def main():
    """
    Description:
        Executes the end-to-end Azure ML Drift Detection Pipeline
        submission workflow. The function initializes an Azure ML
        client, loads model observability configuration settings,
        identifies eligible models for drift monitoring, retrieves
        the appropriate drift detection component, constructs the
        pipeline definition, submits pipeline runs, monitors their
        execution, and logs the resulting output artifact locations.

    Input:
        None.
        Runtime configuration is supplied through command-line
        arguments parsed by the parse_args() function, including:
        - Azure ML workspace information
        - Experiment and compute configuration
        - Azure ML Registry details
        - Reference model information
        - Microsoft Fabric workspace, lakehouse, and table details

    Output:
        None.

        For each enabled model configuration:
        - Submits an Azure ML Drift Detection Pipeline run.
        - Streams pipeline execution logs.
        - Retrieves completed pipeline outputs.
        - Logs the locations of generated drift reports and
          drift metrics artifacts.

    Workflow:
        1. Parse command-line arguments.
        2. Connect to the target Azure ML workspace.
        3. Load model observability configuration from
           config.yaml.
        4. Iterate through configured models.
        5. Skip models whose monitoring mode is disabled.
        6. Retrieve the appropriate drift detection component
           version.
        7. Build the drift detection pipeline definition.
        8. Configure default compute and datastore settings.
        9. Submit the pipeline for execution.
        10. Stream pipeline execution logs.
        11. Retrieve completed job details.
        12. Log drift report and drift metrics output locations.

    Notes:
        - Only models with observability mode set to "on" are
          processed.
        - If model_version is not provided, the drift detection
          component will use the latest labeled model version.
        - Pipeline scheduling support is available and may be
          enabled by uncommenting the schedule configuration
          section.
    """

    args = parse_args()

    ml_client = MLClient(
        credential=credential,
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace_name
    )

    logger.info(
        "Loading drift detection components..."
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
        components_version = model_cfg.get("observability", {}).get("components_version")
        drift_detection_component = model_cfg.get("observability", {}).get("components").get("drift_detection").get("name")

        parameters = model_cfg.get("observability", {}).get("parameters")
        parameters = json.dumps(parameters)

        drift_component = ml_client.components.get(
            name=drift_detection_component,
            version=components_version
        )

        # ==================================================
        # Pipeline Definition
        # ==================================================

        @pipeline(
            description="Data Drift Detection Pipeline"
        )
        def drift_detection_pipeline():
            drift_job = drift_component(
                parameters=parameters
            )
            
            return {

                "drift_report":
                    drift_job.outputs.drift_report,

                "drift_metrics":
                    drift_job.outputs.drift_metrics
            }

        # ==================================================
        # Configure Pipeline
        # ==================================================

        pipeline_job = (
            drift_detection_pipeline()
        )

        pipeline_job.settings.default_compute = (
            args.compute_name
        )

        pipeline_job.settings.default_datastore = (
            "workspaceblobstore"
        )

        pipeline_job.settings.force_rerun = True
        
        # Create trigger
        trigger = RecurrenceTrigger(
            frequency="week",
            interval=2,
            schedule=RecurrencePattern(
                week_days=["Wednesday"],
                hours=[10],
                minutes=[0]
            ),
            time_zone="Pacific Standard Time"
        )

        # Create schedule using configured pipeline_job
        schedule = JobSchedule(
            name=f"{model_name}-drift-detection-weekly-schedule",
            trigger=trigger,
            create_job=pipeline_job
        )
        

        # ==================================================
        # Submit Pipeline
        # ==================================================

        logger.info(
            "Submitting drift detection pipeline..."
        )

        submitted_job = (
            ml_client.jobs.create_or_update(
                pipeline_job,
                experiment_name=args.experiment_name
            )
        )

        logger.info(
            f"Pipeline Submitted: "
            f"{submitted_job.name}"
        )

        # Future scheduled runs
        ml_client.schedules.begin_create_or_update(
            schedule
        ).result()

        # ==================================================
        # Stream Logs
        # ==================================================

        ml_client.jobs.stream(
            submitted_job.name
        )

        # ==================================================
        # Retrieve Outputs
        # ==================================================

        completed_job = ml_client.jobs.get(
            submitted_job.name
        )

        logger.info(
            "Pipeline completed successfully"
        )

        logger.info(
            "Drift report location: "
            f"{completed_job.outputs['drift_report'].path}"
        )

        logger.info(
            "Drift metrics location: "
            f"{completed_job.outputs['drift_metrics'].path}"
        )


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO
    )

    main()
