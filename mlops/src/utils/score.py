"""
score.py

Description:
    Performs batch inference for the Early Crew Dispatch model.
    The script loads the registered MLflow/XGBoost model during
    endpoint initialization and generates predictions for each
    mini-batch received by the Azure ML Batch Endpoint.
"""

# =========================================================
# Import necessary libraries
# =========================================================
import os
import logging

import pandas as pd
import mlflow.xgboost

# =========================================================
# Setting up logger
# =========================================================
logger = logging.getLogger(__name__)

model = None


def find_mlmodel_path(model_dir):
    """
    Description:
        Searches the model directory and locates the folder
        containing the MLflow MLmodel file.

    Input:
        model_dir (str):
            Root directory where the model artifacts are stored.

    Output:
        str:
            Path to the folder containing the MLmodel file.

    Raises:
        FileNotFoundError:
            Raised when no MLmodel file can be found within
            the supplied model directory.
    """

    for root, dirs, files in os.walk(model_dir):
        if "MLmodel" in files:
            return root

    raise FileNotFoundError(
        f"Could not find MLmodel inside {model_dir}"
    )


def init():
    """
    Description:
        Initializes the Azure ML Batch Endpoint scoring service.
        This method is called once when the scoring container
        starts and is responsible for loading the MLflow/XGBoost
        model into memory for inference.

    Input:
        None.

    Output:
        None.
        Loads the trained model into the global model variable.
    """

    global model

    logger.info(
        "Initializing batch endpoint scoring service."
    )

    model_dir = os.environ["AZUREML_MODEL_DIR"]

    logger.info(
        f"Model directory: {model_dir}"
    )

    # =========================================================
    # Log model directory contents
    # =========================================================
    for root, dirs, files in os.walk(model_dir):
        logger.info(f"ROOT: {root}")
        logger.info(f"FILES: {files}")

    # =========================================================
    # Locate MLflow model
    # =========================================================
    mlmodel_path = find_mlmodel_path(
        model_dir
    )

    logger.info(
        f"MLmodel path: {mlmodel_path}"
    )

    logger.info(
        f"MLmodel contents: {os.listdir(mlmodel_path)}"
    )

    # =========================================================
    # Load model
    # =========================================================
    model = mlflow.xgboost.load_model(
        mlmodel_path
    )

    logger.info(
        "Model loaded successfully."
    )


def run(mini_batch):
    """
    Description:
        Performs batch inference against a collection of input
        parquet files provided by the Azure ML Batch Endpoint.
        Predictions and prediction probabilities are added to
        the input dataset and returned as a combined dataframe.

    Input:
        mini_batch (list):
            List of parquet file paths assigned to the current
            scoring batch.

    Output:
        pd.DataFrame:
            Combined dataframe containing original input data,
            predicted class labels, and prediction probabilities.
    """

    logger.info(f"MINI_BATCH = {mini_batch}")
    logger.info(f"MINI_BATCH COUNT = {len(mini_batch)}")

    batch_results = []

    # =========================================================
    # Process each file in the batch
    # =========================================================
    for file_path in mini_batch:
        logger.info(
            f"Processing file: {file_path}"
        )

        df = pd.read_parquet(
            file_path
        )

        logger.info(f"Input shape: {df.shape}")
        logger.info(f"Columns: {list(df.columns)}")
        logger.info(f"Dtypes:\n{df.dtypes}")

        incidentuid = df['incidentuid']
        feature_df = df.drop(['incidentuid'], axis=1).copy()

        # =========================================================
        # Generate predictions
        # =========================================================
        probabilities = model.predict_proba(
            feature_df
        )[:, 1]

        logger.info(
            f"Generated {len(probabilities)} predictions"
        )

        predictions = (
            probabilities > 0.5
        ).astype(int)

        # =========================================================
        # Build prediction output
        # =========================================================
        output_df = df.copy()

        output_df["prediction"] = predictions
        output_df["prediction_probability"] = probabilities

        batch_results.append(output_df)

    logger.info(
        f"Batch Results Count: {len(batch_results)}"
    )
    # =========================================================
    # Return combined results
    # =========================================================

    if not batch_results:
        logger.warning(
            "No prediction rows generated."
        )
        return pd.DataFrame()

    result = pd.concat(
        batch_results,
        ignore_index=True
    )

    logger.info(
        f"Returning {len(result)} rows"
    )
    

    logger.info("=" * 80)
    logger.info("FINAL RESULT DEBUG")
    logger.info("=" * 80)

    logger.info(
        f"Result shape: {result.shape}"
    )

    logger.info(
        f"Result columns: {list(result.columns)}"
    )

    logger.info(
        "Result dtypes:"
    )
    logger.info(result.dtypes)

    logger.info(
        "Result head:"
    )
    logger.info(result.head(5))

    logger.info(
        "First row as dict:"
    )
    logger.info(
        result.iloc[0].to_dict()
    )

    logger.info("=" * 80)

    # Verify how pandas would write the dataframe
    import tempfile

    debug_csv = tempfile.NamedTemporaryFile(
        suffix=".csv",
        delete=False
    ).name

    result.to_csv(
        debug_csv,
        index=False
    )

    logger.info("=" * 80)
    logger.info("PANDAS CSV PREVIEW")
    logger.info("=" * 80)

    with open(debug_csv, "r") as f:

        for i in range(5):

            line = f.readline()

            if not line:
                break

            logger.info(
                f"LINE {i}: {repr(line.rstrip())}"
            )

    logger.info("=" * 80)

    return result

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO
    )
