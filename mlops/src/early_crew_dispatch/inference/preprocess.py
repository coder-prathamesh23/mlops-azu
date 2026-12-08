"""
preprocess.py

Description:
    Extracts outage incident data from Microsoft Fabric OneLake,
    performs inference-time data preprocessing, enriches incidents
    using LLM-generated features, standardizes model input data types,
    and produces a model-ready dataset for batch scoring.
"""
import argparse
import io
import json
import logging
import pandas as pd
import numpy as np
import polars as pl
from polars_deltalake import scan_delta

from azure.identity import ClientSecretCredential, DefaultAzureCredential
from azure.storage.filedatalake import DataLakeServiceClient
from azureml.core import Workspace, Run

# Import shared LLM utilities from local llm module
# (located in same directory for Azure ML component isolation)
import llm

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
LLM_ENDPOINT = get_vault_secret("FOUNDRY-ENDPOINT")
LLM_MODEL_ID = get_vault_secret("FOUNDRY-DEPLOYMENT-NAME")
LLM_API_KEY = get_vault_secret("FOUNDRY-API-KEY")

# =========================================================
# Dynamically map them to OS Environment Variables
# =========================================================
os.environ["AZ_TENANT_ID"] = AZ_TENANT_ID if AZ_TENANT_ID else ""
os.environ["AZ_CLIENT_ID"] = AZ_CLIENT_ID if AZ_CLIENT_ID else ""
os.environ["AZ_CLIENT_SECRET"]  = AZ_CLIENT_SECRET  if AZ_CLIENT_SECRET  else ""
os.environ["LLM_ENDPOINT"] = LLM_ENDPOINT if LLM_ENDPOINT else ""
os.environ["LLM_MODEL_ID"] = LLM_MODEL_ID if LLM_MODEL_ID else ""
os.environ["LLM_API_KEY"]  = LLM_API_KEY  if LLM_API_KEY  else ""

# =========================================================
# Get from OS Environment Variables
# =========================================================
AZ_TENANT_ID = os.getenv("AZ_TENANT_ID")
AZ_CLIENT_ID = os.getenv("AZ_CLIENT_ID")
AZ_CLIENT_SECRET = os.getenv("AZ_CLIENT_SECRET")
LLM_ENDPOINT = os.getenv("LLM_ENDPOINT")
LLM_MODEL_ID = os.getenv("LLM_MODEL_ID")
LLM_API_KEY = os.getenv("LLM_API_KEY")

# =========================================================
# SET ENV DEPENDENT VARIABLES
# =========================================================
if ENV_PREFIX == "QA-SP2":
    fabric_workspace_name = "QA-MLOPS"
    fabric_workspace_id = "b4df2920-bad3-46c3-972b-b72a192d0bcd"
    fabric_read_lakehouse_name = "outage_gold_lh"
    fabric_lakehouse_id = "8cd4d8d7-60a8-4965-9ef9-ee77738a7ee4"
 
elif ENV_PREFIX == "PROD-SP2":
    fabric_workspace_name = "PROD-MLOPS"
    fabric_workspace_id = "9ba4f7a7-1b7a-441a-a14e-d1fae90f3587"
    fabric_read_lakehouse_name = "outage_gold_lh"
    fabric_lakehouse_id = "8407bbb6-5d3a-493b-9a92-c5664aeba1fa"

# =========================================================
# Delta Table Reader Function
# =========================================================
def read_fabric_delta_table(
    tenant_id: str,
    client_id: str,
    client_secret: str,
    workspace_id: str,
    lakehouse_id: str,
    table_path: str
) -> pd.DataFrame:
    """
    Read a Fabric Delta table stored in OneLake.

    Heavily dependent on the polars-deltalake repository,
    which is maintained by a single developer.
    https://github.com/ion-elgreco/polars-deltalake/tree/main/python/src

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

    Returns
    -------
    pd.DataFrame
    """

    logger.info("Pulling data from Fabric...")

    # Compare to today's date
    today = pd.Timestamp.now(tz='America/Los_Angeles').date()

    polars_query = (
        scan_delta(
            f"abfss://{workspace_id}@onelake.dfs.fabric.microsoft.com/{lakehouse_id}/Tables/{table_path}",
            storage_options={
                "tenant_id": tenant_id,
                "client_id": client_id,
                "client_secret": client_secret,
                "use_fabric_endpoint": "true"
            }
        ).filter(pl.col("last_updated_date") == pl.lit(today))
    )

    logger.info("Delta Scan completed. Collecting and Transforming to Pandas DataFrame...")
    df = polars_query.collect().to_pandas()

    if df.empty:
        raise ValueError(
            f"No Fabric rows found for Pacific publication date {today}. "
            "The source may be empty or its publication may be stale."
            "Please check with the Data Engineering Team, or view the table in Fabric."
        )

    return df 

def preprocess_data(incidents):
    """
    Description:
        Performs preprocessing and filtering of outage incidents
        prior to inference. This includes datetime handling,
        status filtering, outage filtering, column standardization,
        and incident identifier preparation.
        Naive timeofchange values represent America/Los_Angeles
        wall-clock time; aware values retain their represented instant.
        Missing, malformed, and ambiguous/nonexistent DST timestamps
        are logged and excluded before the timezone-aware Pacific
        lookback filter, which measures one elapsed hour across DST.

    Input:
        incidents (pd.DataFrame):
            Raw incident dataset extracted from Fabric.

    Output:
        pd.DataFrame:
            Filtered and standardized incident dataset indexed
            by incident identifier.

    Raises:
        ValueError:
            Nonempty input contains no usable timeofchange values.
    """
    # --- 1. Parse source timestamps without assigning a timezone -----------------
    local_timezone = 'America/Los_Angeles'
    raw_time = incidents['timeofchange']
    if pd.api.types.is_datetime64_any_dtype(raw_time):
        parsed_time = raw_time
    else:
        # Preserve per-value offsets without mixed-timezone batch inference.
        parsed_time = raw_time.map(
            lambda value: pd.to_datetime(value, format='mixed', errors='coerce')
        )

    # --- 2. Normalize naive and aware values to timezone-aware Pacific time ------
    if isinstance(parsed_time.dtype, pd.DatetimeTZDtype):
        normalized_time = parsed_time.dt.tz_convert(local_timezone)
    elif pd.api.types.is_datetime64_any_dtype(parsed_time):
        normalized_time = (
            parsed_time.dt.tz_localize(
                local_timezone, ambiguous='NaT', nonexistent='NaT'
            )
        )
    else:
        # Mixed naive/aware values must not assign UTC to Pacific wall clocks.
        naive = parsed_time.map(
            lambda value: pd.notna(value) and value.tzinfo is None
        )
        normalized_time = pd.to_datetime(
            parsed_time.where(~naive), utc=True
        ).dt.tz_convert(local_timezone).copy()
        normalized_time.loc[naive] = (
            pd.to_datetime(parsed_time.loc[naive]).dt.tz_localize(
                local_timezone, ambiguous='NaT', nonexistent='NaT'
            )
        )

    # --- 3. Report timestamp failures before excluding unusable rows -------------
    missing_count = int(raw_time.isna().sum())
    parse_failed = int((raw_time.notna() & parsed_time.isna()).sum())
    localization_failed = int((parsed_time.notna() & normalized_time.isna()).sum())
    usable_count = int(normalized_time.notna().sum())
    logger.info(
        "timeofchange normalization: rows=%d source_dtype=%s "
        "naive_timezone=America/Los_Angeles "
        "target_timezone=America/Los_Angeles parser=mixed "
        "missing=%d parse_failed=%d dst_localization_failed=%d usable=%d",
        len(incidents), raw_time.dtype, missing_count, parse_failed,
        localization_failed, usable_count,
    )
    if missing_count or parse_failed or localization_failed:
        logger.warning(
            "Excluding unusable timeofchange values: missing=%d parse_failed=%d "
            "dst_localization_failed=%d",
            missing_count, parse_failed, localization_failed,
        )
    if len(incidents) and not usable_count:
        logger.error(
            "No usable timeofchange values in nonempty input: rows=%d",
            len(incidents),
        )
        raise ValueError("No usable timeofchange values after normalization")

    incidents = incidents.copy()
    incidents['timeofchange'] = normalized_time
    incidents = incidents.dropna(subset=['timeofchange'])

    # --- 4. Filter to the last elapsed hour in Pacific time -----------------------
    LOOKBACK = pd.Timedelta(hours=1)

    now_local = pd.Timestamp.now(tz=local_timezone)
    cutoff_local = now_local - LOOKBACK

    mask = incidents['timeofchange'] >= cutoff_local
    logger.info(
        "timeofchange filter: now_local=%s cutoff_local=%s min_local=%s max_local=%s "
        "retained=%d rejected=%d",
        now_local, cutoff_local, incidents['timeofchange'].min(),
        incidents['timeofchange'].max(), int(mask.sum()),
        len(incidents) - int(mask.sum()),
    )
    logger.info(f"after time filter ({LOOKBACK}): {int(mask.sum())}")

    # --- 5. Restrict to eligible incident and outage statuses ---------------------
    mask &= incidents['status_value'].isin(['New', 'Dispatched'])
    logger.info(f"after status_value: {int(mask.sum())}")

    mask &= incidents['incidentcodes'].isin(['Outage', 'IS Trouble'])
    logger.info(f"after incidentcodes: {int(mask.sum())}")

    mask &= incidents['outagerecord_status'].isin(['NoOutage', 'NotRestored'])
    logger.info(f"after outagerecord_status: {int(mask.sum())}")

    inc = incidents[mask]

    logger.info(f"Rows after filtering: {len(inc)}")

    # --- 6. Standardize output columns and set the incident identifier index -----
    drop_cols = [
    	'incidenthazards_mrid', 
        'outagerecord_psrtype', 
        'callsnumber', 
        'troublecode', 
        'last_updated_date', 
        'outagerecord_isplanned'
    ]
    inc = inc.drop(drop_cols, axis=1)
 
    inc.rename(columns = {
            "mrid":"incidentuid",
            "incidenthazards_type": "problemtype",
            "outagerecord_name": "devicenamelist",
            "outagerecord_customercount": "customercount",
            "circuits": "circuit_name",
            "region": "region_name"
            
        },
        inplace = True
    )
    inc = inc.set_index("incidentuid")

    logger.info(f"Prep Results Index name: {inc.index.name}")
    logger.info(f"Prep Results Columns: {inc.columns.tolist()}")

    return inc


def postprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Description:
        Standardizes feature data types required by the Early
        Crew Dispatch model. Converts columns to consistent
        boolean, categorical, and integer formats prior to
        prediction.

    Input:
        df (pd.DataFrame):
            Dataset prepared for model scoring.

    Output:
        pd.DataFrame:
            Dataset containing standardized feature types.
    """

    categorical_cols = [
        "createtype",
        "problemtype",
        "region_name"
    ]

    integer_cols = [
        "priority",
        "affectedcustomers"
    ]

    boolean_cols = [
        "pred_crew_needed",
        "llm.pole_on_ground",
        "llm.pole_broken_or_snapped",
        "llm.did_vehicle_hit_pole",
        "llm.wire_on_vehicle",
        "llm.make_safe_team_requested",
        "llm.911_call",
        "llm.intersection_blocked",
        "llm.multiple_damage_points",
        "has_comment",
        "multiple_equipment_damage"
    ]

    bool_mapping = {
        "True": True,
        "False": False,
        "true": True,
        "false": False,
        "Y": True,
        "N": False,
        "Yes": True,
        "No": False
    }

    # Handle integer columns
    for col in integer_cols:
        if col in df.columns:
            df[col] = (
                pd.to_numeric(df[col], errors="coerce")
                .fillna(0)
                .astype("int64")
            )

    # Handle boolean columns
    for col in boolean_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .replace(bool_mapping)
                .fillna(False)
                .astype(bool)
            )

    
    # Handle categorical columns
    for col in categorical_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype("object")
                .fillna("None")
                .astype("category")
            )

    return df

def call_llm(inc):
    """
    Description:
        Calls the configured LLM endpoint to analyze outage call
        comments and generate structured prediction features.
        The resulting features are merged with incident data and
        transformed into a model-ready dataset.

    Input:
        inc (pd.DataFrame):
            Preprocessed incident dataset indexed by incident
            identifier.

    Output:
        pd.DataFrame:
            Dataset enriched with LLM-generated features and
            engineered attributes required by the prediction
            model.
    """

    # =========================================================
    # Initialize LLM client in Decision-1.1 mode
    # =========================================================
    # Decision-1.1 uses structured API with Bearer token auth
    # Get Bearer token using Azure Identity
    logger.info("Initializing LLM in Decision-1.1 mode")
    
    try:
        credential = DefaultAzureCredential()
        # Decision-1.1 uses https://ai.azure.com as the audience scope
        access_token = credential.get_token("https://ai.azure.com/.default").token
        logger.debug("Successfully obtained Bearer token for Decision API")
    except Exception as e:
        logger.error(f"Failed to obtain Bearer token: {e}")
        raise ValueError(f"Cannot authenticate with Decision API: {e}")
    
    ai = llm.LLM(
        prompt=None,  # Decision mode doesn't use prompt
        endpoint=None,  # Not used in decision mode
        modelid=None,  # Not used in decision mode
        api_key=None,  # Not used in decision mode
        decision_mode=True,  # Use Decision-1.1 API
        decision_endpoint=LLM_ENDPOINT,  # Decision endpoint from key vault
        decision_access_token=access_token  # Bearer token from Azure Identity
    )

    # Create a unique row-level merge key
    ai_preds = ai.analysis(
        inc["outagerecord_callcomments"],
        new=True
    )
    
    # =========================================================
    # Merge LLM predictions with incident data
    # =========================================================
    # ai_preds.index = inc.index
    # inc = inc.join(ai_preds, how="left")
    

    # Verify both dataframes have the same number of rows
    assert len(inc) == len(ai_preds)
    
    # Append columns side-by-side
    inc = pd.concat([inc, ai_preds], axis=1)


    inc["has_comment"] = inc["outagerecord_callcomments"].notna()

    rename_cols = {'incident_hazards_type': 'problemtype'}
    inc = inc.rename(rename_cols, axis=1)

    # Date Features
    inc["createddatetime"] = pd.to_datetime(inc["createddatetime"])
    inc["month"] = inc.createddatetime.dt.month
    inc["hour"] = inc.createddatetime.dt.hour

    # Equipment Features
    inc["devicenamelist"] = inc["devicenamelist"].fillna("None")
    inc["multiple_equipment_damage"] = inc["devicenamelist"].str.split(";").str.len() > 1

    # String -> Categorical 
    string_cols = inc.select_dtypes(include=['string']).columns
    inc[string_cols] = inc[string_cols].fillna("None").astype('category')

    # Categorical variables
    cat_vars = [
        "region_name",
        "createtype",
        "problemtype",
        "stormname",
        "circuit_name",
        "substation",
        "priority",
    ]
    for c in cat_vars:
        if c in inc.columns:
            inc[c] = pd.Categorical(inc[c])


    inc["has_comment"] = (
        inc["outagerecord_callcomments"]
        .fillna("")
        .str.strip()
        .ne("")
    )
    
    inc["llm_preds"] = np.where(~inc["has_comment"], 0, 1)
    inc["createtype"] = "PhoneCallCreated"
    inc["createtype"] = inc["createtype"].astype("category")
    inc["substation"] = inc["circuit_name"].str.split("-").str[0]

    date_cols = inc.select_dtypes(include=['datetime64[ns]']).columns

    return inc


def main(args):
    """
    Description:
        Executes the end-to-end inference preprocessing workflow.
        This includes loading outage incidents from Microsoft
        Fabric, validating source data, preprocessing incidents,
        generating LLM-derived features, standardizing feature
        data types, and producing a model-ready dataset for
        downstream scoring.

    Input:
        args (argparse.Namespace):
            Parsed command-line arguments containing output
            dataset configuration.

    Output:
        None.
        Generates and saves the final inference dataset
        required by the scoring component.
    """
    try:
        # =========================================================
        # Load incident data from Fabric
        # =========================================================
        logger.info("="*80)
        logger.info("Starting data extraction...")

        parameters = json.loads(args.parameters)
        incidents = read_fabric_delta_table(
            tenant_id=AZ_TENANT_ID,
            client_id=AZ_CLIENT_ID,
            client_secret=AZ_CLIENT_SECRET,
            workspace_id=fabric_workspace_id,
            lakehouse_id=fabric_lakehouse_id,
            table_path=parameters.get("fabric_read_table_path")
        )

        logger.info(f"data shape :  {incidents.shape}")

        # Data Filtering for bad data
        incidents['createddatetime_parsed'] = pd.to_datetime(
            incidents['createddatetime'],
            errors='coerce'
        )
        
        incidents = incidents[incidents['createddatetime_parsed'].notna()].copy()
        
        # Optional: replace original column
        incidents['createddatetime'] = incidents['createddatetime_parsed']
        incidents.drop(columns=['createddatetime_parsed'], inplace=True)
        
        # Assertions for data extraction
        assert incidents is not None, "Data extraction failed: incidents is None"
        assert isinstance(incidents, pd.DataFrame), "Data extraction failed: incidents is not a DataFrame"
        assert len(incidents) > 0, "Data extraction failed: no incidents found"
        assert 'createddatetime' in incidents.columns, "Data extraction failed: 'create_time' column missing"
        # assert 'incidentuid' in incidents.columns, "Data extraction failed: 'incidentuid' column missing"
        logger.info(f"Data extraction successful: {len(incidents)} incidents extracted")
        
        # =========================================================
        # Preprocess incident data
        # =========================================================
        logger.info("Starting data preprocessing...")
        processed_incidents = preprocess_data(incidents)
        
        # Assertions for preprocessing
        assert processed_incidents is not None, "Preprocessing failed: processed_incidents is None"
        assert isinstance(processed_incidents, pd.DataFrame), "Preprocessing failed: processed_incidents is not a DataFrame"
        assert len(processed_incidents) >= 0, "Preprocessing failed: negative length"
        assert processed_incidents.index.name == 'incidentuid', "Preprocessing failed: index should be 'incidentuid'"
        

        # =========================================================
        # Keeping below code for future use if needed
        # =========================================================
        # if len(processed_incidents) == 0:
        #     error_msg = (
        #         "No incidents remain after preprocessing filters. "
        #         "Stopping pipeline execution because there is no data to score."
        #     )
        #     logger.error(error_msg)
        #     raise ValueError(error_msg)
        
        # logger.info(f"Preprocessing successful: {len(processed_incidents)} incidents after filtering")
          
        # Handle the known No incidents error gracefully
        if incidents.shape[0] != 0 and len(processed_incidents) == 0:            
            logger.warning(f"Graceful bypass triggered")
            with open(os.path.join(args.skip_flag, "status.txt"), "w") as f:
                f.write("True")

            with open(os.path.join(args.output_data, "status.txt"), "w") as f:
                f.write("True")    
            sys.exit(0)

        else:
            with open(os.path.join(args.skip_flag, "status.txt"), "w") as f:
                f.write("False")
        logger.info(f"Preprocessing successful: {len(processed_incidents)} incidents after filtering")

        
        # =========================================================
        # Generate LLM features
        # =========================================================
        logger.info("Starting LLM analysis...")
        llm_results = call_llm(processed_incidents)

        logger.info(f"Total LLM Results: {len(llm_results)} ")
      
        logger.info("LLM Results Index name:", llm_results.index.name)
        logger.info("LLM Results Columns:", llm_results.columns.tolist())


        # Assertions for LLM
        assert llm_results is not None, "LLM analysis failed: llm_results is None"
        assert isinstance(llm_results, pd.DataFrame), "LLM analysis failed: llm_results is not a DataFrame"
        # assert len(llm_results) == len(processed_incidents), "LLM analysis failed: row count mismatch"
        
        # Check for required LLM columns
        required_llm_cols = ["customercount", "createtype", "problemtype", "priority", 
                           "circuit_name", "region_name", "month", "hour", "multiple_equipment_damage"]
        missing_cols = [col for col in required_llm_cols if col not in llm_results.columns]
        assert len(missing_cols) == 0, f"LLM analysis failed: missing required columns: {missing_cols}"

        logger.info(f"All columns : { llm_results.columns}")
        
        logger.info(f"LLM analysis successful: {len(llm_results)} incidents processed")
        #=======================================
        # Structuring the columns required as per model for prediction
        #=======================================
        llm_results = llm_results.reset_index()
        required_columns = [
            'incidentuid', 'createtype', 'priority', 'problemtype', 'affectedcustomers',
            'region_name', 'pred_crew_needed', 'llm.pole_on_ground', 'llm.pole_broken_or_snapped', 
            'llm.did_vehicle_hit_pole', 'llm.wire_on_vehicle', 'llm.make_safe_team_requested', 
            'llm.911_call', 'llm.intersection_blocked', 'llm.multiple_damage_points', 'has_comment',
            'month', 'hour', 'multiple_equipment_damage'
        ]

        llm_results.rename(
            columns = {
                "outagerecord_unrestoredcustomercount":"affectedcustomers"
            }, 
            inplace = True
        )
        llm_results = llm_results[required_columns]
        # =========================================================
        # Standardize feature data types
        # =========================================================
        logger.info("="*80)
        logger.info("Data Postprocessing started!!!")
        llm_results = postprocess_data(llm_results)
        logger.info("Data Postprocessing completed!!!")
        logger.info("Saving Postprocessed data!!!")
        logger.info("="*80)
        
        # =========================================================
        # Save final inference dataset
        # =========================================================
        output_file_path = os.path.join(args.output_data, "processed_inference_data.parquet")
        llm_results.to_parquet(output_file_path, index=False)
        logger.info(f"Data saved successfully at {output_file_path}!!!")
    except Exception:
        logger.exception("Inference preprocessing failed")
        raise

def parse_args():
    """
    Description:
        Parses command-line arguments required for inference
        preprocessing.

    Input:
        None.
        Values are supplied through command-line parameters.

    Output:
        argparse.Namespace:
            Namespace containing output dataset configuration.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--parameters",
        required=True,
        type=str,
        help="Model parameters"
    )

    parser.add_argument(
        "--output_data",
        required=True,
        type=str,
        help="Output Data Path"
    )

    parser.add_argument(
        "--skip_flag",
        required=True,
        type=str,
        help="Step skip flag"
    )

    return parser.parse_args()

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO
    )
    args = parse_args()
    main(args)
