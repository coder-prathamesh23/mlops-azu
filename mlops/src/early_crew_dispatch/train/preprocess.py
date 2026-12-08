"""
preprocess.py

Description:
    Loads historical outage-related datasets, performs data cleansing
    and feature engineering, determines crew involvement, enriches
    incident data using LLM-generated features, and produces a
    consolidated dataset for model training.
"""
import argparse
import functions
import random
import os
import logging
import numpy as np
import pandas as pd
import networkx as nx

from azure.identity import DefaultAzureCredential
from azureml.core import Workspace, Run
from sklearn.metrics import classification_report, confusion_matrix 

# Import shared LLM utilities from local llm module
# (located in same directory for Azure ML component isolation)
from llm import LLM

# =========================================================
# Setup and initialize Logger
# =========================================================
logger = logging.getLogger(__name__)

# General global variables
INC_ID = 'incidentuid'
OUTAGE_INCIDENTS = ['Outage', 'Crew1 - Outage']
START_DATE = '2025-01-01'
END_DATE = '2026-12-31'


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

# Fetch values from Azure Key Vault ---
vault_endpoint = get_vault_secret("FOUNDRY-ENDPOINT")
vault_model_id = get_vault_secret("FOUNDRY-DEPLOYMENT-NAME")
vault_api_key  = get_vault_secret("FOUNDRY-API-KEY")


# --- 2. Dynamically map them to OS Environment Variables ---
os.environ["LLM_ENDPOINT"] = vault_endpoint if vault_endpoint else ""
os.environ["LLM_MODEL_ID"] = vault_model_id if vault_model_id else ""
os.environ["LLM_API_KEY"]  = vault_api_key  if vault_api_key  else ""


def preprocess_incidents_data(incidents_hist_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Description:
        Performs preprocessing and filtering of historical incident data.
        This includes removing invalid records, excluding planned outages,
        filtering to outage incidents, removing specified storm events,
        applying date range restrictions, and removing duplicate incidents.

    Input:
        incidents_hist_raw (pd.DataFrame):
            Raw historical incidents dataset.

    Output:
        pd.DataFrame:
            Cleaned incidents dataset containing unique outage incidents
            within the configured date range.
    """

    # Clean the incidents dataframe
    incidents_hist = incidents_hist_raw.copy()

    # Remove incidents with no time history
    incidents_hist['create_time'] = pd.to_datetime(incidents_hist['create_time'], errors='coerce')
    incidents_hist = incidents_hist[(~incidents_hist['create_time'].isna())]

    # Remove incidents with scheduled outages
    incidents_hist = incidents_hist[incidents_hist['is_planned'] == False]

    # Keep only outage incidents
    incidents_hist = incidents_hist[incidents_hist['type'].isin(OUTAGE_INCIDENTS)]

    # Remove bomb cyclone incidents
    bc_start_date = '2024-11-19'
    bc_end_date = '2024-11-26'

    incidents_hist = incidents_hist[~(
                                    (incidents_hist['create_time'].between(bc_start_date, bc_end_date, inclusive='both'))
                                    &
                                    (incidents_hist['stormname']!="None")
                                    )]

    # Remove incidents before ADMS transfer
    incidents_hist = incidents_hist[(
                                    (incidents_hist['create_time'].between(START_DATE, END_DATE, inclusive='both'))
                                    )]
    logger.debug(f"Describe incidents_hist.create_time : {incidents_hist.create_time.describe()}")

    # Remove duplicate incidents
    incidents_hist = incidents_hist.drop_duplicates(subset='incidentuid', keep='last')
    assert incidents_hist[INC_ID].is_unique, 'Historical incidents are not unique!'

    return incidents_hist


def preprocess_status_data(status_hist_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Description:
        Performs preprocessing of historical status data by filtering
        relevant outage incidents, removing cancelled records, converting
        date columns to datetime format, and applying date range filters.

    Input:
        status_hist_raw (pd.DataFrame):
            Raw historical status dataset.

    Output:
        pd.DataFrame:
            Cleaned status dataset prepared for downstream processing.
    """

    # Clean the status dataframe
    status_hist = status_hist_raw.copy()

    # Filter to only historical incidents that weren't cancelled
    status_hist = status_hist[
                                (status_hist['source'] == 'Historical') &
                                (status_hist['cancelled'].isna()) &
                                (status_hist['incident_type'].isin(OUTAGE_INCIDENTS))
                            ]

    # Convert necessary columns to date columns
    date_cols = ['new', 'cancelled', 'dispatched', 'field_completed', 'closed', 'archived']
    for d in date_cols:
        status_hist[d] = pd.to_datetime(status_hist[d])

    # Filter to date range
    status_hist = status_hist[
                                status_hist['new'].between(START_DATE, END_DATE, inclusive='both')
                            ]
    logger.debug(f"status_hist shape : {status_hist.shape}")
    return status_hist


def preprocess_crews_data(crews_hist_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Description:
        Processes historical crew data and creates indicators used to
        identify incidents involving external or non-PSE crews.

    Input:
        crews_hist_raw (pd.DataFrame):
            Raw historical crew dataset.

    Output:
        pd.DataFrame:
            Crew dataset with additional derived crew-related features.
    """

    crews_hist = crews_hist_raw.copy()
    # What proportion of crew jobs were outside contractors?
    x = crews_hist.crew_company_name.notna()
    y = crews_hist.crew_company_name != 'PSE'
    crews_hist['foreign_crew'] = x & y
    logger.debug(f"foreign_crew value_counts : {crews_hist.foreign_crew.value_counts()}")
    return crews_hist


def preprocess_problems_data(problems_hist_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Description:
        Performs preprocessing of historical problem data. Currently acts
        as a placeholder for future problem-specific transformations.

    Input:
        problems_hist_raw (pd.DataFrame):
            Raw historical problem dataset.

    Output:
        pd.DataFrame:
            Problem dataset prepared for downstream processing.
    """

    problems_hist = problems_hist_raw.copy()
    return problems_hist


# def load_data(hist_incidents_data_path: str, hist_status_data_path: str, hist_crews_data_path: str, hist_problems_data_path: str):
def load_data(data_folder: str):
    """
    Description:
        Loads and standardizes the historical incident, status, crew,
        and problem datasets from the specified input folder.

    Input:
        data_folder (str):
            Directory containing the source CSV files required for
            preprocessing.

    Output:
        tuple:
            incidents_hist_raw (pd.DataFrame):
                Historical incident dataset.

            status_hist_raw (pd.DataFrame):
                Historical status dataset.

            crews_hist_raw (pd.DataFrame):
                Historical crew dataset.

            problems_hist_raw (pd.DataFrame):
                Historical problem dataset.
    """

    incidents_hist_raw = functions.format_columns(
        pd.read_csv(
            os.path.join(data_folder, "Historical_Incident.csv"),
            encoding_errors='replace',
            on_bad_lines='skip'
        )
    )
    logger.info("Loaded incident data successfully")

    status_hist_raw = functions.format_columns(
        pd.read_csv(
            os.path.join(data_folder, "Historical_Status.csv")
        )
    )
    logger.info("Loaded status data successfully")

    crews_hist_raw = functions.format_columns(
        pd.read_csv(
            os.path.join(data_folder, "Historical_Crew.csv")
        )
    )
    logger.info("Loaded crew data successfully")

    problems_hist_raw = functions.format_columns(
        pd.read_csv(
            os.path.join(data_folder, "Historical_Problem.csv"),
            encoding='latin1'
        )
    )
    logger.info("Loaded problem data successfully")

    return incidents_hist_raw, status_hist_raw, crews_hist_raw, problems_hist_raw


def determine_crew_involvement(i_df: pd.DataFrame, foreign_crew: pd.Index, incident_linked_matrix: nx.graph) -> list[bool]:
    """
    Description:
        Determines whether each incident required crew involvement based
        on direct crew assignment or relationships to linked incidents
        that required crews.

    Input:
        i_df (pd.DataFrame):
            Incident dataset indexed by incident identifier.

        foreign_crew (pd.Index):
            Collection of incident identifiers associated with external
            crew involvement.

        incident_linked_matrix (nx.Graph):
            Graph structure representing relationships among incidents.

    Output:
        listBoolean indicators identifying whether each incident required
            crew involvement.
    """

    linked_crew_involved = []
    for i in i_df.index:
        needs_crew = False
        # If incident itself needs crew
        if i in foreign_crew:
            needs_crew = True
        # If linked incident needs crew
        if i in incident_linked_matrix.nodes():
            linked = list(incident_linked_matrix.neighbors(i))
            needs_crew = foreign_crew.isin(linked).any()
        linked_crew_involved.append(needs_crew)
    return linked_crew_involved


def series_to_adjacency_nx(df):
    """
    Description:
        Converts incident relationship columns into a NetworkX graph
        representation, allowing linkage analysis between related
        incidents.

    Input:
        df (pd.DataFrame):
            DataFrame containing incident relationship fields such as
            linkedfrom_uic, linkedto_uic, and parentincidentid.

    Output:
        nx.DiGraph:
            Directed graph representing incident relationships.
    """

    # Create edge list from dataframe
    stacked = df.stack().dropna()
    stacked.index.names = ['source', 'column']

    # Expand all incidents
    edges_series = stacked.str.split(';').explode().str.strip()
    edges_series

    sources = edges_series.index.get_level_values('source')
    columns = edges_series.index.get_level_values('column')
    targets = edges_series.values

    # Linkedfrom_uic reverses link, from index incident to target
    reverse_columns = {'linkedfrom_uic'}
    is_reverse = np.isin(columns, list(reverse_columns))

    edge_sources = np.where(is_reverse, targets, sources)
    edge_targets = np.where(is_reverse, sources, targets)  # linkedfrom_uic
    edges = list(zip(edge_sources, edge_targets))

    # Create graph
    graph = nx.from_edgelist(edges, create_using=nx.DiGraph())

    return graph

def get_llm_output(args, hist_crews, hist_comments):
    """
    Description:
        Uses an LLM to analyze incident comments and generate structured
        prediction features. The resulting LLM-generated features are
        validated, transformed, and prepared for integration into the
        training dataset.

    Input:
        args (argparse.Namespace):
            Parsed command-line arguments containing LLM configuration
            settings and prompt location.

        hist_crews (pd.DataFrame):
            Dataset containing crew involvement information.

        hist_comments (pd.Series):
            Aggregated incident call comments used as input for LLM
            analysis.

    Output:
        pd.DataFrame:
            Dataset containing LLM-generated features and predictions
            indexed by incident identifier.
    """

    # Initialize LLM based on decision_mode
    if args.decision_mode:
        # Decision-1.1 mode: Get Bearer token using Azure Identity
        logger.info("Initializing LLM in Decision-1.1 mode")
        
        try:
            # Get Bearer token for Decision-1.1 API
            # Decision-1.1 uses https://ai.azure.com as the audience scope
            credential = DefaultAzureCredential()
            access_token = credential.get_token("https://ai.azure.com/.default").token
            logger.debug("Successfully obtained Bearer token for Decision API")
        except Exception as e:
            logger.error(f"Failed to obtain Bearer token: {e}")
            raise ValueError(f"Cannot authenticate with Decision API: {e}")
        
        preprocessing_llm = LLM(
            prompt=None,
            endpoint=None,
            modelid=None,
            api_key=None,
            chunk_size=args.llm_chunk_size,
            max_requests=args.llm_max_requests,
            openai_retries=args.llm_openai_retries,
            temperature=args.llm_temperature,
            max_completion_tokens=args.llm_max_completion_tokens,
            top_p=args.llm_top_p,
            output_token_count_log_path=args.output_token_count_log_path,
            decision_mode=True,
            decision_endpoint=os.getenv("LLM_ENDPOINT"),
            decision_access_token=access_token
        )
    else:
        # OpenAI mode: load prompt file and use standard LLM credentials
        logger.info("Initializing LLM in OpenAI mode")
        
        with open(args.llm_prompt_path, 'r') as prompt_file:
            formatted_prompt = prompt_file.read()
        logger.info(f"Loaded prompt from {args.llm_prompt_path}")
        
        preprocessing_llm = LLM(
            prompt=formatted_prompt,
            endpoint=os.getenv("LLM_ENDPOINT"),
            modelid=os.getenv("LLM_MODEL_ID"),
            api_key=os.getenv("LLM_API_KEY"),
            chunk_size=args.llm_chunk_size,
            max_requests=args.llm_max_requests,
            openai_retries=args.llm_openai_retries,
            temperature=args.llm_temperature,
            max_completion_tokens=args.llm_max_completion_tokens,
            top_p=args.llm_top_p,
            output_token_count_log_path=args.output_token_count_log_path,
            decision_mode=False
        )


    preprocessing_llm.analysis(hist_comments, True)
    llm_preds = hist_crews.merge(preprocessing_llm.results.reset_index().set_index(INC_ID), how="left", left_on=INC_ID, right_index=True).set_index(INC_ID)
    llm_preds = llm_preds[~llm_preds.index.duplicated(keep='first')].reset_index()

    # Clean the data types
    l_df = llm_preds[llm_preds.pred_crew_needed.notna()]
    bool_cols = ['pred_crew_needed', 'pred_crew_explanation',
        'llm.pole_on_ground',
        'llm.pole_broken_or_snapped',
        'llm.did_vehicle_hit_pole', 'llm.wire_on_vehicle',
        'llm.make_safe_team_requested', 'llm.911_call',
        'llm.intersection_blocked',
        'llm.multiple_damage_points', 'crew_involved'
    ]

    # Use a dictionary to prevent SettingWithCopyWarning
    bool_col_dict = {}
    for b in bool_cols:
        bool_col_dict[b] = 'bool'
    l_df = l_df.astype(bool_col_dict)
    assert l_df["llm.pole_broken_or_snapped"].dtype == 'bool', 'Bool conversion for LLM columns failed'

    # Compare actual vs LLM predicted
    y = l_df["crew_involved"]
    y_pred = l_df["llm.pole_broken_or_snapped"]
    logger.debug(f"confusion_matrix : {confusion_matrix(y, y_pred)}")
    logger.debug(f"classification_report : {classification_report(y, y_pred)}")

    # Set up LLM predictions for merge
    llm_df = llm_preds[['incidentuid', 'pred_crew_needed', 'pred_crew_explanation',
        'llm.pole_on_ground',
        'llm.pole_broken_or_snapped',
        'llm.did_vehicle_hit_pole', 'llm.wire_on_vehicle',
        'llm.make_safe_team_requested', 'llm.911_call',
        'llm.intersection_blocked',
        'llm.multiple_damage_points'
                    ]].set_index(INC_ID)

    return llm_df

def parse_args():
    """
    Description:
        Parses command-line arguments used to configure preprocessing,
        data locations, LLM settings, and output destinations.

    Input:
        None.
        Values are supplied through command-line parameters.

    Output:
        argparse.Namespace:
            Namespace containing all parsed preprocessing arguments.
    """

    parser = argparse.ArgumentParser("preprocessing")

    # Data arguments
    # parser.add_argument("--hist_incidents_data_path", type=str, required=True)
    # parser.add_argument("--hist_status_data_path", type=str, required=True)
    # parser.add_argument("--hist_crews_data_path", type=str, required=True)
    # parser.add_argument("--hist_problems_data_path", type=str, required=True)
    # parser.add_argument("--final_preprocessed_data_path", type=str, required=True)
    parser.add_argument("--data_folder", type=str, required=True)
    parser.add_argument("--output_data_path", type=str, required=True)

    # LLM access arguments
    parser.add_argument("--key_vault_url", type=str, default=None)
    
    # LLM mode selection
    parser.add_argument("--decision_mode", type=bool, default=True, 
                        help="Use Decision-1.1 model (True) or standard OpenAI LLM (False)")
    
    # Prompt file (only used for non-decision mode)
    parser.add_argument("--llm_prompt_path", type=str, default="llm_prompt.txt",
                        help="Path to prompt template (not used when decision_mode=True)")

    # Optional LLM arguments
    parser.add_argument("--llm_chunk_size", type=int, default=100)
    parser.add_argument("--llm_max_requests", type=int, default=10)
    parser.add_argument("--llm_openai_retries", type=int, default=7)
    parser.add_argument("--llm_temperature", type=float, default=0.0)
    parser.add_argument("--llm_max_completion_tokens", type=int, default=300)  # Should be at least 81 to get a valid JSON without an explanation.
    parser.add_argument("--llm_top_p", type=int, default=1)
    parser.add_argument("--output_token_count_log_path", type=str, default="NO_OUTPUT_TOKEN_COUNT_LOGGING")

    return parser.parse_args()


def main(args):
    """
    Description:
        Executes the end-to-end preprocessing workflow. This includes
        loading source datasets, cleaning and transforming data,
        determining crew involvement, generating LLM-derived features,
        merging processed datasets, and creating the final dataset used
        for model training.

    Input:
        args (argparse.Namespace):
            Parsed command-line arguments containing data locations,
            output paths, and LLM configuration parameters.

    Output:
        None.
        The final processed dataset is saved to the specified output
        location for downstream training components.
    """

    # Load historical data
    incidents_hist_raw, status_hist_raw, crews_hist_raw, problems_hist_raw = load_data(
        # hist_incidents_data_path=args.hist_incidents_data_path,
        # hist_status_data_path=args.hist_status_data_path,
        # hist_crews_data_path=args.hist_crews_data_path,
        # hist_problems_data_path=args.hist_problems_data_path,
        args.data_folder
    )
    incidents_hist = incidents_hist_raw.copy()

    # Create linked graph
    i_df = incidents_hist.set_index(INC_ID)
    linked = i_df[["linkedfrom_uic", "linkedto_uic", "parentincidentid"]]
    incident_linked_matrix = series_to_adjacency_nx(linked)

    # Preprocess data
    incidents_hist = preprocess_incidents_data(incidents_hist_raw)
    status_hist = preprocess_status_data(status_hist_raw)
    crews_hist = preprocess_crews_data(crews_hist_raw)
    problems_hist = preprocess_problems_data(problems_hist_raw)

    # Set indexes for each dataframe (incidents index set above)
    s_df = status_hist.set_index(INC_ID)
    i_df = i_df[i_df.index.isin(s_df.index)] # Filter out cancelled incidents
    c_df = crews_hist.set_index(INC_ID)
    p_df = problems_hist.set_index(INC_ID)

    # identify unique incidents that need outside crews
    crew_incidents = c_df.groupby(level=0)['foreign_crew'].any().fillna(False)
    assert crew_incidents.index.is_unique, "incidents are not unique!"
    foreign_crew = crew_incidents[crew_incidents].index # FULL LIST OF INCIDENTS THAT NEED CREWS

    # Calculate whether an incident or its linked incidents need crews
    i_df["crew_involved"] = determine_crew_involvement(i_df, foreign_crew, incident_linked_matrix)
    logger.debug(f"i_df crew_involved value_counts : {i_df['crew_involved'].value_counts()}")
    logger.debug(f"Total Number of Unique Incidents: {len(i_df)}")
    logger.debug(f"Total Number of Unique Incidents that require a crew: {i_df.crew_involved.sum()}")

    # identify unique incidents that have call comments
    incidents_comments = p_df.groupby(level=0)['callcomment'].any()
    assert incidents_comments.index.is_unique, "incidents are not unique!"
    hist_df = i_df.merge(p_df, on=INC_ID, how='left') # 1:1:many
    logger.debug(f"Total crew involved : {hist_df.crew_involved.sum()}") # only contains outage events
    logger.debug(f"Dataproblem value counts : {hist_df.dataproblem.value_counts()}")

    # all incidents with no crew info are marked false
    hist_df['crew_involved'] = hist_df['crew_involved'].fillna(False) 
    logger.debug(f"Crew involved value counts : {hist_df.crew_involved.value_counts()}")

    # working with devicenamelist
    pattern = r'\d{6}-\d{6}'
    hist_df['grid_numbers'] = hist_df['devicenamelist'].fillna('').str.findall(f'({pattern})')
    hist_df['gnum_devicenamelist'] = [g[0] if len(g) > 0 else None for g in hist_df['grid_numbers']] # Grab first grid number

    # Clean the hist data
    hist_df["callcomment"] = hist_df["callcomment"].fillna('')

    # Prepare the comments and crew data for LLM
    hist_comments = hist_df.groupby(level=INC_ID)["callcomment"].agg('\n'.join)
    hist_crews = hist_df[["crew_involved"]].reset_index()

    # prevents over-calling the llm
    # hist_comments = hist_comments.head(20)

    # Have the LLM process the call comments into JSON-format data
    # The outputs are stored within the LLM class object's 'results' attribute

    # Call when needed
    logger.info("Callng LLM!!!")
    llm_df = get_llm_output(args, hist_crews, hist_comments)
    hist_df = hist_df.merge(llm_df, how="left", left_index=True, right_index=True)

    logger.info("Execution Successful!!!")


    # Save the final dataset for use in the training process
    hist_df.to_csv(args.output_data_path)

    logger.info(f"Saved final data output to {args.output_data_path}")
    

if __name__ == "__main__":
    
    args = parse_args()
    
    logging.basicConfig(
        level=logging.INFO
    )

    main(args)



