import argparse
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient
from azure.ai.ml import load_environment

# =========================================================
# ARGUMENTS
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subscription_id", type=str, required=True)
    parser.add_argument("--resource_group", type=str, required=True)
    parser.add_argument("--workspace", type=str, required=True)
    parser.add_argument("--env_name", type=str, default="mlops-env")
    parser.add_argument("--env_version", type=str, default="2")
    parser.add_argument("--env_path", type=str, required=True)
    return parser.parse_args()


# =========================================================
# MAIN
# =========================================================
def main():
    args = parse_args()
    credential = DefaultAzureCredential()

    # =====================================================
    # ML CLIENT (workspace-scoped dynamically)
    # =====================================================
    ml_client = MLClient(
        credential=credential,
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace
    )

    # =====================================================
    # LOAD ENVIRONMENT YAML
    # =====================================================
    env = load_environment(
            source=args.env_path
        )

    # Override name/version from pipeline (important for CI/CD control)
    env.name = args.env_name
    env.version = args.env_version

    # =====================================================
    # REGISTER ENVIRONMENT
    # =====================================================
    registered_env = ml_client.environments.create_or_update(env)
    print(
        f"Registered environment: "
        f"{registered_env.name}:{registered_env.version}"
    )

if __name__ == "__main__":
    main()
