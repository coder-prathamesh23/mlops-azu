import argparse
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient
from azure.ai.ml import load_component


# =========================================================
# ARGUMENTS
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subscription_id", type=str, required=True)
    parser.add_argument("--resource_group", type=str, required=True)
    parser.add_argument("--workspace", type=str, required=True)
    parser.add_argument("--component_root", type=str, required=True)
    return parser.parse_args()


# =========================================================
# MAIN
# =========================================================
def main():

    args = parse_args()

    # =====================================================
    # AML CLIENT (dynamic workspace)
    # =====================================================
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace
    )

    # =====================================================
    # COMPONENT PATHS (relative to repo root)
    # =====================================================

    component_paths = [
        # TRAINING COMPONENTS
        f"{args.component_root}/components/early_crew_dispatch/train/preprocess.yaml",
        f"{args.component_root}/components/early_crew_dispatch/train/train.yaml",
        f"{args.component_root}/components/early_crew_dispatch/train/evaluate.yaml",
        f"{args.component_root}/components/early_crew_dispatch/train/register.yaml",

        # INFERENCE COMPONENTS
        f"{args.component_root}/components/early_crew_dispatch/inference/preprocess.yaml",
        f"{args.component_root}/components/early_crew_dispatch/inference/score.yaml",
        f"{args.component_root}/components/early_crew_dispatch/inference/postprocess.yaml",

        # DRIFT COMPONENTS
        f"{args.component_root}/components/early_crew_dispatch/drift_detection/drift_detection.yaml"   
    ]

    # =====================================================
    # REGISTER COMPONENTS
    # =====================================================
    for component_path in component_paths:
        print(f"\nLoading component: {component_path}")
        component = load_component(source=component_path)
        registered_component = ml_client.components.create_or_update(component)
        print(
            f"Registered component: "
            f"{registered_component.name}:{registered_component.version}"
        )

    print("\nAll components registered successfully")


if __name__ == "__main__":
    main()
