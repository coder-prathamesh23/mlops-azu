# Enterprise MLOps Platform
Welcome to the **Enterprise MLOps Platform**, a unified engineering framework designed to automate, scale, and monitor machine learning workflows. This repository provides a reusable engine to govern multi-model training, batch inference, and automated data/model drift monitoring natively within Azure ML and Azure DevOps.

---

## Introduction
In an enterprise environment, scaling machine learning requires moving away from isolated notebooks and transitioning toward standardized, repeatable pipelines. **The objective of this platform is to decouple engineering mechanics from data science experimentation.** 

### Core Pillars
* **Multi-Model Orchestration:** Drive training and inference for independent models from a single, centralized configuration file (`config.yml`).
* **Production-Grade Automation:** Abstract complex Azure ML  operations into reusable, parameterized Azure DevOps YAML templates.
* **Continuous Monitoring:** Embed automated feedback loops to continuously track data drift and model performance degradation post-deployment.
* **Separation of Concerns:** Helps you keep your code organized by maintaining separate directories.

---

## The Team

This platform is co-authored and maintained across distinct internal pillars to ensure robust system stability and continuous model evolution:

* **MLOps / Platform Engineering:** Infrastructure maintenance, DevOps pipeline management and core ML Pipelines architecture stability.
* **Data Science / AI Practitioners:** Feature engineering exploration, model experimentation and training/inference script development.
* **Data Engineering:** Upstream pipeline maintenance, source data delivery pipelines and validation of data asset ingestion.
* **Cloud Engineering:** Enterprise landing zone management, core Azure cloud infrastructure deployment, and baseline compute scaling governance.
* **Security Team:** Secure RBAC engineering controls, Key Vault secret and credential protection, and virtual network (VNet) isolation audits.

---


## Getting Started
Project documentations: [links]

---

## Repo Structure
```
mlops/
├── azure-pipelines.yml                    # Root ADO orchestrator file
├── README.md                              # Project onboarding and setup documentation
├── .gitignore                             # Stops local data/secrets from pushing to ADO Git
│
├── resources/                             # Architecture and Documentation
│   ├── architecture_diagrams/             # Cloud infrastructure & data flow visuals
│   └── documents/                         # Onboarding guides and enterprise specifications
│
├── mlops/                                 # Core Engineering Framework (Reusable Engine)
│   ├── components/                        # Step definitions (YAML)
│   │   ├── model_a/
│   │   └── model_b/
│   ├── environment/                       # Runtime environments
│   │   ├── model_a/
│   │   └── model_b/
│   ├── pipelines/                         # Generic Pipeline Engines
│   │   ├── training_pipeline.py           # Iterates through config.yml to trigger Azure ML training
│   │   └── inference_pipeline.py          # Iterates through config.yml to trigger Azure ML batch scoring
│   └── src/                               # Production Source Code
│       ├── config.yml                     # Global configuration file defining ALL models
│       ├── utils/                         # Shared utility functions and helper modules
│       ├── model_a/                       # Python scripts for Model A
│       │   ├── train/
│       │   │   └── preprocess.py, train.py, evaluate.py, register.py
│       │   └── inference/
│       │       └── preprocess.py, score.py, postprocess.py
│       └── model_b/                       # Python scripts for Model B
│           ├── train/
│           │   └── preprocess.py, train.py, evaluate.py, register.py
│           └── inference/
│               └── preprocess.py, score.py, postprocess.py
│
└── templates/                             # Reusable Azure DevOps Pipeline Stages/Steps
    ├── deploy_training_pipeline.yml
    ├── deploy_inference_pipeline.yml
    ├── deploy_batch_endpoint.yml
    ├── deploy_batch_endpoint_deployment.yml
    ├── register_assets.yml    
    └── etc
```

---

## Contribute
We welcome contributions to scale the core MLOps engine or onboard new enterprise models.

### Step-by-Step Contribution Process
1. **Create a Feature Branch:** Branch off `main` using standard naming conventions (`user/<username>/future-name` or `user/<username>/bug-name`).
2. **Isolate Sandbox Work:** Data Scientist develop the model prototypes inside `Fabric dev_workspace`. Never commit raw exploration notebooks to the production `mlops/src/` folder.
3. **Abstract to Production Scripts:** ML Engineer Transition  DS Notebook stable code into structured scripts (e.g., `preprocess.py`, `train.py`) under your dedicated model folder.
4. **Update the Configuration:** ML Engineer registers any new components, environmental variables, or parameters inside `mlops/src/config.yml`.

5. **Code update Workflow**:
 -> Refactor the Python scripts (e.g. mlops/src/early_crew_dispatch/train/preprocess.py or train.py).
 -> Bump the component versions: Update the version for any modified training or inference pipeline components in the components folder (for best practice, keep the versions aligned across the pipeline components).
 -> Register in configuration: Update the corresponding version parameters inside mlops/src/config.yaml to match the new component versions.

6. **Submit a Pull Request (PR):** Target the `pse-mlops-dev` branch. Ensure your PR passes all required build pipelines (and receives approval from at least one designated code owner, where applicable).







