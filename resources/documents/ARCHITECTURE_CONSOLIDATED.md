# MLOps LLM Module Architecture - Consolidated View

## Directory Structure After Migration

```
mlops/src/
├── utils/                              # ← SHARED UTILITIES
│   ├── llm.py                         # ✅ Unified LLM class (OpenAI + Decision-1.1)
│   ├── config.py                      # ✅ Credential management (local dev)
│   ├── llm_prompt.txt                 # ✅ OpenAI prompt template (phasing out)
│   ├── score.py
│   ├── register_*.py
│   └── create_batch_endpoint.py
│
├── early_crew_dispatch/
│   ├── inference/                      # INFERENCE PIPELINE
│   │   ├── preprocess.py              # ✅ Uses utils.llm for enrichment
│   │   ├── postprocess.py
│   │   └── score.py
│   │
│   ├── train/                          # TRAINING PIPELINE
│   │   ├── preprocess.py              # ✅ Uses utils.llm for enrichment
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── register.py
│   │   ├── functions.py
│   │   └── model_card_utils.py
│   │
│   ├── foundry/                        # BACKWARD COMPATIBILITY WRAPPER
│   │   ├── llm.py                     # ✅ Re-exports from utils.llm
│   │   └── llm_prompt.txt
│   │
│   └── drift_detection/
│       └── drift_detection.py
│
└── config.yaml
```

---

## Data Flow: From Raw Incidents to Predictions

```
┌─────────────────────────────────────────────────────────────────┐
│                    RAW INCIDENT DATA                            │
│         (From Azure Fabric OneLake or historical DB)            │
└────────────────────────┬────────────────────────────────────────┘
                         │
        ┌────────────────┴────────────────┐
        │                                 │
        ▼                                 ▼
   ┌─────────────┐              ┌──────────────┐
   │   TRAINING  │              │  INFERENCE   │
   │  PIPELINE   │              │   PIPELINE   │
   └────┬────────┘              └──────┬───────┘
        │                              │
        │  train/preprocess.py         │  inference/preprocess.py
        │  - Load data                 │  - Extract from OneLake
        │  - Feature engineering       │  - Clean & standardize
        │                              │
        └──────────┬────────────────────┘
                   │
                   │  Both use: early_crew_dispatch.utils.llm.LLM
                   │            (Unified module with OpenAI + Decision-1.1)
                   │
                   ▼
        ┌──────────────────────┐
        │   LLM ENRICHMENT     │
        │  (utils/llm.py)      │
        │                      │
        │ OpenAI Mode:         │
        │  - Prompt template   │
        │  - JSON output       │
        │                      │
        │ Decision-1.1 Mode:   │
        │  - Structured Qs     │
        │  - Probabilities     │
        │  - Custom HTTP       │
        └──────┬───────────────┘
               │
        ┌──────┴──────────────────────────┐
        │                                 │
        ▼                                 ▼
   ┌─────────────┐              ┌──────────────┐
   │   TRAINING  │              │   SCORING    │
   │  train.py   │              │ score.py     │
   │  - Tune     │              │ - Batch      │
   │  - Register │              │ - Register   │
   └─────────────┘              └──────────────┘
        │                              │
        └──────────┬───────────────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │  PREDICTIONS &       │
        │  CREW DISPATCH       │
        └──────────────────────┘
```

---

## LLM Module - Dual Mode Support

### Decision Architecture

```
┌───────────────────────────────────────────────────────────────┐
│                        LLM CLASS                              │
│            (early_crew_dispatch.utils.llm.LLM)                │
├───────────────────────────────────────────────────────────────┤
│                                                               │
│  __init__(...)                                                │
│    ├─ decision_mode: bool (default=False)                    │
│    ├─ OpenAI params: endpoint, modelid, api_key, prompt      │
│    └─ Decision params: decision_endpoint, decision_api_key   │
│                                                               │
│  prompt_llm(text_col, index)                                 │
│    └─ Main entry point for LLM enrichment                    │
│                                                               │
│  get_llm_response_content(context)                           │
│    ├─ if decision_mode:                                       │
│    │   └─ _get_decision_response()                           │
│    │       ├─ Build structured questions                     │
│    │       ├─ Call Decision-1.1 API                          │
│    │       └─ Parse probabilities → booleans                 │
│    │                                                           │
│    └─ else:                                                   │
│        └─ _get_openai_response()                             │
│            ├─ Build prompt + context                         │
│            ├─ Call OpenAI API                                │
│            └─ Parse JSON response                            │
│                                                               │
│  convert_decision_to_json_response(results)                  │
│    └─ Format Decision API response to match OpenAI format    │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

### Output Format (Both Modes Compatible)

```json
{
  "pred_crew_needed": true,
  "pred_crew_explanation": "Crew needed due to incident severity",
  "llm": {
    "pole_on_ground": true,
    "pole_broken_or_snapped": false,
    "did_vehicle_hit_pole": false,
    "wire_on_vehicle": true,
    "make_safe_team_requested": false,
    "911_call": true,
    "intersection_blocked": true,
    "multiple_damage_points": true,
    "outage": true
  }
}
```

---

## Workflow Integration Points

### Training Workflow

```python
# train/preprocess.py
from early_crew_dispatch.utils.llm import LLM

# Initialize with OpenAI (default)
llm_client = LLM(
    prompt=prompt_text,
    endpoint=os.getenv("LLM_ENDPOINT"),
    modelid=os.getenv("LLM_MODEL_ID"),
    api_key=os.getenv("LLM_API_KEY")
)

# Enrich training data with LLM features
enriched_data = data.apply(
    lambda comment: llm_client.prompt_llm(comment),
    axis=1
)

# Output: DataFrame ready for train.py with LLM features
```

### Inference Workflow

```python
# inference/preprocess.py
from early_crew_dispatch.utils import llm

# Initialize with Decision-1.1 (optional)
llm_client = llm.LLM(
    endpoint=os.getenv("LLM_ENDPOINT"),
    modelid=os.getenv("LLM_MODEL_ID"),
    api_key=os.getenv("LLM_API_KEY"),
    decision_mode=True,  # ← Switch to Decision-1.1
    decision_endpoint=os.getenv("DECISION_ENDPOINT"),
    decision_api_key=os.getenv("DECISION_API_KEY")
)

# Enrich inference data with LLM features
enriched_data = data.apply(
    lambda comment: llm_client.prompt_llm(comment),
    axis=1
)

# Output: DataFrame ready for score.py with LLM features
```

---

## Configuration Management

### Location & Purpose
`early_crew_dispatch/utils/config.py`

**Local Development Only** - Credentials in production come from Azure container environment variables.

### Environment Variable Mapping

| Env Variable | Purpose | Source |
|-------------|---------|--------|
| `LLM_ENDPOINT` | OpenAI endpoint URL | Azure Key Vault |
| `LLM_MODEL_ID` | OpenAI deployment name | Azure Key Vault |
| `LLM_API_KEY` | OpenAI API key | Azure Key Vault |
| `DECISION_ENDPOINT` | Decision-1.1 endpoint | Azure Key Vault |
| `DECISION_API_KEY` | Decision-1.1 API key | Azure Key Vault |

### Local Development (.env File)

```bash
# Create: mlops/.env (auto-added to .gitignore)
LLM_ENDPOINT=https://your-openai-endpoint.openai.azure.com
LLM_MODEL_ID=your-deployment-name
LLM_API_KEY=your-openai-api-key
DECISION_ENDPOINT=https://your-decision-endpoint.services.ai.azure.com
DECISION_API_KEY=your-decision-api-key
```

### In Azure ML Pipeline

Environment variables are injected by the container/job definition. No .env file needed.

---

## Module Responsibilities

### utils/llm.py - Core LLM Logic
- ✅ LLM class for both OpenAI and Decision-1.1
- ✅ DecisionAPIClient for custom Decision API communication
- ✅ Request/response formatting
- ✅ Error handling and retry logic
- ✅ Token usage tracking
- ✅ Parallel processing support

### utils/config.py - Credential Management
- ✅ Load credentials from environment variables
- ✅ Load credentials from .env file (local dev)
- ✅ Validate endpoint URLs
- ✅ Setup .gitignore for .env file

### utils/llm_prompt.txt - Prompt Template
- ✅ System prompt for OpenAI mode
- ⏳ To be phased out when Decision-1.1 fully replaces OpenAI

### inference/preprocess.py - Inference Enrichment
- ✅ Imports LLM from utils
- ✅ Enriches incidents with crew decision features
- ✅ Outputs model-ready dataset

### train/preprocess.py - Training Data Preparation
- ✅ Imports LLM from utils
- ✅ Enriches historical incidents with LLM features
- ✅ Outputs training-ready dataset

### foundry/llm.py - Backward Compatibility
- ✅ Re-exports all classes from utils/llm.py
- ✅ Maintains existing import paths
- ✅ Deprecation path documented

---

## Migration Verification

### Pre-Migration State
```
❌ llm.py duplicated in: inference/, train/, foundry/
❌ config.py only in: inference/
❌ No shared utilities location
❌ Import inconsistency between workflows
```

### Post-Migration State
```
✅ Single llm.py in: utils/
✅ Single config.py in: utils/
✅ Both train and inference use same LLM code
✅ Consistent imports: from early_crew_dispatch.utils.llm import LLM
✅ Backward compatibility maintained via foundry/llm.py re-export
✅ Ready for Decision-1.1 deployment to both workflows
```

---

## Testing Strategy

### Unit Tests
- Location: `tests/test_llm.py` (50+ test cases)
- Coverage: Both OpenAI and Decision-1.1 modes
- Mocked responses: No real API calls needed locally

### Integration Tests
- Train pipeline: Verify train/preprocess.py imports and uses LLM
- Inference pipeline: Verify inference/preprocess.py imports and uses LLM
- Mode switching: Verify both modes produce compatible output

### End-to-End Tests
- Full training workflow with LLM enrichment
- Full inference workflow with LLM enrichment
- Performance benchmarking between modes

---

## Deployment Notes

### Local Development
```bash
# Install dependencies (if not already)
pip install -r requirements.txt

# Create .env file with credentials
cp .env.example .env
# Edit .env with your endpoint/API key

# Run tests to verify setup
pytest tests/test_llm.py -v
```

### Azure ML Pipeline
```bash
# Credentials injected by container environment
# No .env file needed
# Just update code imports and re-run pipeline
```

### Production (Decision-1.1 Mode)
```bash
# Update pipeline configuration to set decision_mode=True
# Inject Decision-1.1 endpoint and API key via Azure ML secrets
# Deploy and monitor performance
```

---

## Future Enhancements

1. **Decision-1.1 Validation**: Complete Phase 4 integration testing
2. **Mode Deprecation**: Remove OpenAI mode once Decision-1.1 validated
3. **Output Simplification**: Flatten JSON structure (remove "llm" nested key)
4. **Performance**: Benchmark both modes, optimize batch processing
5. **Monitoring**: Add metrics collection for model quality and cost
