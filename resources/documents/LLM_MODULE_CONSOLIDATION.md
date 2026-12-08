# LLM Module Consolidation - Migration Guide

## Overview

The LLM module has been consolidated from multiple locations (inference, train, foundry) into a single shared location in `src/utils/`. This ensures:

- **Code reusability** across both training and inference workflows
- **Single source of truth** for LLM implementation with Decision-1.1 support
- **Easier maintenance** and consistent updates
- **Reduced duplication** of configuration and utility code

---

## Migration Summary

### Files Moved to `src/utils/`

| File | Purpose |
|------|---------|
| **llm.py** | Core LLM class with both OpenAI and Decision-1.1 support |
| **config.py** | Credential management for local development (marked as local-dev-only) |
| **llm_prompt.txt** | Prompt template for OpenAI mode (will be phased out with Decision-1.1) |

### Files Removed (Duplicates)

| Old Location | Reason |
|-------------|--------|
| `inference/llm.py` | Moved to utils/llm.py |
| `inference/config.py` | Moved to utils/config.py |
| `inference/llm_prompt.txt` | Moved to utils/llm_prompt.txt |
| `train/llm.py` | Moved to utils/llm.py (older version) |
| `train/llm_prompt.txt` | Moved to utils/llm_prompt.txt |

### Files Updated

| File | Change |
|------|--------|
| `inference/preprocess.py` | Updated import: `from early_crew_dispatch.utils import llm` |
| `train/preprocess.py` | Updated import: `from early_crew_dispatch.utils.llm import LLM` |
| `foundry/llm.py` | Converted to re-export wrapper for backward compatibility |

---

## New Import Patterns

### Inference Workflow

**Before:**
```python
from llm import LLM
```

**After:**
```python
from early_crew_dispatch.utils import llm

# Use as: llm.LLM()
```

Or direct import:
```python
from early_crew_dispatch.utils.llm import LLM
```

### Training Workflow

**Before:**
```python
from llm import LLM
```

**After:**
```python
from early_crew_dispatch.utils.llm import LLM
```

### Foundry Workflow

**Before (direct use):**
```python
from llm import LLM, NO_COMMENT
```

**After (re-export compatibility):**
```python
# Still works - foundry/llm.py re-exports from utils
from early_crew_dispatch.foundry.llm import LLM, NO_COMMENT
```

**Recommended:**
```python
# Direct import from utils
from early_crew_dispatch.utils.llm import LLM, NO_COMMENT
```

---

## Shared LLM Module Features

### LLM Class Constructor

```python
LLM(
    prompt: str,
    endpoint: str,
    modelid: str,
    api_key: str,
    chunk_size: int = 100,
    max_requests: int = 10,
    openai_retries: int = 7,
    temperature: float = 0.0,
    max_completion_tokens: int = 300,
    top_p: float = 1.0,
    output_token_count_log_path: str = "do_not_log_output_tokens",
    # Decision-1.1 specific parameters
    decision_mode: bool = False,
    decision_endpoint: str = None,
    decision_model: str = "Decision-1.1",
    decision_api_key: str = None
)
```

### Mode Selection

- **OpenAI Mode (default):** `decision_mode=False`
  - Uses traditional LLM prompting with OpenAI API
  - Generates free-form JSON responses
  - Requires: `prompt`, `endpoint`, `modelid`, `api_key`

- **Decision-1.1 Mode:** `decision_mode=True`
  - Uses structured questions with Decision-1.1 API
  - Returns probabilities instead of text
  - Requires: `decision_endpoint`, `decision_model`, `decision_api_key`
  - Optional: Can load credentials from environment via `config.get_decision_config()`

### Core Methods

```python
# Main entry point
llm_instance.prompt_llm(text_col: pd.Series, index: int = 0) -> str

# Get response content (handles routing between modes)
llm_instance.get_llm_response_content(context: str) -> str

# Convert Decision-1.1 results to JSON format
llm_instance.convert_decision_to_json_response(decision_results: dict, explanation: str = "") -> str
```

---

## Configuration Module

### Location
`src/utils/config.py`

### Purpose
Credential management for local development. In production, credentials are injected by Azure ML/container environment variables.

### Key Functions

```python
# Load Decision-1.1 configuration from environment or .env file
config = config.get_decision_config()
# Returns: {'endpoint': str, 'api_key': str, 'model': str}

# Validate HTTPS endpoint URLs
config.validate_endpoint_url(url: str) -> bool

# Setup .env file in .gitignore
config.setup_gitignore_env_file()
```

### Local Development Setup

```bash
# Create .env file with:
LLM_ENDPOINT=https://your-endpoint.services.ai.azure.com
LLM_API_KEY=your-api-key
LLM_MODEL_ID=Decision-1.1
```

**Important:** This .env file is LOCAL-ONLY and should never be committed.

---

## Decision-1.1 Integration

### Questions Dictionary

Located in `utils/llm.py` → `LLM._build_questions_dict()` method

```python
{
    "pole_on_ground": {"type": "noul", "instructions": "..."},
    "pole_broken_or_snapped": {"type": "noul", "instructions": "..."},
    "did_vehicle_hit_pole": {"type": "noul", "instructions": "..."},
    "wire_on_vehicle": {"type": "noul", "instructions": "..."},
    "make_safe_team_requested": {"type": "noul", "instructions": "..."},
    "911_call": {"type": "noul", "instructions": "..."},
    "intersection_blocked": {"type": "noul", "instructions": "..."},
    "multiple_damage_points": {"type": "noul", "instructions": "..."},
    "outage": {"type": "noul", "instructions": "..."},
    "pred_crew_needed": {"type": "noul", "instructions": "..."}
}
```

### API Response Handling

Decision-1.1 returns probabilities (0-1) for each question. These are automatically converted to boolean values using a 0.5 threshold:

- Probability ≥ 0.5 → `True`
- Probability < 0.5 → `False`

The `convert_decision_to_json_response()` method formats these into the same JSON structure as OpenAI mode for seamless pipeline compatibility.

---

## Testing

### Unit Tests Location
`tests/test_llm.py` (50+ test cases)

### Test Coverage

✅ **OpenAI Mode**
- Request/response handling
- Error handling (rate limits, auth errors)
- Token usage tracking
- Parallel processing

✅ **Decision-1.1 Mode**
- Request building (structured questions)
- Probability to boolean conversion
- Response parsing and formatting
- Error handling (401, 403, network)

✅ **Backward Compatibility**
- Both modes return consistent JSON format
- Switching between modes doesn't break downstream code
- Configuration flexibility (env vars, .env file, direct parameters)

### Running Tests

```bash
pytest tests/test_llm.py -v
```

All tests use mocked responses (no real API calls needed for local testing).

---

## Migration Checklist

For projects using the LLM module:

- [ ] Update all imports to use `early_crew_dispatch.utils.llm`
- [ ] Update any config imports to use `early_crew_dispatch.utils.config`
- [ ] Verify local `.env` files are in .gitignore
- [ ] Test both OpenAI and Decision-1.1 modes
- [ ] Run full test suite to validate integration
- [ ] Review credential loading (should use environment variables or config module)

---

## Backward Compatibility

### Foundry Module

The `foundry/llm.py` module has been converted to a re-export wrapper that maintains backward compatibility:

```python
# This still works
from early_crew_dispatch.foundry.llm import LLM, NO_COMMENT
```

However, **new code should import directly from utils**:

```python
# Recommended for new code
from early_crew_dispatch.utils.llm import LLM, NO_COMMENT
```

---

## Troubleshooting

### Import Errors

**Error:** `ModuleNotFoundError: No module named 'llm'`

**Solution:** Use the full import path:
```python
from early_crew_dispatch.utils.llm import LLM
```

### Decision-1.1 Configuration Issues

**Error:** `Environment variable 'LLM_ENDPOINT' not found`

**Solution:** 
- Local dev: Create `.env` file with `LLM_ENDPOINT=...`
- Production: Inject via container environment variables

### Prompt Template Not Found

**Error:** `FileNotFoundError: llm_prompt.txt`

**Solution:** Update file path in LLM constructor:
```python
llm = LLM(
    prompt="...",  # Use inline prompt or load from utils
    # or
    # prompt=open("early_crew_dispatch/utils/llm_prompt.txt").read()
)
```

---

## Future Roadmap

### Phase 1: Current State
✅ Consolidated LLM module supporting both OpenAI and Decision-1.1
✅ Shared configuration and utilities
✅ 100% backward compatible

### Phase 2: When Decision-1.1 Validation Complete
- [ ] Deprecate OpenAI mode
- [ ] Remove `llm_prompt.txt` and prompt-based logic
- [ ] Simplify output format (remove nested "llm" key)
- [ ] Update downstream consumers

### Phase 3: Production Hardening
- [ ] Performance benchmarking
- [ ] Error handling refinements
- [ ] Monitoring and logging improvements
- [ ] Cost optimization analysis

---

## Questions & References

**Decision-1.1 Documentation:** [Microsoft Learn - Deploy Decision-1.1](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision)

**Implementation Guide:** See [IMPLEMENTATION_GUIDE.md](./IMPLEMENTATION_GUIDE.md)

**Corrections & Clarifications:** See [CORRECTIONS_AND_CLARIFICATIONS.md](./CORRECTIONS_AND_CLARIFICATIONS.md)
