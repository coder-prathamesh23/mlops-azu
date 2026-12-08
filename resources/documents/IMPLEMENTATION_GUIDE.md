# Decision-1.1 LLM Migration - Implementation Guide

## Overview

This document provides a comprehensive guide for implementing and understanding the Decision-1.1 LLM migration. It consolidates architecture, design decisions, and implementation details for Phases 1-3.

**Current Status:** Phases 1B-2 ✅ Complete | Phase 3 ⏳ Ready for Implementation

---

## Architecture at a Glance

```
┌─────────────────────────────────────────┐
│   Existing LLM Pipeline (Unchanged)     │
│  preprocess.py → LLM.analysis()        │
└──────────────────┬──────────────────────┘
                   │
         ┌─────────┴──────────┐
         │                    │
         ▼                    ▼
   ┌──────────────┐    ┌────────────────────┐
   │  OpenAI LLM  │    │  Decision-1.1 LLM  │
   │   (Current)  │    │  (New - Phase 3)   │
   └──────────────┘    └────────────────────┘
                              │
                    ┌─────────┴──────────┐
                    │                    │
                    ▼                    ▼
         ┌────────────────────┐  ┌──────────────┐
         │ DecisionAPIClient  │  │   Config     │
         │ (Phase 2)          │  │   (Phase 1B) │
         │                    │  │              │
         │ - Request builder  │  │ - Env vars   │
         │ - Response parser  │  │ - .env file  │
         │ - Prob→Bool conv   │  │ - Validation │
         └──────────┬─────────┘  └──────────────┘
                    │
                    │ urllib.request
                    │
                    ▼
         ┌────────────────────────┐
         │  Decision-1.1 API      │
         │  (Private Endpoint)    │
         └────────────────────────┘
```

---

## What's Been Built (Phases 1B-2)

### Phase 1B: Config Module
**File:** `mlops/src/early_crew_dispatch/inference/config.py` (200 lines)

Purpose: Secure credential management for local development.

**Key Functions:**
- `get_decision_config()` - Load endpoint, API key, model from environment
- `load_env_file()` - Load from .env file (local dev only)
- `validate_endpoint_url()` - Validate HTTPS URLs
- `setup_gitignore_env_file()` - Auto-add .env to .gitignore

**Important:** This module is for LOCAL DEVELOPMENT ONLY. In production, credentials are injected by Azure ML/container. No code changes needed - it works in both environments.

**Usage:**
```python
from config import get_decision_config
config = get_decision_config()
endpoint = config['endpoint']
api_key = config['api_key']
```

### Phase 2: DecisionAPIClient
**File:** `mlops/src/early_crew_dispatch/inference/llm.py` (new class added)

Purpose: Custom HTTP client for Decision-1.1 API (not OpenAI-compatible).

**Key Features:**
- Builds Decision-1.1 request format (state + 10 structured questions)
- Parses probability responses and converts to booleans (0.5 threshold)
- Handles errors (401 auth, 403 forbidden, network)
- Uses urllib (stdlib, no extra dependencies)

**Critical Architecture Decision:**
Decision-1.1 does NOT use system prompts or separate prompt files. The model specification comes entirely from the structured `_build_questions_dict()` method in llm.py. Each question includes its `type` ("noul" for yes/no) and `instructions` (the prompt). The `llm_prompt_decision.txt` file is **not needed** and has been removed.

**10 Questions Asked:**
1. pole_on_ground - Is a pole on the ground (not leaning)?
2. pole_broken_or_snapped - Is there a broken or snapped pole?
3. did_vehicle_hit_pole - Did a vehicle hit a pole?
4. wire_on_vehicle - Is there a wire on a vehicle?
5. make_safe_team_requested - Is a 'make safe team' requested?
6. 911_call - Did this call originate from 911?
7. intersection_blocked - Is a road/intersection blocked by heavy object?
8. multiple_damage_points - Are there multiple damage points?
9. outage - Is there an outage?
10. pred_crew_needed - Is a foreign crew needed? (direct decision from model)

**Probability Conversion:**
- Threshold: 0.5
- Probability >= 0.5 → True
- Probability < 0.5 → False

**Integration Method:**
`LLM.convert_decision_to_json_response()` - Converts Decision results to pipeline-compatible JSON format with crew dispatch logic.

**Crew Dispatch Logic:**
Crew needed if ANY:
- Pole on ground
- Pole broken/snapped
- Wire on vehicle
- Make-safe team requested
- 911 call AND intersection blocked
- Multiple damage points AND (pole on ground OR wire on vehicle)

---

## Decision-1.1 API Contract

### Request Format
```json
{
  "model": "Decision-1.1",
  "state": "incident comment text",
  "questions": {
    "question_key": {
      "type": "noul",
      "instructions": "question text"
    }
  }
}
```

### Response Format
```json
{
  "model": "Decision-1.1",
  "answers": {
    "question_key": {
      "type": "noul",
      "noul": 0.95
    }
  },
  "usage": {
    "prompt_tokens": 500,
    "completion_tokens": 100
  }
}
```

**Note:** `noul` = probability (0.0-1.0), not text generation like OpenAI

---

## Testing

### Unit Tests
Located in `tests/`:
- `test_config.py` - 15 tests for credential management
- `test_decision_client.py` - 20+ tests for Decision API client

All use mocked responses - **no endpoint access needed** for local development.

**Run Tests:**
```bash
cd mlops
python -m pytest tests/test_config.py tests/test_decision_client.py -v
```

**Result:** 35+ tests passing ✅

### Local Development (No Endpoint Needed)
- Unit tests: ✅ Full coverage
- Request building: ✅ Tested
- Response parsing: ✅ Tested
- Error handling: ✅ Tested
- Probability conversion: ✅ Tested

### Integration Testing (Needs Endpoint)
- Real API calls: ⏳ Wait for Phase 4
- 20-30 synthetic test cases: ⏳ Wait for endpoint access
- Accuracy validation: ⏳ Wait for endpoint access

---

## Phase 3: LLM Integration (Ready to Implement)

**Objective:** Add Decision-1.1 mode to existing LLM class while maintaining OpenAI backward compatibility.

**Implementation Steps:**

1. **Add decision_mode parameter to LLM.__init__()**
   - Accept `decision_mode=False` (default, uses OpenAI)
   - Accept `decision_endpoint`, `decision_api_key`, `decision_model` (optional)
   - Initialize DecisionAPIClient if decision_mode=True

2. **Create routing logic in get_llm_response_content()**
   - Branch to `_get_decision_response()` or `_get_openai_response()`
   - Both return JSON string in same format

3. **Implement _get_decision_response()**
   - Call DecisionAPIClient.call_decision_api()
   - Convert results to JSON using convert_decision_to_json_response()

4. **Extract existing logic to _get_openai_response()**
   - Move current OpenAI implementation here
   - No changes to behavior

5. **Test both modes**
   - OpenAI mode: backward compatible
   - Decision mode: works with Decision API
   - Both output same JSON format

**Timeline:** ~2 hours

**Benefits:**
- Both modes coexist in same codebase
- Zero breaking changes
- Can A/B test if desired
- Smooth migration path

---

## Security Implementation

### Local Development
- .env file for credentials (auto-gitignored)
- Credentials from environment variables (priority)
- Never hardcoded

**Local Setup:**
```bash
# Option 1: Environment variables
$env:DECISION_ENDPOINT = "https://your-endpoint"
$env:DECISION_1.1_API_KEY = "your-api-key"

# Option 2: .env file
echo DECISION_ENDPOINT=https://your-endpoint > .env
echo DECISION_1.1_API_KEY=your-api-key >> .env
```

### Production Deployment
- No .env files needed
- Credentials injected by Azure ML / container
- Same code (config.py handles both)
- No code changes required

### Security Guarantees
✓ No hardcoded secrets anywhere
✓ API keys never logged or exposed
✓ HTTPS-only for all API calls
✓ 30-second timeout protection
✓ Error messages never expose credentials

---

## Code Quality

| Metric | Status |
|--------|--------|
| PEP 8 Compliance | ✅ |
| Type Hints | ✅ |
| Docstrings | ✅ |
| Unit Tests | ✅ 35+ tests |
| Test Coverage | ✅ Comprehensive |
| Security Audit | ✅ Passed |
| External Dependencies | ✅ None (stdlib only) |

---

## File Structure

### Source Code
```
mlops/src/early_crew_dispatch/inference/
├── config.py                 (Local dev credential management)
├── llm.py                    (DecisionAPIClient + LLM integration)
├── llm_prompt_decision.txt   (Decision-1.1 prompt)
├── preprocess.py             (Unchanged)
├── postprocess.py            (Unchanged)
└── score.py                  (Unchanged)
```

### Tests
```
tests/
├── test_config.py            (Config module: 15 tests)
├── test_decision_client.py   (DecisionAPIClient: 20+ tests)
└── test_early_crew_dispatch_preprocess.py (Existing)
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **DecisionAPIClient in llm.py** | Modular but contained, no circular imports |
| **urllib, not SDK** | Decision-1.1 not OpenAI-compatible, urllib is stdlib |
| **0.5 probability threshold** | Standard statistical threshold, balanced for dispatch |
| **Config for local dev only** | Production uses Azure ML injection, same code works both |
| **Backward compatible** | Existing OpenAI mode unchanged, both coexist |

---

## Common Questions

**Q: Can I run tests without the endpoint?**  
A: Yes! All 35+ tests use mocked responses. No real API calls needed.

**Q: Will existing OpenAI LLM code break?**  
A: No. Default behavior is unchanged. Set `decision_mode=True` to use Decision-1.1.

**Q: When can we go to production?**  
A: After Phase 3 implementation + Phase 4 integration testing. ~8 hours total.

**Q: Do I need to change config.py for production?**  
A: No. Same code works - credentials just come from container environment instead of .env.

**Q: Why is config.py local dev only?**  
A: Production credentials are sensitive infrastructure secrets managed by DevOps via Key Vault/container. Code doesn't change, just credential source.

---

## Next Steps

1. ✅ Understand architecture (you're reading it)
2. 👉 Code review: config.py and llm.py
3. 👉 Follow PHASE_3_IMPLEMENTATION_GUIDE.md for implementation
4. 👉 Run tests: `python -m pytest tests/test_*.py -v`
5. 👉 When endpoint available: Follow PRIVATE_ENDPOINT_SETUP.md

---

## Resources

- **Implementation:** PHASE_3_IMPLEMENTATION_GUIDE.md
- **Setup:** PRIVATE_ENDPOINT_SETUP.md
- **Quick Reference:** PRIVATE_ENDPOINT_QUICK_REF.md
- **Testing:** PHASE_1A_INSTRUCTIONS.md
- **Navigation:** README.md

---

**Current Status:** Phases 1B-2 ✅ Complete | Phase 3 Ready for Implementation
