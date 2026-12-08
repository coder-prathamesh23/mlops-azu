# Phase 3: LLM Integration - Ready to Implement

## Overview
Phase 3 integrates Decision-1.1 with the existing LLM class while maintaining backward compatibility with OpenAI.

## Implementation Plan

### Step 1: Add Decision Mode to LLM Constructor
Modify the `LLM.__init__()` to accept optional Decision parameters:

```python
def __init__(
    self,
    prompt: str,
    endpoint: str,
    modelid: str,
    api_key: str,
    # Existing params...
    decision_mode: bool = False,  # NEW
    decision_endpoint: str = None,  # NEW
    decision_api_key: str = None,  # NEW
    decision_model: str = "Decision-1.1",  # NEW
    # ... rest of params
):
    # ... existing code ...
    
    self.decision_mode = decision_mode
    
    if decision_mode:
        # Initialize DecisionAPIClient
        from config import get_decision_config
        
        # Use provided config or load from environment
        if decision_endpoint and decision_api_key:
            decision_config = {
                "endpoint": decision_endpoint,
                "api_key": decision_api_key,
                "model": decision_model
            }
        else:
            decision_config = get_decision_config()
        
        self.decision_client = DecisionAPIClient(**decision_config)
    else:
        self.decision_client = None
```

### Step 2: Create Decision Prompt Handler
Add method to load Decision-specific prompt:

```python
def _load_decision_prompt(self):
    """
    Load Decision-1.1 specific prompt from llm_prompt_decision.txt
    """
    # Load prompt from file
    # Return structured prompt for Decision API
```

### Step 3: Modify `get_llm_response_content()`
Add branching logic for Decision vs OpenAI:

```python
def get_llm_response_content(self, context: str):
    """
    Query LLM - routes to Decision-1.1 or OpenAI based on mode
    """
    if self.decision_mode:
        return self._get_decision_response(context)
    else:
        return self._get_openai_response(context)

def _get_decision_response(self, context: str):
    """Call Decision-1.1 API"""
    try:
        decision_results = self.decision_client.call_decision_api(context)
        json_response = self.convert_decision_to_json_response(
            decision_results,
            explanation=""  # Could be enhanced
        )
        return json_response
    except Exception as e:
        logger.error(f"Decision API call failed: {e}")
        raise

def _get_openai_response(self, context: str):
    """Call OpenAI API (existing code)"""
    # Existing get_llm_response_content logic
    # (renamed from original method)
```

### Step 4: Update `prompt_llm()` Method
No changes needed - it calls `get_llm_response_content()` which now handles both modes.

### Step 5: Ensure Backward Compatibility
- Default `decision_mode=False` → uses OpenAI
- Existing code continues to work unchanged
- Both modes can coexist in same pipeline

---

## Implementation Checklist

- [ ] Add decision parameters to LLM.__init__()
- [ ] Add decision_client initialization logic
- [ ] Create _get_decision_response() method
- [ ] Create _get_openai_response() method (extract existing logic)
- [ ] Modify get_llm_response_content() to route between modes
- [ ] Test with decision_mode=False (OpenAI mode) - should work as before
- [ ] Test with decision_mode=True (Decision mode) - with mocked API
- [ ] Update existing tests to work with new structure
- [ ] Add tests for both modes running in parallel

---

## Testing Strategy

### Backward Compatibility Tests
```python
def test_llm_openai_mode_still_works():
    """Verify existing OpenAI LLM still works (decision_mode=False)"""
    llm = LLM(
        prompt="test",
        endpoint="https://openai.example.com",
        modelid="gpt-4",
        api_key="key",
        decision_mode=False  # Default
    )
    # Test that OpenAI mode works as before
```

### Decision Mode Tests
```python
@patch('urllib.request.urlopen')
def test_llm_decision_mode(mock_urlopen):
    """Verify Decision-1.1 mode works with mocked API"""
    llm = LLM(
        prompt="N/A",  # Not used in decision mode
        endpoint="N/A",  # Not used in decision mode
        modelid="N/A",  # Not used in decision mode
        api_key="N/A",  # Not used in decision mode
        decision_mode=True,
        decision_endpoint="https://test.example.com",
        decision_api_key="test-key"
    )
    # Mock Decision API response
    # Test that Decision mode works
```

### Integration Tests
```python
def test_llm_analysis_decision_mode():
    """Test full analysis() flow with Decision mode"""
    llm = LLM(..., decision_mode=True, ...)
    results = llm.analysis(sample_comments)
    # Verify results match expected format
```

---

## Configuration Options

### Option A: Config via Environment (Recommended)
```python
from config import get_decision_config

# Load from environment/config
config = get_decision_config()

llm = LLM(
    prompt="...",
    endpoint="...",
    modelid="...",
    api_key="...",
    decision_mode=True,
    decision_endpoint=config['endpoint'],
    decision_api_key=config['api_key'],
    decision_model=config['model']
)
```

### Option B: Explicit Parameters
```python
llm = LLM(
    prompt="...",
    endpoint="...",
    modelid="...",
    api_key="...",
    decision_mode=True,
    decision_endpoint="https://your-endpoint",
    decision_api_key="your-key",
    decision_model="Decision-1.1"
)
```

### Option C: Backward Compatible (Default)
```python
# Existing code - still works
llm = LLM(
    prompt="...",
    endpoint="https://openai.example.com",
    modelid="gpt-4",
    api_key="key"
    # decision_mode defaults to False
)
```

---

## Error Handling

Decision mode should handle:
- Missing Decision endpoint/API key → ValueError
- Decision API unavailable → ValueError with helpful message
- Invalid response format → ValueError with logging
- 401 auth errors → ValueError ("Invalid API key")
- 403 permission errors → ValueError ("Check private endpoint setup")
- Network errors → ValueError with retry hint

All errors should be caught and logged, with meaningful messages sent to caller.

---

## Logging

```python
logger.info(f"LLM initialized in {'Decision' if decision_mode else 'OpenAI'} mode")
logger.debug(f"Decision endpoint: {decision_endpoint}")
logger.debug(f"Decision model: {decision_model}")
# Don't log API keys!
```

---

## Prompt Handling

For Decision mode:
- Decision prompt is in `llm_prompt_decision.txt`
- Prompt includes system instructions for structured decision-making
- Prompt template should NOT use OpenAI-specific formatting
- Context is passed to Decision API, not via prompt substitution

For OpenAI mode:
- Existing `llm_prompt.txt` continues to work
- Prompt template uses `[[context]]` placeholder
- No changes needed

---

## Success Criteria for Phase 3

✅ LLM class accepts decision_mode parameter
✅ Decision mode initializes DecisionAPIClient correctly
✅ OpenAI mode works exactly as before (backward compatible)
✅ Both modes produce output in same JSON format
✅ Error handling works for both modes
✅ Unit tests cover both modes
✅ No changes needed to preprocess.py or other modules
✅ Code is production-ready

---

## Expected Timeline

- Reading and understanding: 15 min
- Implementation: 30-45 min
- Testing: 30-45 min
- Code review and fixes: 15-30 min

**Total: ~2 hours**

---

## Files to Modify

**Primary:**
- `llm.py` - Add decision mode branching logic

**No Changes Needed:**
- `config.py` - Already complete
- `preprocess.py` - Calls LLM through existing interface
- `postprocess.py` - Processes results, agnostic to source
- `score.py` - Scores results, agnostic to source

---

## Next Phase (Phase 4)

After Phase 3 is complete and tested:
1. Set up Decision endpoint access
2. Run 20-30 synthetic test cases
3. Validate 100% accuracy
4. Performance benchmarking
5. Production readiness validation

---

## Notes

- Phase 3 implementation can proceed WITHOUT endpoint access (uses mocked tests)
- Phase 3 is fully self-contained - no dependencies on other components
- Both LLM modes can run simultaneously (no conflicts)
- When ready for Phase 4, endpoint access will enable real integration testing

**Status: Ready to implement** ✅
