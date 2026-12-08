# Corrections and Clarifications - Decision-1.1 Implementation

## Date: [Current Session]
## Status: Phase 3 Completed with Final Corrections

---

## Changes Made

### 1. Question Specification Corrections

#### 1.1 Pole on Ground
**Before:** "Is a pole no longer standing, i.e. on the ground or unstable?"
**After:** "Is a pole on the ground (not leaning or unstable, but actually on the ground)?"
**Rationale:** Only poles actually on the ground count, not leaning poles. This prevents false positives and aligns with PSE's service categorization.

#### 1.2 911 Call
**Before:** "Did this call come from 911 or does it require 911?"
**After:** "Did this call originate from 911?"
**Rationale:** Only calls that actually originated from 911 should be flagged. Incidents that "require" 911 but didn't originate from it are handled differently.

### 2. Added Missing Questions

#### 2.1 Outage
**Question:** "Is there an outage?"
**Type:** noul (probability 0-1)
**Purpose:** Determines if incident involves a power outage. Critical for crew decision logic: **Non-outages do NOT need a crew.**

#### 2.2 Pred Crew Needed
**Question:** "Determine whether a situation is severe enough to require a foreign crew to be dispatched..."
**Type:** noul (probability 0-1)
**Purpose:** Direct crew decision from Decision-1.1 model with detailed reasoning logic embedded
**Key Rules:**
- Conservative approach: crews are limited resource, most calls use single serviceman
- Non-outages do NOT need crews
- 911 call + road blocked typically needs crew
- Broken poles need crews (replacement pole too large for single worker)
- Transformer "blows" does NOT need crew
- Only call crew if clearly damaged transformer

### 3. Architecture Decision: Question Dictionary Replaces Prompt File

**Discovery:** Decision-1.1 does NOT use system prompts or separate prompt files.

The model specification comes entirely from the structured `_build_questions_dict()` method in [llm.py](../src/early_crew_dispatch/inference/llm.py:62).

**What Changed:**
- Each question includes:
  - `type`: "noul" (yes/no probability questions)
  - `instructions`: The prompt text that becomes the question
- **File Deleted:** `llm_prompt_decision.txt` (now redundant)
- **File Retained:** `llm_prompt.txt` (still used by OpenAI mode)

**Why This Matters:**
The structured questions approach is fundamentally different from traditional prompting:
- **OpenAI mode:** Uses a system prompt template + raw user input
- **Decision-1.1 mode:** Uses structured questions with explicit instructions for each question

This design ensures consistent, deterministic responses with known probability distributions.

---

## Implementation Status

### Completed ✅
- [x] Phase 1B: Config module (credential management)
- [x] Phase 2: DecisionAPIClient class (custom HTTP client)
- [x] Phase 3: LLM integration with routing logic (OpenAI OR Decision mode)
- [x] 10 questions properly defined with correct specifications
- [x] Crew decision logic integrated from Decision API
- [x] 50+ unit tests (mocked, no endpoint needed)
- [x] Documentation consolidated and clarified
- [x] File organization: tests in tests/, docs in resources/documents/
- [x] config.py marked as local-dev-only
- [x] Redundant prompt file removed

### Ready for Next Phase ⏳
- [ ] Phase 4: Integration testing with real Decision-1.1 endpoint (blocked on private endpoint access)
- [ ] Phase 5: Production deployment documentation
- [ ] Future: Retiring OpenAI mode when Decision-1.1 fully validated

---

## Key Files Modified

### [llm.py](../src/early_crew_dispatch/inference/llm.py)
- **Lines 62-115:** `_build_questions_dict()` with 10 corrected questions
- **Lines 514-550:** `convert_decision_to_json_response()` using `pred_crew_needed` from API
- **DecisionAPIClient class:** Custom HTTP client for Decision-1.1
- **Routing logic:** Automatically selects OpenAI or Decision mode based on `decision_mode` parameter

### [IMPLEMENTATION_GUIDE.md](./IMPLEMENTATION_GUIDE.md)
- Updated question count from 8 to 10
- Added critical architecture note: Question dictionary replaces prompt files
- Clarified that Decision-1.1 is NOT OpenAI-compatible

---

## Production Readiness Checklist

✅ **Security:**
- API keys loaded from environment variables only
- No hardcoded credentials anywhere
- config.py marked as local-dev-only
- .env file auto-added to .gitignore

✅ **Modularity:**
- DecisionAPIClient contained in llm.py (testable independently)
- Both modes testable with mocked responses
- Zero impact to existing OpenAI workflow when `decision_mode=False`

✅ **Testing:**
- 50+ unit tests covering both modes
- Mocked responses (no endpoint needed locally)
- Backward compatibility verified
- Edge cases handled (401 auth, 403 forbidden, network errors)

✅ **Documentation:**
- Clear architecture diagrams
- API contracts documented
- Crew decision logic explained
- Future migration path prepared

---

## Future Considerations

### When Decision-1.1 Fully Validated

The final output format may change from:
```json
{
  "pred_crew_needed": bool,
  "pred_crew_explanation": str,
  "llm": {
    "pole_on_ground": bool,
    ...
  }
}
```

To a flatter structure:
```json
{
  "pole_on_ground": bool,
  "pole_broken_or_snapped": bool,
  ...
  "pred_crew_needed": bool
}
```

**Current approach:** Keeps nested structure for backward compatibility while Decision-1.1 is validated alongside OpenAI.

**When retiring OpenAI:** Can simplify to single flat dictionary without `pred_crew_explanation` or nested `llm` key.

---

## Questions Addressed

**Q: Is llm_prompt_decision.txt still needed?**
A: No. Decision-1.1 API specification comes from `_build_questions_dict()`. Prompt files are OpenAI-only. File has been deleted.

**Q: How does the crew decision logic work?**
A: The Decision-1.1 model directly answers the `pred_crew_needed` question using detailed embedded instructions. The LLM implementation uses this answer directly (no secondary logic).

**Q: What about poles that are leaning?**
A: Leaning poles do NOT count as "on the ground". Only poles that have actually fallen or are physically on the ground are flagged.

**Q: What about calls that require 911?**
A: Only calls that ORIGINATED from 911 are flagged. Incidents that require 911 (but came from other sources) are assessed by other factors.

---

## References

- [Microsoft Decision-1.1 Documentation](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision)
- [Implementation Guide](./IMPLEMENTATION_GUIDE.md)
- [Phase 3 Implementation Guide](./PHASE_3_IMPLEMENTATION_GUIDE.md)
