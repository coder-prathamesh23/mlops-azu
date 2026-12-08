# Phase 1A: Test Decision-1.1 Endpoint Connectivity

## Goal
Verify that the Decision-1.1 endpoint is accessible from your local machine and that your API key is valid.

## Prerequisites
- `DECISION_1.1_API_KEY` environment variable set to your API key
- `curl` command-line tool (usually pre-installed on Windows 10+, macOS, Linux)

## Quick Test (All Platforms)

### Step 1: Set Your API Key

**Windows (Command Prompt):**
```cmd
set DECISION_1.1_API_KEY=your-api-key-here
```

**Windows (PowerShell):**
```powershell
$env:DECISION_1.1_API_KEY="your-api-key-here"
```

**Linux/macOS:**
```bash
export DECISION_1.1_API_KEY="your-api-key-here"
```

### Step 2: Run curl Command

**Windows (Command Prompt):**
```cmd
curl -X POST "https://aif-central-dslz-westus3.services.ai.azure.com/providers/microsoft/v1/systemone" ^
  -H "Content-Type: application/json" ^
  -H "api-key: %DECISION_1.1_API_KEY%" ^
  -d "{\"model\":\"Decision-1.1\",\"state\":\"Wire on ground.\",\"questions\":{\"crew_needed\":{\"type\":\"noul\",\"instructions\":\"Needs crew?\",\"criteria\":{\"true\":\"Yes\",\"false\":\"No\"}}}}"
```

**Windows (PowerShell):**
```powershell
$headers = @{
  "Content-Type" = "application/json"
  "api-key" = $env:DECISION_1.1_API_KEY
}

$body = @{
  model = "Decision-1.1"
  state = "Wire on ground."
  questions = @{
    crew_needed = @{
      type = "noul"
      instructions = "Does this require a foreign crew?"
      criteria = @{
        true = "Yes"
        false = "No"
      }
    }
  }
} | ConvertTo-Json

Invoke-WebRequest -Uri "https://aif-central-dslz-westus3.services.ai.azure.com/providers/microsoft/v1/systemone" `
  -Method POST `
  -Headers $headers `
  -Body $body
```

**Linux/macOS:**
```bash
curl -X POST "https://aif-central-dslz-westus3.services.ai.azure.com/providers/microsoft/v1/systemone" \
  -H "Content-Type: application/json" \
  -H "api-key: $DECISION_1.1_API_KEY" \
  -d '{"model":"Decision-1.1","state":"Wire on ground.","questions":{"crew_needed":{"type":"noul","instructions":"Does this require a foreign crew?","criteria":{"true":"Yes","false":"No"}}}}'
```

### Step 3: Check Response

**Success Response** (you should see this):
```json
{
  "model": "microsoft-decision-1.1",
  "answers": {
    "crew_needed": {
      "type": "noul",
      "noul": 0.75
    }
  },
  "usage": {
    "prompt_tokens": 50,
    "completion_tokens": 10
  }
}
```

**Error Response** (indicates a problem):
- `401 Unauthorized` - API key is invalid
- `403 Forbidden` - API key doesn't have permission for this endpoint
- `Connection refused` - Endpoint not accessible (firewall/VPN issue)
- `Could not resolve host` - Network issue or endpoint URL is wrong

## Alternative: Use Provided Scripts

### Windows Batch Script
```cmd
set DECISION_1.1_API_KEY=your-api-key-here
test_decision_endpoint.bat
```

### Linux/macOS Bash Script
```bash
export DECISION_1.1_API_KEY="your-api-key-here"
bash test_decision_endpoint.sh
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `api-key: command not found` | Make sure to include `-H` before each header |
| `Could not resolve host` | Check endpoint URL is correct; verify internet connection |
| `401 Unauthorized` | API key is invalid or incorrect; ask for new key |
| `403 Forbidden` | API key doesn't have permissions for this endpoint; check service principal |
| `No response from server` | May need VPN; check with your Azure admin |
| `curl: command not found` | Install curl or use PowerShell's `Invoke-WebRequest` |

## Next Steps

Once you get a successful response (with `"answers"` and probability values):

1. Report success (copy the response or just say "endpoint accessible")
2. We'll proceed to Phase 1B to build the config module
3. Then Phase 2 to build the Decision API client in `llm.py`

**Ready? Set your `DECISION_1.1_API_KEY` environment variable and run the curl command above.**
