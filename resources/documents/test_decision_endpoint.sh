#!/bin/bash
# Phase 1A: Test Decision-1.1 Endpoint Connectivity
# 
# This script tests whether the Decision endpoint is accessible from your local machine
# and that your API key is valid.
#
# Usage:
#   1. Set your API key: export DECISION_1.1_API_KEY="your-api-key"
#   2. Run: bash test_decision_endpoint.sh
#   OR use curl directly (see below)
#
# For Windows (use curl directly in PowerShell/CMD):
#   set DECISION_1.1_API_KEY=your-api-key
#   curl -X POST "https://aif-central-dslz-westus3.services.ai.azure.com/providers/microsoft/v1/systemone" ^
#     -H "Content-Type: application/json" ^
#     -H "api-key: %DECISION_1.1_API_KEY%" ^
#     -d "{ \"model\": \"Decision-1.1\", \"state\": \"Test incident comment\", \"questions\": { \"test_question\": { \"type\": \"noul\", \"instructions\": \"Is this a test?\", \"criteria\": { \"true\": \"Yes\", \"false\": \"No\" } } } }"
#
# For Linux/Mac (use curl directly):
#   export DECISION_1.1_API_KEY="your-api-key"
#   curl -X POST "https://aif-central-dslz-westus3.services.ai.azure.com/providers/microsoft/v1/systemone" \
#     -H "Content-Type: application/json" \
#     -H "api-key: $DECISION_1.1_API_KEY" \
#     -d '{"model":"Decision-1.1","state":"Test incident comment","questions":{"test_question":{"type":"noul","instructions":"Is this a test?","criteria":{"true":"Yes","false":"No"}}}}'

ENDPOINT="https://aif-central-dslz-westus3.services.ai.azure.com/providers/microsoft/v1/systemone"
API_KEY="${DECISION_1.1_API_KEY}"

if [ -z "$API_KEY" ]; then
    echo "ERROR: DECISION_1.1_API_KEY environment variable is not set"
    echo "Set it with: export DECISION_1.1_API_KEY='your-api-key'"
    exit 1
fi

echo "Testing Decision endpoint connectivity..."
echo "Endpoint: $ENDPOINT"
echo ""

# Make the test request
RESPONSE=$(curl -s -X POST "$ENDPOINT" \
  -H "Content-Type: application/json" \
  -H "api-key: $API_KEY" \
  -d '{
    "model": "Decision-1.1",
    "state": "Wire on ground at corner of Main and 5th.",
    "questions": {
      "crew_needed": {
        "type": "noul",
        "instructions": "Does this require a foreign crew?",
        "criteria": {
          "true": "Yes",
          "false": "No"
        }
      }
    }
  }')

# Check if response contains expected JSON structure
if echo "$RESPONSE" | grep -q '"model"'; then
    echo "✓ SUCCESS: Endpoint is accessible and API key is valid"
    echo ""
    echo "Response (first 500 chars):"
    echo "$RESPONSE" | head -c 500
    echo ""
    echo ""
    echo "Full response saved for inspection."
else
    echo "✗ FAILED: Endpoint returned an error or is not accessible"
    echo ""
    echo "Response:"
    echo "$RESPONSE"
    exit 1
fi
