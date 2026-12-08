@echo off
REM Phase 1A: Test Decision-1.1 Endpoint Connectivity (Windows)
REM
REM Usage:
REM   1. Set API key: set DECISION_1.1_API_KEY=your-api-key
REM   2. Run this script: test_decision_endpoint.bat

setlocal enabledelayedexpansion

set ENDPOINT=https://aif-central-dslz-westus3.services.ai.azure.com/providers/microsoft/v1/systemone

if "!DECISION_1.1_API_KEY!"=="" (
    echo ERROR: DECISION_1.1_API_KEY environment variable is not set
    echo Set it with: set DECISION_1.1_API_KEY=your-api-key
    pause
    exit /b 1
)

echo Testing Decision endpoint connectivity...
echo Endpoint: !ENDPOINT!
echo.

REM Create a temporary JSON file for the request body
set TEMP_JSON=%TEMP%\decision_test.json
(
    echo {
    echo   "model": "Decision-1.1",
    echo   "state": "Wire on ground at corner of Main and 5th.",
    echo   "questions": {
    echo     "crew_needed": {
    echo       "type": "noul",
    echo       "instructions": "Does this require a foreign crew?",
    echo       "criteria": {
    echo         "true": "Yes",
    echo         "false": "No"
    echo       }
    echo     }
    echo   }
    echo }
) > !TEMP_JSON!

REM Make the test request
echo Making request to Decision API...
echo.

curl -X POST "!ENDPOINT!" ^
  -H "Content-Type: application/json" ^
  -H "api-key: !DECISION_1.1_API_KEY!" ^
  -d @!TEMP_JSON!

echo.
echo.
echo If you see JSON response with "answers" field above, the endpoint is accessible!
echo If you see an error, check:
echo   - API key is correct
echo   - You have internet connectivity
echo   - Endpoint is not blocked by firewall/VPN

REM Clean up temp file
del /q !TEMP_JSON! 2>nul

pause
