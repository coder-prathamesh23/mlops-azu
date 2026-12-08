@echo off
REM Quick Setup: Set Decision-1.1 Endpoint Environment Variable
REM This script sets the DECISION_ENDPOINT environment variable for the current session

setlocal enabledelayedexpansion

set DECISION_ENDPOINT=https://aif-central-dslz-westus3.services.ai.azure.com
set DECISION_MODEL=Decision-1.1

echo.
echo ========================================
echo Decision-1.1 Environment Setup
echo ========================================
echo.
echo Setting environment variables for this session:
echo   DECISION_ENDPOINT=%DECISION_ENDPOINT%
echo   DECISION_MODEL=%DECISION_MODEL%
echo.

REM Verify they were set
echo Verification:
echo   DECISION_ENDPOINT is set: !DECISION_ENDPOINT!
echo   DECISION_MODEL is set: !DECISION_MODEL!
echo.

echo ========================================
echo Next Steps:
echo ========================================
echo 1. Set your API key:
echo    set DECISION_1.1_API_KEY=your-api-key-here
echo.
echo 2. Run the endpoint test:
echo    test_decision_endpoint.bat
echo    OR
echo    .\test_decision_endpoint.ps1
echo.
echo ========================================
echo.
pause
