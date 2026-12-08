# Phase 1A: Test Decision-1.1 Endpoint (PowerShell Version)
# 
# This script tests Decision-1.1 endpoint connectivity and API key validity
# 
# BEFORE RUNNING:
#   1. Set your API key in PowerShell:
#      $env:DECISION_1.1_API_KEY = "your-api-key-here"
#   2. Run this script:
#      .\test_decision_endpoint.ps1
#   3. OR run directly:
#      powershell -ExecutionPolicy Bypass -File test_decision_endpoint.ps1

param(
    [string]$ApiKey = $env:DECISION_1.1_API_KEY,
    [string]$Endpoint = $env:DECISION_ENDPOINT
)

# Default to public endpoint if DECISION_ENDPOINT not set
if ([string]::IsNullOrEmpty($Endpoint)) {
    $Endpoint = "https://aif-central-dslz-westus3.services.ai.azure.com"
}

# Ensure endpoint has the correct path
if (-not $Endpoint.EndsWith("/providers/microsoft/v1/systemone")) {
    $Endpoint = $Endpoint.TrimEnd('/') + "/providers/microsoft/v1/systemone"
}

Write-Host "Phase 1A: Testing Decision-1.1 Endpoint Connectivity" -ForegroundColor Cyan
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""

if ([string]::IsNullOrEmpty($ApiKey)) {
    Write-Host "ERROR: DECISION_1.1_API_KEY environment variable is not set" -ForegroundColor Red
    Write-Host ""
    Write-Host "Set it in PowerShell with:" -ForegroundColor Yellow
    Write-Host '  $env:DECISION_1.1_API_KEY = "your-api-key-here"' -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Then run this script again:" -ForegroundColor Yellow
    Write-Host "  .\test_decision_endpoint.ps1" -ForegroundColor Yellow
    exit 1
}

if ([string]::IsNullOrEmpty($env:DECISION_ENDPOINT)) {
    Write-Host "INFO: Using default public endpoint" -ForegroundColor Gray
    Write-Host "      To use private endpoint, set: `$env:DECISION_ENDPOINT = 'https://your-private-endpoint-dns'" -ForegroundColor Gray
    Write-Host "      See PRIVATE_ENDPOINT_SETUP.md for details" -ForegroundColor Gray
    Write-Host ""
}

Write-Host "Endpoint: $Endpoint" -ForegroundColor Green
Write-Host "API Key: Set (length: $($ApiKey.Length) chars)" -ForegroundColor Green
Write-Host ""
Write-Host "Sending test request to Decision API..." -ForegroundColor Yellow
Write-Host ""

$headers = @{
    "Content-Type" = "application/json"
    "api-key"      = $ApiKey
}

$body = @{
    model     = "Decision-1.1"
    state     = "Wire on ground at corner of Main and 5th."
    questions = @{
        crew_needed = @{
            type         = "noul"
            instructions = "Does this require a foreign crew?"
            criteria     = @{
                true  = "Yes, multiple damage points or broken poles"
                false = "No, single serviceman can handle"
            }
        }
    }
} | ConvertTo-Json

try {
    $response = Invoke-WebRequest -Uri $Endpoint `
        -Method POST `
        -Headers $headers `
        -Body $body `
        -ContentType "application/json" `
        -TimeoutSec 30

    Write-Host "✓ SUCCESS: Endpoint is accessible!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Response Status: $($response.StatusCode)" -ForegroundColor Green
    Write-Host ""
    Write-Host "Response Body:" -ForegroundColor Green
    Write-Host ($response.Content | ConvertFrom-Json | ConvertTo-Json -Depth 10) -ForegroundColor White
    Write-Host ""
    Write-Host "✓ API key is valid and Decision-1.1 is responding correctly!" -ForegroundColor Green
    
}
catch {
    Write-Host "✗ FAILED: Could not connect to Decision endpoint" -ForegroundColor Red
    Write-Host ""
    Write-Host "Error Details:" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    Write-Host ""
    
    if ($_.Exception.Response) {
        $statusCode = $_.Exception.Response.StatusCode.value__
        Write-Host "HTTP Status Code: $statusCode" -ForegroundColor Red
        
        switch ($statusCode) {
            401 { Write-Host "→ Unauthorized: API key is invalid or incorrect" -ForegroundColor Yellow }
            403 { Write-Host "→ Forbidden: Public access disabled. Use private endpoint." -ForegroundColor Yellow
                  Write-Host "   See PRIVATE_ENDPOINT_SETUP.md for private endpoint configuration" -ForegroundColor Yellow }
            404 { Write-Host "→ Not Found: Endpoint URL might be incorrect" -ForegroundColor Yellow }
            default { Write-Host "→ See https://httpstatuses.com/$statusCode for details" -ForegroundColor Yellow }
        }
    }
    
    Write-Host ""
    Write-Host "Troubleshooting:" -ForegroundColor Yellow
    Write-Host "  1. Verify DECISION_1.1_API_KEY is set: `$env:DECISION_1.1_API_KEY" -ForegroundColor Yellow
    Write-Host "  2. Check you have internet connectivity" -ForegroundColor Yellow
    Write-Host "  3. If you got 403 Forbidden: Use private endpoint (see PRIVATE_ENDPOINT_SETUP.md)" -ForegroundColor Yellow
    Write-Host "  4. If using private endpoint: Verify network connectivity to it" -ForegroundColor Yellow
    Write-Host "  5. Confirm the API key is current and not expired" -ForegroundColor Yellow
    
    exit 1
}

Write-Host ""
Write-Host "Next Step: Proceed to Phase 1B (Config Module)" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
