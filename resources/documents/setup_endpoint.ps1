# Quick Setup: Set Decision-1.1 Endpoint Environment Variables
# Run this in PowerShell to set up the environment

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Decision-1.1 Environment Setup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Set the endpoint and model variables
$env:DECISION_ENDPOINT = "https://aif-central-dslz-westus3.services.ai.azure.com"
$env:DECISION_MODEL = "Decision-1.1"

Write-Host "✓ Setting environment variables for this session:" -ForegroundColor Green
Write-Host "  DECISION_ENDPOINT = $($env:DECISION_ENDPOINT)" -ForegroundColor White
Write-Host "  DECISION_MODEL = $($env:DECISION_MODEL)" -ForegroundColor White
Write-Host ""

# Verify they were set
Write-Host "✓ Verification:" -ForegroundColor Green
Write-Host "  DECISION_ENDPOINT: $($env:DECISION_ENDPOINT)" -ForegroundColor White
Write-Host "  DECISION_MODEL: $($env:DECISION_MODEL)" -ForegroundColor White
Write-Host ""

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Next Steps:" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "1. Set your API key (required):" -ForegroundColor Yellow
Write-Host '   $env:DECISION_1.1_API_KEY = "your-api-key-here"' -ForegroundColor White
Write-Host ""
Write-Host "2. Run the endpoint test:" -ForegroundColor Yellow
Write-Host "   .\test_decision_endpoint.ps1" -ForegroundColor White
Write-Host ""
Write-Host "3. Or if you prefer batch script:" -ForegroundColor Yellow
Write-Host "   test_decision_endpoint.bat" -ForegroundColor White
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Optionally show how to verify the variables are set
Write-Host "To verify variables are set at any time:" -ForegroundColor Gray
Write-Host '  $env:DECISION_ENDPOINT' -ForegroundColor Gray
Write-Host '  $env:DECISION_MODEL' -ForegroundColor Gray
Write-Host '  $env:DECISION_1.1_API_KEY' -ForegroundColor Gray
Write-Host ""
