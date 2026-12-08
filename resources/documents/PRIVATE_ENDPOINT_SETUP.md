# Private Endpoint Setup for Decision-1.1 Testing

## Problem
Public endpoint access is disabled (403 response). You need to use your private endpoint instead.

## Step 1: Find Your Private Endpoint URL

### Option A: Azure Portal
1. Go to Azure Portal → Search for "Private endpoints"
2. Find the private endpoint associated with your AI Foundry resource
3. Click on it → Network interface → Private IP address tab
4. Look for the **FQDN** (fully qualified domain name)
5. It should look like: `aif-central-dslz-westus3.privatelink.westus3.api.azure.com`

### Option B: Azure CLI
```bash
az network private-endpoint list --resource-group YOUR_RG --query "[].customDnsConfigs[0].fqdn"
```

### Option C: Check with your infrastructure/DevOps team
They should have the private endpoint DNS name in your infrastructure documentation.

## Step 2: Verify Network Access

Your local machine must be able to reach the private endpoint. This requires:
- VPN connection to your Azure network, OR
- ExpressRoute connection, OR
- Running on an Azure VM in the same network, OR
- Other network connectivity to the private endpoint's network

### Test connectivity from PowerShell:
```powershell
# Replace with your actual private endpoint DNS
$privateEndpoint = "aif-central-dslz-westus3.privatelink.westus3.api.azure.com"

# Test DNS resolution
Write-Host "Testing DNS resolution..."
try {
    $ip = [System.Net.Dns]::GetHostAddresses($privateEndpoint)[0]
    Write-Host "✓ DNS resolves to: $ip" -ForegroundColor Green
} catch {
    Write-Host "✗ DNS resolution failed - check endpoint name" -ForegroundColor Red
    exit 1
}

# Test port 443 connectivity
Write-Host "Testing HTTPS connectivity..."
$result = Test-NetConnection -ComputerName $privateEndpoint -Port 443 -WarningAction SilentlyContinue
if ($result.TcpTestSucceeded) {
    Write-Host "✓ Port 443 is reachable" -ForegroundColor Green
} else {
    Write-Host "✗ Port 443 is NOT reachable - check network connectivity/firewall" -ForegroundColor Red
    exit 1
}
```

## Step 3: Update Environment Variable

Once you have your private endpoint DNS name:

```powershell
# PowerShell - set for current session
$env:DECISION_ENDPOINT = "https://your-private-endpoint-dns-here"

# Verify it's set
$env:DECISION_ENDPOINT

# To make it persistent (permanent), set it in System Variables
# Windows: Settings → System → Advanced system settings → Environment variables
```

**Important**: The URL should include `https://` prefix, then the private endpoint DNS name.

## Step 4: Run the Test

After setting the private endpoint environment variable and verifying network connectivity:

```powershell
# PowerShell
.\test_decision_endpoint.ps1

# Or Windows batch
test_decision_endpoint.bat

# Or Linux/macOS
bash test_decision_endpoint.sh
```

## Troubleshooting

| Error | Cause | Solution |
|-------|-------|----------|
| **DNS resolution failed** | Private endpoint DNS name is incorrect | Verify the FQDN from Azure Portal |
| **Connection refused (443)** | Network can't reach private endpoint | Check VPN/network connectivity |
| **403 Forbidden** | Still using public endpoint | Verify `$env:DECISION_ENDPOINT` is set to private endpoint URL |
| **400 Bad Request** | API key or request format issue | Ensure `$env:DECISION_1.1_API_KEY` is set correctly |
| **Timeout** | Network latency/firewall blocking | Check network connectivity with Test-NetConnection |

## Expected Success

After running the test with correct private endpoint and API key:

```json
{
  "model": "Decision-1.1",
  "answers": {
    "is_critical_incident": {
      "type": "noul",
      "noul": 0.95
    }
  },
  "usage": {
    "prompt_tokens": XX,
    "completion_tokens": XX
  }
}
```

## Questions?

Refer to your Azure infrastructure documentation or contact your DevOps/cloud platform team for:
- Private endpoint DNS name
- Network connectivity requirements
- VPN/firewall configuration needed for local access
