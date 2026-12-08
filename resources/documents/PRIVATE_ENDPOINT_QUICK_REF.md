# Private Endpoint Quick Reference

## TL;DR

1. **Get your private endpoint DNS** from Azure Portal or your team
   - Format: `aif-central-dslz-westus3.privatelink.westus3.api.azure.com`

2. **Set environment variable**
   ```powershell
   $env:DECISION_ENDPOINT = "https://your-private-endpoint-dns-here"
   ```

3. **Verify network connectivity**
   ```powershell
   Test-NetConnection -ComputerName your-private-endpoint-dns-here -Port 443
   ```

4. **Run the test**
   ```powershell
   .\test_decision_endpoint.ps1
   ```

## Common Issues

| Issue | Fix |
|-------|-----|
| **403 Forbidden on public endpoint** | Set `DECISION_ENDPOINT` to your private endpoint DNS |
| **Connection refused** | Ensure you have VPN/network access to private endpoint |
| **DNS resolution failed** | Verify private endpoint DNS name is correct |
| **Still getting 403** | Might still be trying to use public endpoint. Verify: `$env:DECISION_ENDPOINT` |

## Find Your Private Endpoint DNS

**Azure Portal:**
1. Search "Private endpoints"
2. Find your AI Foundry resource
3. Click it → Network interface tab
4. Look for FQDN (fully qualified domain name)
5. Copy it (without `https://`)

**Example:**
```
aif-central-dslz-westus3.privatelink.westus3.api.azure.com
```

## Network Access Requirements

- VPN connected to Azure network, OR
- ExpressRoute connection, OR
- Running on Azure VM in same network, OR
- Other enterprise network connection

Contact your cloud/DevOps team if unsure.

## For Detailed Help

See: `PRIVATE_ENDPOINT_SETUP.md`
