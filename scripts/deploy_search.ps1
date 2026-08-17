param(
    [Parameter(Mandatory = $true)]
    [string]$SubscriptionId,

    [Parameter(Mandatory = $true)]
    [string]$ResourceGroup,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^(?!.*--)[a-z0-9][a-z0-9-]{0,58}[a-z0-9]$')]
    [string]$ServiceName,

    [string]$Location = "centralindia",
    [string]$IndexName = "turnb-knowledge",

    [ValidateSet("free", "standard")]
    [string]$SemanticSearchPlan = "standard"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python environment not found. Run .\setup.ps1 first."
}

az account set --subscription $SubscriptionId
az group show --name $ResourceGroup --output none

Write-Host "Creating Azure AI Search Basic with one replica and one partition..."
az search service create `
    --name $ServiceName `
    --resource-group $ResourceGroup `
    --location $Location `
    --sku basic `
    --replica-count 1 `
    --partition-count 1 `
    --semantic-search $SemanticSearchPlan `
    --auth-options apiKeyOnly `
    --public-network-access enabled `
    --output none

$Endpoint = "https://$ServiceName.search.windows.net"
$AdminKey = az search service admin-key list `
    --resource-group $ResourceGroup `
    --search-service-name $ServiceName `
    --query primaryKey `
    --output tsv

if (-not $AdminKey) {
    throw "Azure did not return a Search admin key."
}

& $Python (Join-Path $PSScriptRoot "provision_search_index.py") `
    --endpoint $Endpoint `
    --admin-key $AdminKey `
    --index $IndexName
if ($LASTEXITCODE -ne 0) {
    throw "Search index provisioning failed."
}

$Snapshot = Join-Path $ProjectRoot "knowledge\processed\turnb-chunks.jsonl"
if ((Test-Path -LiteralPath $Snapshot) -and (Get-Item -LiteralPath $Snapshot).Length -gt 0) {
    Write-Host "Found the local vector snapshot. Restoring company knowledge..."
    & $Python (Join-Path $PSScriptRoot "index_company_knowledge.py") `
        --reuse-snapshot `
        --search-endpoint $Endpoint `
        --search-index $IndexName `
        --search-key $AdminKey
    if ($LASTEXITCODE -ne 0) {
        throw "The service exists, but restoring the company knowledge snapshot failed."
    }
} else {
    Write-Host "No vector snapshot found. The index is empty until approved knowledge is built."
}

$QueryKey = az search service query-key list `
    --resource-group $ResourceGroup `
    --search-service-name $ServiceName `
    --query "[?name=='turnb-voice-query'].key | [0]" `
    --output tsv
if (-not $QueryKey) {
    $QueryKey = az search service query-key create `
        --resource-group $ResourceGroup `
        --search-service-name $ServiceName `
        --name "turnb-voice-query" `
        --query key `
        --output tsv
}
if (-not $QueryKey) {
    throw "Azure did not return a read-only Search query key."
}

Write-Host ""
Write-Host "Search service and index are ready. Add these values to .env:"
Write-Host "COMPANY_RAG_ENABLED=1"
Write-Host "AZURE_SEARCH_ENDPOINT=$Endpoint"
Write-Host "AZURE_SEARCH_INDEX=$IndexName"
Write-Host "AZURE_SEARCH_API_KEY=$QueryKey"
Write-Host ""
Write-Host "Keep the admin key out of .env. Use it only while indexing documents."
