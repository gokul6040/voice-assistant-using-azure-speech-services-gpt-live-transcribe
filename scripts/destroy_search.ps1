param(
    [Parameter(Mandatory = $true)]
    [string]$SubscriptionId,

    [Parameter(Mandatory = $true)]
    [string]$ResourceGroup,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^(?!.*--)[a-z0-9][a-z0-9-]{0,58}[a-z0-9]$')]
    [string]$ServiceName
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Snapshot = Join-Path $ProjectRoot "knowledge\processed\turnb-chunks.jsonl"
$Schema = Join-Path $ProjectRoot "infra\azure-search-index.json"

if (-not (Test-Path -LiteralPath $Schema)) {
    throw "Cannot delete safely: the checked-in recreation schema is missing."
}
if (-not (Test-Path -LiteralPath $Snapshot)) {
    throw "Cannot delete safely: $Snapshot is missing. Run index_company_knowledge.py first."
}
if ((Get-Item -LiteralPath $Snapshot).Length -eq 0) {
    throw "Cannot delete safely: the recreation snapshot is empty."
}

az account set --subscription $SubscriptionId
$ResourceId = az search service show `
    --resource-group $ResourceGroup `
    --name $ServiceName `
    --query id `
    --output tsv
if (-not $ResourceId) {
    throw "Search service was not found. Nothing was deleted."
}

Write-Host "This deletes only the following Azure AI Search service:"
Write-Host $ResourceId
Write-Host "The local schema and vector snapshot will be preserved."
$Confirmation = Read-Host "Type the exact service name '$ServiceName' to continue"
if ($Confirmation -cne $ServiceName) {
    throw "Confirmation did not match. Nothing was deleted."
}

az search service delete `
    --resource-group $ResourceGroup `
    --name $ServiceName `
    --yes
Write-Host "Deleted Azure AI Search service '$ServiceName'. The local recreation artifacts remain."
