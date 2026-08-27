param(
    [Parameter(Mandatory = $true)]
    [string]$SubscriptionId,

    [Parameter(Mandatory = $true)]
    [string]$ResourceGroup,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[a-zA-Z0-9]{5,50}$')]
    [string]$RegistryName,

    [string]$AppName = "voice-reply",
    [string]$Location = "swedencentral",
    [string]$ImageTag = (Get-Date -Format "yyyyMMddHHmmss"),
    [switch]$SkipBuild,
    [switch]$EnableCompanyRag
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$EnvPath = Join-Path $ProjectRoot ".env"
$BicepPath = Join-Path $ProjectRoot "infra\container-app.bicep"

function Import-DotEnv {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Missing .env. Copy .env.example to .env and configure it first."
    }
    foreach ($line in Get-Content -LiteralPath $Path) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#") -or -not $trimmed.Contains("=")) {
            continue
        }
        $name, $value = $trimmed.Split("=", 2)
        $name = $name.Trim()
        $value = $value.Trim().Trim('"').Trim("'")
        if ($name -and -not [Environment]::GetEnvironmentVariable($name, "Process")) {
            [Environment]::SetEnvironmentVariable($name, $value, "Process")
        }
    }
}

function Require-Setting {
    param([string]$Name)
    $value = [Environment]::GetEnvironmentVariable($Name, "Process")
    if (-not $value -or $value.StartsWith("your-")) {
        throw "Missing or placeholder setting: $Name"
    }
    return $value
}

function Assert-AzSucceeded {
    param([string]$Operation)
    if ($LASTEXITCODE -ne 0) {
        throw "Azure CLI failed while $Operation (exit code $LASTEXITCODE)."
    }
}

Import-DotEnv -Path $EnvPath

$speechKey = Require-Setting "SPEECH_KEY"
$speechEndpoint = Require-Setting "SPEECH_ENDPOINT"
$transcriptionKey = Require-Setting "AZURE_TRANSCRIPTION_API_KEY"
$transcriptionEndpoint = Require-Setting "AZURE_TRANSCRIPTION_ENDPOINT"
$transcriptionDeployment = Require-Setting "AZURE_TRANSCRIPTION_DEPLOYMENT"
$openAiKey = Require-Setting "AZURE_OPENAI_API_KEY"
$openAiEndpoint = Require-Setting "AZURE_OPENAI_ENDPOINT"
$openAiDeployment = Require-Setting "AZURE_OPENAI_DEPLOYMENT"
$openAiRouterKey = [Environment]::GetEnvironmentVariable(
    "AZURE_OPENAI_ROUTER_API_KEY", "Process"
)
$openAiRouterEndpoint = [Environment]::GetEnvironmentVariable(
    "AZURE_OPENAI_ROUTER_ENDPOINT", "Process"
)
$openAiRouterDeployment = [Environment]::GetEnvironmentVariable(
    "AZURE_OPENAI_ROUTER_DEPLOYMENT", "Process"
)
if (-not $openAiRouterKey) { $openAiRouterKey = $openAiKey }
if (-not $openAiRouterEndpoint) { $openAiRouterEndpoint = $openAiEndpoint }
if (-not $openAiRouterDeployment) { $openAiRouterDeployment = $openAiDeployment }

$searchEndpoint = [Environment]::GetEnvironmentVariable("AZURE_SEARCH_ENDPOINT", "Process")
$searchIndex = [Environment]::GetEnvironmentVariable("AZURE_SEARCH_INDEX", "Process")
$searchKey = [Environment]::GetEnvironmentVariable("AZURE_SEARCH_API_KEY", "Process")
$embeddingDeployment = [Environment]::GetEnvironmentVariable("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "Process")
if (-not $searchEndpoint) { $searchEndpoint = "" }
if (-not $searchKey) { $searchKey = "" }
if (-not $searchIndex) { $searchIndex = "turnb-knowledge" }
if (-not $embeddingDeployment) { $embeddingDeployment = "text-embedding-3-large" }

if ($EnableCompanyRag) {
    if (-not $searchEndpoint -or -not $searchKey) {
        throw "-EnableCompanyRag requires AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY."
    }
}

az account set --subscription $SubscriptionId
Assert-AzSucceeded "selecting the subscription"
az group create --name $ResourceGroup --location $Location --output none
Assert-AzSucceeded "creating or locating the resource group"

$registryExists = az acr show --name $RegistryName --resource-group $ResourceGroup --query name --output tsv 2>$null
if (-not $registryExists) {
    az acr create `
        --name $RegistryName `
        --resource-group $ResourceGroup `
        --location $Location `
        --sku Basic `
        --admin-enabled false `
        --output none
    Assert-AzSucceeded "creating the container registry"
}

if ($SkipBuild) {
    $existingTag = az acr repository show-tags `
        --name $RegistryName `
        --repository $AppName `
        --query "[?@ == '$ImageTag'] | [0]" `
        --output tsv
    Assert-AzSucceeded "checking the existing image tag"
    if ($existingTag -ne $ImageTag) {
        throw "Image ${AppName}:$ImageTag does not exist in registry $RegistryName."
    }
}
else {
    $buildRunId = az acr build `
        --registry $RegistryName `
        --image "${AppName}:$ImageTag" `
        --platform linux/amd64 `
        --no-logs `
        --query runId `
        --output tsv `
        $ProjectRoot
    Assert-AzSucceeded "queuing the Linux AMD64 image build"
    if (-not $buildRunId) {
        throw "Azure Container Registry did not return a build run ID."
    }

    do {
        Start-Sleep -Seconds 5
        $buildStatus = az acr task show-run `
            --registry $RegistryName `
            --run-id $buildRunId `
            --query status `
            --output tsv
        Assert-AzSucceeded "checking image build $buildRunId"
    } while ($buildStatus -in @("Queued", "Started", "Running"))

    if ($buildStatus -ne "Succeeded") {
        throw "Azure Container Registry build $buildRunId ended with status $buildStatus."
    }
}

$loginServer = az acr show --name $RegistryName --resource-group $ResourceGroup --query loginServer --output tsv
Assert-AzSucceeded "reading the container registry login server"
$image = "${loginServer}/${AppName}:$ImageTag"
$companyRag = if ($EnableCompanyRag) { "true" } else { "false" }

$applicationUrl = az deployment group create `
    --name "${AppName}-${ImageTag}" `
    --resource-group $ResourceGroup `
    --template-file $BicepPath `
    --parameters `
        registryName=$RegistryName `
        image=$image `
        appName=$AppName `
        location=$Location `
        speechKey=$speechKey `
        speechEndpoint=$speechEndpoint `
        transcriptionKey=$transcriptionKey `
        transcriptionEndpoint=$transcriptionEndpoint `
        transcriptionDeployment=$transcriptionDeployment `
        openAiKey=$openAiKey `
        openAiEndpoint=$openAiEndpoint `
        openAiDeployment=$openAiDeployment `
        openAiRouterKey=$openAiRouterKey `
        openAiRouterEndpoint=$openAiRouterEndpoint `
        openAiRouterDeployment=$openAiRouterDeployment `
        companyRagEnabled=$companyRag `
        searchEndpoint=$searchEndpoint `
        searchIndex=$searchIndex `
        searchKey=$searchKey `
        embeddingDeployment=$embeddingDeployment `
    --query properties.outputs.applicationUrl.value `
    --output tsv
Assert-AzSucceeded "deploying the Container App"

Write-Output $applicationUrl
