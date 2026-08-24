$ErrorActionPreference = "Stop"

$PythonPath = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "The virtual environment was not found. Run .\setup.ps1 first."
}

$GuiPath = Join-Path $PSScriptRoot "cloud_app.py"
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot "dist\index.html"))) {
    throw "The browser interface is not built. Run .\setup.ps1 first."
}
Push-Location $PSScriptRoot
try {
    Write-Host "Starting the local Voice Reply app. Keep this window open."
    Write-Host "The browser will open when http://127.0.0.1:8000 is ready."
    Write-Host "Press Ctrl+C to stop the app."
    & $PythonPath $GuiPath
    if ($LASTEXITCODE -ne 0) {
        throw "The local Voice Reply app exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
