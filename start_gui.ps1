$ErrorActionPreference = "Stop"

$PythonPath = Join-Path $PSScriptRoot ".venv\Scripts\pythonw.exe"
if (-not (Test-Path -LiteralPath $PythonPath)) {
    $PythonPath = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
}
if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "The virtual environment was not found. Run .\setup.ps1 first."
}

$GuiPath = Join-Path $PSScriptRoot "web_app.py"
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot "dist\index.html"))) {
    throw "The browser interface is not built. Run .\setup.ps1 first."
}
Start-Process `
    -FilePath $PythonPath `
    -ArgumentList @("`"$GuiPath`"") `
    -WorkingDirectory $PSScriptRoot
