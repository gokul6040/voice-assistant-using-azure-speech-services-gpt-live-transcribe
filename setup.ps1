$ErrorActionPreference = "Stop"

if (Get-Command py -ErrorAction SilentlyContinue) {
    $PythonCommand = "py"
    $PythonArguments = @("-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonCommand = "python"
    $PythonArguments = @()
} else {
    throw "Python 3 was not found. Install Python 3.10 or newer, then run this script again."
}

if (-not (Test-Path -LiteralPath ".venv")) {
    & $PythonCommand @PythonArguments -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the Python virtual environment."
    }
}

& .\.venv\Scripts\python.exe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Could not upgrade pip. Check network access and try again."
}

& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw "Could not install requirements. Check network access and try again."
}

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "Node.js and npm were not found. Install Node.js, then run this script again."
}

& npm install
if ($LASTEXITCODE -ne 0) {
    throw "Could not install the browser interface dependencies."
}

& npm run build
if ($LASTEXITCODE -ne 0) {
    throw "Could not build the browser interface."
}

if (-not (Test-Path -LiteralPath ".env")) {
    Copy-Item -LiteralPath ".env.example" -Destination ".env"
}

Write-Host ""
Write-Host "Setup complete. Add your Azure values to .env, then launch the browser interface:"
Write-Host "  .\start_gui.ps1"
Write-Host ""
Write-Host "For the original terminal interface, run:"
Write-Host "  .\.venv\Scripts\python.exe app.py"
