$ErrorActionPreference = "Stop"

$PythonPath = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "The virtual environment was not found. Run .\setup.ps1 first."
}

$GuiPath = Join-Path $PSScriptRoot "cloud_app.py"
$DistIndex = Join-Path $PSScriptRoot "dist\index.html"
if (-not (Test-Path -LiteralPath $DistIndex)) {
    throw "The browser interface is not built. Run .\setup.ps1 first."
}

# cloud_app.py serves whatever is already in dist\, and this script never rebuilt
# it. The Docker image always rebuilds, so a frontend fix could work in the
# container and silently not apply on the laptop, which reads as "it works on my
# machine" in reverse. Rebuild when any source file is newer than the bundle.
$SourceWatch = @("src", "index.html", "package.json", "vite.config.ts", "tsconfig.json")
$NewestSource = $null
foreach ($Item in $SourceWatch) {
    $Path = Join-Path $PSScriptRoot $Item
    if (-not (Test-Path -LiteralPath $Path)) { continue }
    if (Test-Path -LiteralPath $Path -PathType Container) {
        $Candidates = @(Get-ChildItem -LiteralPath $Path -Recurse -File)
    }
    else {
        $Candidates = @(Get-Item -LiteralPath $Path)
    }
    foreach ($File in $Candidates) {
        if ($null -eq $NewestSource -or $File.LastWriteTimeUtc -gt $NewestSource) {
            $NewestSource = $File.LastWriteTimeUtc
        }
    }
}
$BuiltAt = (Get-Item -LiteralPath $DistIndex).LastWriteTimeUtc
if ($null -ne $NewestSource -and $NewestSource -gt $BuiltAt) {
    if ($null -eq (Get-Command npm -ErrorAction SilentlyContinue)) {
        Write-Warning "dist\ is older than src\ but npm was not found, so the app will serve a STALE bundle."
    }
    else {
        Write-Host "Sources changed since the last build. Rebuilding dist\ ..."
        Push-Location $PSScriptRoot
        try {
            & npm run build
            if ($LASTEXITCODE -ne 0) {
                throw "npm run build failed with exit code $LASTEXITCODE."
            }
        }
        finally {
            Pop-Location
        }
    }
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
