# bootstrap_venv.ps1
# Run this from PowerShell to create/refresh a venv for the project.

param(
    [string]$ProjectPath = ".\univa-attrition-engine"
)

Write-Host "Using project path: $ProjectPath"

# Go to project folder
Set-Location $ProjectPath

# Create venv if it doesn't exist
if (!(Test-Path ".venv")) {
    Write-Host "Creating virtual environment in .venv ..."
    python -m venv .venv
} else {
    Write-Host "Virtual environment already exists. Using existing .venv."
}

# Activate venv
$venvActivate = ".\.venv\Scripts\Activate.ps1"
if (Test-Path $venvActivate) {
    Write-Host "Activating virtual environment..."
    & $venvActivate
} else {
    Write-Host "Could not find activate script at $venvActivate"
    exit 1
}

# Install / update requirements
if (Test-Path "requirements.txt") {
    Write-Host "Installing requirements from requirements.txt ..."
    pip install --upgrade pip
    pip install -r requirements.txt
} else {
    Write-Host "requirements.txt not found. Please create one and rerun."
}

Write-Host "Environment ready. You can now run notebooks or scripts in this shell."
