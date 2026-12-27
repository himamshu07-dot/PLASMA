# PLASMA — Windows Laptop Bootstrap Script
# Run in PowerShell from the PLASMA repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1

$ErrorActionPreference = "Stop"

Write-Host "=== PLASMA Windows Setup ===" -ForegroundColor Cyan

# 1. Detect GPU immediately
python scripts\detect_gpu.py

# 2. Create virtual environment
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
.\.venv\Scripts\Activate.ps1

# 3. Install PLASMA + voice + GPU telemetry
python -m pip install --upgrade pip
pip install -e ".[voice,gpu,dev]"

# 4. Create .env if missing
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example" -ForegroundColor Green
}

Write-Host "`nSetup complete! Next steps:" -ForegroundColor Green
Write-Host "  1. Run: plasma doctor"
Write-Host "  2. Launch HUD: plasma hud"
Write-Host "  3. Voice mode: plasma voice"
