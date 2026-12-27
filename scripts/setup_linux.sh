#!/usr/bin/env bash
# PLASMA — Linux / WSL2 Laptop Bootstrap Script
set -euo pipefail

echo "=== PLASMA Linux / WSL2 Setup ==="
python3 scripts/detect_gpu.py

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

python3 -m pip install --upgrade pip
pip install -e ".[voice,gpu,dev]"

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

echo ""
echo "Setup complete! Try:"
echo "  plasma doctor"
echo "  plasma hud"
echo "  plasma voice"
