#!/usr/bin/env bash
set -euo pipefail

echo "[1/4] Checking GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
  echo "nvidia-smi not found; continuing on CPU."
fi

echo "[2/4] Installing dependencies"
python3 - <<'PY'
import importlib.util
print("torch installed:", importlib.util.find_spec("torch") is not None)
PY

pip install --upgrade pip
pip install -r requirements-l4.txt
pip install -e . --no-deps

echo "[3/4] Running environment check"
python3 -m seg_kd doctor

echo "[4/4] Running unit tests"
python3 -m unittest discover -s tests -v
echo "Environment setup complete."
