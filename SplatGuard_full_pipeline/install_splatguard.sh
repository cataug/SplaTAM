#!/usr/bin/env bash

ROOT="/home/tahiti/SplaTAM"

cd "$ROOT" || {
  echo "Cannot open $ROOT"
}

if command -v python3 >/dev/null 2>&1; then
  echo "=== PYTHON ==="
  python3 --version

  echo
  echo "=== INSTALLING EXTRA PACKAGES INTO CURRENT SPLATAM ENVIRONMENT ==="
  python3 -m pip install -r requirements_splatguard.txt

  echo
  echo "=== CREATING INSTRUMENTED SPLATAM RUNNER ==="
  python3 scripts/patch_splatam.py

  echo
  echo "=== SYNTAX CHECK ==="
  python3 -m compileall -q splatguard scripts/patch_splatam.py scripts/splatguard_slam.py

  echo
  echo "=== SYNTHETIC PIPELINE SMOKE ==="
  PYTHONPATH="$ROOT" python3 scripts/smoke_splatguard.py

  echo
  echo "=== DOCTOR ==="
  python3 -m splatguard.cli doctor

  echo
  echo "Installation finished. Next run: python3 -m splatguard.cli smoke-gpu"
else
  echo "python3 is not available in PATH"
fi
