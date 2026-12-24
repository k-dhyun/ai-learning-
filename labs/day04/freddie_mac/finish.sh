#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
source .venv/bin/activate
X=runs/SFLLD/adabd2d039b17866
L=runs/SFLLD/f3bfe01638a27708
python check_labels.py "$X/data"
python verify_results.py "$X" "$L"
python sensitivity.py "$X" "$L"
python capture.py "$X" "$L"
python dashboard.py "$X" "$L"
python package_results.py "$X" "$L"
