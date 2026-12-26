#!/usr/bin/env bash
# R8 one-command reproduction: fresh clone + locked venv + gates + tests.
# Usage: bash scripts/reproduce.sh [--quick] [--repo URL_OR_PATH] [--ref REF]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python}"
exec "$PYTHON_BIN" "$SCRIPT_DIR/reproduce_r8.py" "$@"
