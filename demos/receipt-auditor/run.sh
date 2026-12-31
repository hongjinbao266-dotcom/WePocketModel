#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python demos/receipt-auditor/app.py preview "$@"
