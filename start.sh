#!/usr/bin/env bash
# One-command paper desk. Demo mode, no API keys.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -q -r backend/requirements.txt

if [[ ! -f frontend/dist/index.html ]]; then
  (cd frontend && npm install && npm run build)
fi

export PYTHONPATH="${ROOT}/backend${PYTHONPATH:+:$PYTHONPATH}"
export NEXTTRADE_MODE="${NEXTTRADE_MODE:-demo}"
exec python -m uvicorn nexttrade.main:app --host "${NEXTTRADE_HOST:-0.0.0.0}" --port "${PORT:-8000}"
