#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python=build/venv/bin/python
[[ -x "$python" ]] || { echo "Run scripts/install.sh first" >&2; exit 1; }
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
unset PYTHONPATH
case "${1:-}" in
    hardware) exec "$python" tools/preflight.py --hardware-only ;;
    check|worker|adapter) ;;
    *) echo "Usage: scripts/serve.sh hardware|check|worker|adapter" >&2; exit 2 ;;
esac
if [[ -n "${REDGUM_DIR:-}" ]]; then
    export REDGUM_MODEL="${REDGUM_MODEL:-$REDGUM_DIR/main.rad}"
    export REDGUM_DRAFT="${REDGUM_DRAFT:-$REDGUM_DIR/draft.rad}"
    export REDGUM_TOKENIZER="${REDGUM_TOKENIZER:-$REDGUM_DIR/metadata}"
fi
: "${REDGUM_TOKENIZER:?Set REDGUM_DIR or REDGUM_TOKENIZER}"
if [[ "$1" == adapter ]]; then
    exec "$python" -u server/adapter.py
fi
: "${REDGUM_MODEL:?Set REDGUM_DIR or REDGUM_MODEL}"
: "${REDGUM_DRAFT:?Set REDGUM_DIR or REDGUM_DRAFT}"
"$python" tests/check_package.py --formatter
if [[ "$1" == check ]]; then exec "$python" tools/preflight.py; fi
"$python" tools/preflight.py --launch
source profiles/dual-r9700.sh
exec "$python" -u server/serve.py "$REDGUM_MODEL" --folder "$REDGUM_TOKENIZER" \
    --workers 28 --slots 2464 --port 18081
