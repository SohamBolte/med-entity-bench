#!/usr/bin/env bash
# One-time setup for the demo (macOS / Linux). Usage:
#   bash setup_demo.sh             # app + saved results (no models needed)
#   bash setup_demo.sh --encoder   # also install torch/transformers to run checkpoints/ live
# Then start it with:  .venv/bin/python demo.py
set -e
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if ! $PY -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "Python 3.10 or newer is needed (found: $($PY --version 2>&1)). Set PYTHON=/path/to/python3.x"; exit 1
fi
[ -d .venv ] || $PY -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements-demo.txt
if [ "${1:-}" = "--encoder" ]; then .venv/bin/pip install -q -r requirements-demo-encoder.txt; fi

if [ ! -f data/bc5cdr/test.jsonl ]; then
  echo "Downloading BC5CDR (one time, ~10 MB)..."
  .venv/bin/python -m src.data
fi

echo
echo "Local LLMs for the Live tab (optional):"
MODELS=$(.venv/bin/python -c "
import json, glob
seen = set()
for p in glob.glob('results/predictions/*__bc5cdr__test.meta.json'):
    s = json.load(open(p)).get('settings', {})
    if s.get('backend') == 'ollama': seen.add(s['model'])
print(' '.join(sorted(seen)))")
if command -v ollama >/dev/null 2>&1 && ollama list >/dev/null 2>&1; then
  for m in $MODELS; do
    if ollama list | awk '{print $1}' | grep -qx "$m"; then echo "  ready:   $m"
    else echo "  missing: $m   ->  ollama pull $m"; fi
  done
else
  echo "  Ollama is not running or not installed (https://ollama.com/download)."
  echo "  The demo works without it; only the Live tab's local models need it."
  [ -d ollama_models ] && echo "  This folder includes the models: see DEMO.md, 'Using the bundled models'."
fi
echo
echo "Setup done. Start the demo with:  .venv/bin/python demo.py"
