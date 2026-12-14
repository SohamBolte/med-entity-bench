#!/usr/bin/env bash
# Unattended local runs, one model after another (Ollama serves one model well at a time):
#   for each model: validation zero-shot and few-shot on the same 500 sentences,
#   pick the variant with the higher strict F1 (tie -> zero-shot, the simpler prompt),
#   run the full test set with it, unload the model, refresh the findings tables.
#
#   nohup caffeinate -i bash scripts/local_chain.sh > data/logs/local_chain.out 2>&1 &
#
# Every step is resumable (the run caches) and skipped when its output already exists, so
# the chain can simply be started again after a crash or a restart. Override the model list
# with LOCAL_MODELS="llama3.1:8b gemma3:12b".
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=data/logs/local_chain.log
MODELS=${LOCAL_MODELS:-"llama3.1:8b gemma3:12b"}
mkdir -p data/logs
LOCK=data/logs/local_chain.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "another local chain is running ($LOCK)"; exit 1; fi
trap 'rmdir "$LOCK"' EXIT

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

slug() {  # same id rule as scripts/run_llm.py default_model_id
  $PY -c "import sys; sys.path.insert(0,'scripts'); from run_llm import default_model_id as d; print(d(sys.argv[1], sys.argv[2], 5, 13, limit=(int(sys.argv[3]) if sys.argv[3] else None)))" "$@"
}

run_step() {  # run_step <log name> <args...>: up to 3 attempts (e.g. if Ollama restarts mid-run)
  local name=$1; shift
  for attempt in 1 2 3; do
    log "start $name (attempt $attempt)"
    $PY -u scripts/run_llm.py --backend ollama "$@" >> "data/logs/$name.log" 2>&1
    local rc=$?
    if [ $rc = 0 ]; then log "done $name"; return 0; fi
    log "failed $name (exit $rc), retrying in 60 s"; sleep 60
  done
  log "GAVE UP on $name"; return 1
}

variant_args() {  # few-shot settings match the other local run (k=5, seed 13)
  if [ "$1" = fsrand ]; then echo "--variant fsrand --k 5 --seed 13"; else echo "--variant zs"; fi
}

for model in $MODELS; do
  log "=== $model ==="
  # wait for the model to be downloaded (ollama pull may still be running), at most 2 h
  for _ in $(seq 240); do ollama list | awk '{print $1}' | grep -qx "$model" && break; sleep 30; done
  if ! ollama list | awk '{print $1}' | grep -qx "$model"; then log "$model is not downloaded; skipping"; continue; fi
  ok=1
  for v in zs fsrand; do
    id=$(slug "$model" "$v" 500)
    if [ -f "results/metrics/${id}__bc5cdr__validation.json" ]; then log "skip $id (done)"; continue; fi
    run_step "${id}__validation" --model "$model" $(variant_args "$v") --limit 500 || ok=0
  done
  if [ $ok = 0 ]; then log "validation incomplete for $model; skipping its test run"; ollama stop "$model"; continue; fi

  best=$($PY - "$(slug "$model" zs 500)" "$(slug "$model" fsrand 500)" 2>>"$LOG" <<'EOF'
import json, sys
f1 = {}
for v, mid in zip(("zs", "fsrand"), sys.argv[1:]):
    f1[v] = json.load(open(f"results/metrics/{mid}__bc5cdr__validation.json"))["strict"]["micro"]["f1"]
print("fsrand" if f1["fsrand"] > f1["zs"] else "zs")
print(f"zs {f1['zs']:.4f} fsrand {f1['fsrand']:.4f}", file=sys.stderr)
EOF
  )
  log "$model validation picks $best"
  id=$(slug "$model" "$best" "")
  if [ -f "results/predictions/${id}__bc5cdr__test.jsonl" ]; then
    log "skip $id test (done)"
  else
    run_step "${id}__test" --model "$model" $(variant_args "$best") --split test
  fi
  ollama stop "$model"
  $PY scripts/summarize_llm_runs.py >> "$LOG" 2>&1
  $PY scripts/score_subset.py --update-doc >> "$LOG" 2>&1 || true
done
log "local chain finished"
