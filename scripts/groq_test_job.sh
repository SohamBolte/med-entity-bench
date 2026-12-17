#!/bin/bash
# Resume the Groq TEST runs listed in scripts/groq_test_plan.txt until all are finished.
#
# Started every hour by scripts/groq_job_loop.sh. Each start resumes every
# unfinished run in parallel (one process per model: limits are per model). A run that hits
# Groq's daily cap stops cleanly (exit 2) and continues at a later start. When every run has
# written its test predictions, the job uninstalls itself. Safe to run by hand, too.
#
# Plan file format, one run per line:   <model_id>|<run_llm.py arguments>
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
PLAN="${GROQ_PLAN:-scripts/groq_test_plan.txt}"
LOGDIR="data/logs"; mkdir -p "$LOGDIR"
LOCK="data/llm_cache/.groq_test_job.lock"
LABEL="io.github.sohambolte.med-entity-bench.groq-test-job"
STOP_AFTER="2026-12-20"          # safety net: never keep running past this date

log() { echo "$(date '+%F %T') $*" >> "$LOGDIR/groq_job.log"; }

uninstall() {
  log "uninstalling job: $1"
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null
  rm -f "$HOME/Library/LaunchAgents/$LABEL.plist"
}

if [[ "$(date +%F)" > "$STOP_AFTER" ]]; then uninstall "past $STOP_AFTER"; exit 0; fi
mkdir -p data/llm_cache
if ! mkdir "$LOCK" 2>/dev/null; then log "previous start still running; skipping"; exit 0; fi
trap 'rmdir "$LOCK"' EXIT

pids=(); ids=()
while IFS='|' read -r model_id args; do
  [[ -z "$model_id" || "$model_id" == \#* ]] && continue
  if [[ -f "results/predictions/${model_id}__bc5cdr__test.jsonl" ]]; then continue; fi
  log "starting $model_id"
  # shellcheck disable=SC2086
  caffeinate -i .venv/bin/python -u scripts/run_llm.py --split test --model-id "$model_id" $args \
      >> "$LOGDIR/${model_id}__test.log" 2>&1 &
  pids+=($!); ids+=("$model_id")
done < "$PLAN"

for i in "${!pids[@]}"; do
  wait "${pids[$i]}"; code=$?
  case $code in
    0) log "${ids[$i]}: FINISHED the test set" ;;
    2) log "${ids[$i]}: daily cap reached, will resume at a later start" ;;
    *) log "${ids[$i]}: exited with code $code (see $LOGDIR/${ids[$i]}__test.log)" ;;
  esac
done

.venv/bin/python scripts/summarize_llm_runs.py >> "$LOGDIR/groq_job.log" 2>&1
.venv/bin/python scripts/score_subset.py --update-doc >> "$LOGDIR/groq_job.log" 2>&1 || true

remaining=0
while IFS='|' read -r model_id args; do
  [[ -z "$model_id" || "$model_id" == \#* ]] && continue
  [[ -f "results/predictions/${model_id}__bc5cdr__test.jsonl" ]] || remaining=$((remaining + 1))
done < "$PLAN"
if [[ $remaining -eq 0 ]]; then uninstall "all test runs finished"; fi
exit 0
