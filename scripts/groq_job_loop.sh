#!/bin/bash
# Run scripts/groq_test_job.sh now and then every hour until every Groq test run in the plan
# has written its predictions (or the safety date passes). Start it in the background with:
#   nohup caffeinate -i bash scripts/groq_job_loop.sh > data/logs/groq_loop.out 2>&1 &
# (A launchd job cannot be used while the repo is in ~/Desktop: macOS blocks background
# jobs from reading Desktop without Full Disk Access.) If the Mac restarts, start it again.
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
PLAN="${GROQ_PLAN:-scripts/groq_test_plan.txt}"
STOP_AFTER="2026-12-20"
all_done() {
  while IFS='|' read -r model_id args; do
    [[ -z "$model_id" || "$model_id" == \#* ]] && continue
    [[ -f "results/predictions/${model_id}__bc5cdr__test.jsonl" ]] || return 1
  done < "$PLAN"
  return 0
}
while true; do
  bash scripts/groq_test_job.sh
  if all_done; then echo "$(date '+%F %T') all Groq test runs finished; loop exiting"; exit 0; fi
  if [[ "$(date +%F)" > "$STOP_AFTER" ]]; then echo "$(date '+%F %T') past $STOP_AFTER; loop exiting"; exit 0; fi
  sleep 3600
done
