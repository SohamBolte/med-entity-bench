"""Rebuild the results tables in docs/LLM_FINDINGS.md from results/metrics/ and the run caches.

Run after any LLM run (the daily Groq job runs it automatically):

    python scripts/summarize_llm_runs.py

Only the text between the AUTO markers is replaced; the hand-written findings around
them are kept. Also appends one line per call to the progress log section, so
multi-day test runs leave a dated record of how far each run got.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR, RESULTS_DIR  # noqa: E402

DOC = ROOT / "docs" / "LLM_FINDINGS.md"
CACHE_DIR = DATA_DIR / "llm_cache"
START, END = "<!-- AUTO:RESULTS:START -->", "<!-- AUTO:RESULTS:END -->"
LOG_START, LOG_END = "<!-- AUTO:PROGRESS:START -->", "<!-- AUTO:PROGRESS:END -->"


def load_runs():
    """[(model_id, dataset, split, metrics, settings)] for every finished run."""
    runs = []
    for path in sorted((RESULTS_DIR / "metrics").glob("*.json")):
        model_id, dataset, split = path.stem.split("__")
        meta_path = RESULTS_DIR / "predictions" / f"{path.stem}.meta.json"
        settings = json.loads(meta_path.read_text())["settings"] if meta_path.exists() else {}
        runs.append((model_id, dataset, split, json.loads(path.read_text()), settings))
    return runs


def results_table(runs):
    """Markdown table: one row per finished run, grouped by split."""
    lines = []
    for split in ("validation", "test", "train"):
        rows = [r for r in runs if r[2] == split]
        if not rows:
            continue
        lines += [f"### {split.capitalize()}", "",
                  "| run | n | strict F1 | partial F1 | Chem F1 | Dis F1 | invalid | ungrounded "
                  "| ms/sentence | requests | tokens in / out |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for model_id, _, _, m, _ in sorted(rows, key=lambda r: -r[3]["strict"]["micro"]["f1"]):
            lat = m.get("mean_latency_ms", m.get("amortized_latency_ms_per_sentence", 0))
            lines.append(
                f"| {model_id} | {m['n_sentences']} | {m['strict']['micro']['f1']:.4f} "
                f"| {m['partial']['micro']['f1']:.4f} | {m['strict']['Chemical']['f1']:.4f} "
                f"| {m['strict']['Disease']['f1']:.4f} | {m['invalid_output_rate']:.2%} "
                f"| {m['hallucination_rate']:.2%} | {lat:.0f} | {m['n_requests']} "
                f"| {m['tokens_in']:,} / {m['tokens_out']:,} |")
        lines.append("")
    lines.append("ms/sentence: batched runs show the request time divided by its sentences. "
                 "Ungrounded = predicted strings not found in the sentence (\"hallucination rate\").")
    return "\n".join(lines)


def progress_line():
    """One dated line with sentences done and tokens used for every unfinished test run."""
    parts = []
    for cfg_path in sorted(CACHE_DIR.glob("*__test.config.json")):
        stem = cfg_path.name[: -len(".config.json")]
        cfg = json.loads(cfg_path.read_text())
        partial = CACHE_DIR / f"{stem}.partial.jsonl"
        done, per_request = 0, {}
        if partial.exists():
            for line in partial.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done += 1
                per_request.setdefault(r["batch_index"], r["request_tokens_in"] + r["request_tokens_out"])
        total = cfg["limit"] or 5865
        parts.append(f"{cfg['model_id']}: {min(done, total)}/{total} sentences, "
                     f"{sum(per_request.values()):,} tokens so far")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"- {stamp}: " + ("; ".join(parts) if parts else "no test runs started yet")


def replace_between(text, start, end, body):
    """Replace the text between two marker comments (markers kept)."""
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{body}\n{end}{tail}"


def main():
    """Refresh the tables and append a progress line."""
    text = DOC.read_text()
    text = replace_between(text, START, END, results_table(load_runs()))
    old_log = text.split(LOG_START, 1)[1].split(LOG_END, 1)[0].strip()
    text = replace_between(text, LOG_START, LOG_END, "\n".join(filter(None, [old_log, progress_line()])))
    DOC.write_text(text)
    print(f"updated {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
