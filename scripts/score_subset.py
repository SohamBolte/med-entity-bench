"""Score every test run on the same first-N test sentences (fallback when a run can't finish).

The free Groq tier allows 200K tokens per model per day, so a test run may not reach all
5,865 sentences within the free-tier limits. Runs process the test set in corpus order (fixed
consecutive batches), so each unfinished run has completed a PREFIX of the test set.
This script scores all runs -- finished or not, LLM or encoder -- on the longest prefix
they have all completed, so the comparison stays on identical sentences.

    python scripts/score_subset.py                 # largest common prefix of all test runs
    python scripts/score_subset.py --n 3000        # a fixed prefix (every run must have it)
    python scripts/score_subset.py --exclude some-model-id --update-doc

Sources, per model id:
  * an LLM run cache   data/llm_cache/<id>__bc5cdr__test.partial.jsonl (finished or not)
  * a prediction file  results/predictions/<id>__bc5cdr__test.jsonl (encoders, GLiNER, ...)
The cache is preferred when both exist, because it carries the per-request token counts.

Writes results/metrics/subset/test_first<N>.json and prints a markdown table; with
--update-doc the table also goes between the AUTO:SUBSET markers in docs/LLM_FINDINGS.md.
Nothing here changes the run caches or the prediction files.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR, RESULTS_DIR          # noqa: E402
from src.data import _read_jsonl                       # noqa: E402
from src.evaluate import bio_to_spans, evaluate_llm, score  # noqa: E402

DATASET = "bc5cdr"
CACHE_DIR = DATA_DIR / "llm_cache"
PRED_DIR = RESULTS_DIR / "predictions"
OUT_DIR = RESULTS_DIR / "metrics" / "subset"
DOC = ROOT / "docs" / "LLM_FINDINGS.md"
START, END = "<!-- AUTO:SUBSET:START -->", "<!-- AUTO:SUBSET:END -->"
# every batch size used so far divides this, so the default prefix never splits a request
ALIGN = 20


def read_jsonl_tolerant(path):
    """Rows of a JSONL file, skipping a half-written or unreadable line (a run may be writing it)."""
    rows = []
    for line in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def find_runs(cache_dir=CACHE_DIR, pred_dir=PRED_DIR):
    """{model_id: (kind, path)} for every test run; kind is 'cache' or 'predictions'."""
    runs = {}
    for path in sorted(Path(pred_dir).glob(f"*__{DATASET}__test.jsonl")):
        runs[path.name.split("__")[0]] = ("predictions", path)
    for path in sorted(Path(cache_dir).glob(f"*__{DATASET}__test.partial.jsonl")):
        runs[path.name.split("__")[0]] = ("cache", path)
    return runs


def load_records(kind, path):
    """{sentence id: record}. A prediction file's meta decides whether raw outputs are LLM replies."""
    records = {r["id"]: r for r in read_jsonl_tolerant(path) if "id" in r}
    is_llm = kind == "cache"
    if kind == "predictions":
        meta = path.with_suffix(".meta.json")
        is_llm = meta.exists() and json.loads(meta.read_text()).get("family") == "llm"
    return records, is_llm


def prefix_length(records, sentences):
    """How many sentences from the start of the test set this run has completed."""
    n = 0
    for s in sentences:
        if s["id"] not in records:
            break
        n += 1
    return n


def subset_metrics(sentences, records, is_llm):
    """Metrics for one run on `sentences` (all of which must be in `records`)."""
    recs = [records[s["id"]] for s in sentences]
    gold = [bio_to_spans(s["tags"]) for s in sentences]
    m = score(gold, [{tuple(sp) for sp in r["spans"]} for r in recs])
    m["n_sentences"] = len(recs)
    lat = [r.get("latency_ms") for r in recs if r.get("latency_ms") is not None]
    m["mean_latency_ms_per_sentence"] = round(sum(lat) / len(lat), 1) if lat else None
    m["total_cost_usd"] = round(sum(r.get("cost_usd") or 0.0 for r in recs), 6)
    if is_llm:
        rates = evaluate_llm(sentences, [r.get("raw_output") for r in recs])
        for key in ("invalid_output_rate", "hallucination_rate", "wrong_type_rate"):
            m[key] = rates[key]
    if recs and "batch_index" in recs[0]:
        # each request's tokens split over the sentences it carried (exact when no request is
        # cut by the prefix, which the default ALIGN guarantees)
        size = {}
        for r in records.values():
            size[r["batch_index"]] = size.get(r["batch_index"], 0) + 1
        requests = {r["batch_index"] for r in recs}
        m["n_requests"] = len(requests)
        m["requests_cut_by_prefix"] = sum(
            1 for b in requests if sum(1 for r in recs if r["batch_index"] == b) != size[b])
        m["tokens_in"] = round(sum(r["request_tokens_in"] / size[r["batch_index"]] for r in recs))
        m["tokens_out"] = round(sum(r["request_tokens_out"] / size[r["batch_index"]] for r in recs))
    return m


def table(results, n, total):
    """Markdown table, best strict F1 first."""
    lines = [f"Scored on the first **{n:,} of {total:,}** test sentences (corpus order), identical for every run.",
             "",
             "| run | strict F1 | partial F1 | Chem F1 | Dis F1 | P | R | invalid | ungrounded | ms/sentence |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for model_id, m in sorted(results.items(), key=lambda kv: -kv[1]["strict"]["micro"]["f1"]):
        s = m["strict"]
        pct = lambda k: f"{m[k]:.2%}" if k in m else "–"  # noqa: E731
        lat = m["mean_latency_ms_per_sentence"]
        lines.append(f"| {model_id} | {s['micro']['f1']:.4f} | {m['partial']['micro']['f1']:.4f} "
                     f"| {s['Chemical']['f1']:.4f} | {s['Disease']['f1']:.4f} | {s['micro']['precision']:.4f} "
                     f"| {s['micro']['recall']:.4f} | {pct('invalid_output_rate')} | {pct('hallucination_rate')} "
                     f"| {'–' if lat is None else f'{lat:.0f}'} |")
    return "\n".join(lines)


def update_doc(body, doc=DOC):
    """Put the table between the AUTO:SUBSET markers, adding the section if it is missing."""
    text = doc.read_text()
    if START not in text:
        text = text.rstrip() + ("\n\n## Common-subset test scores (auto-generated)\n\n"
                                "Fallback comparison for runs that could not finish the full test set; "
                                "see `scripts/score_subset.py`.\n\n" + START + "\n" + END + "\n")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    doc.write_text(f"{head}{START}\n{body}\n{END}{tail}")


def main(argv=None):
    """Score all test runs on their common prefix, write the JSON and optionally update the findings doc."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, help="score the first N test sentences (default: largest common prefix)")
    ap.add_argument("--exclude", nargs="*", default=[], help="model ids to leave out")
    ap.add_argument("--only", nargs="*", help="score only these model ids")
    ap.add_argument("--update-doc", action="store_true", help="write the table into docs/LLM_FINDINGS.md")
    args = ap.parse_args(argv)

    sentences = _read_jsonl(DATA_DIR / DATASET / "test.jsonl")
    runs = {k: v for k, v in find_runs().items()
            if k not in args.exclude and (args.only is None or k in args.only)}
    if not runs:
        raise SystemExit("no test runs found")
    loaded = {k: load_records(*v) for k, v in runs.items()}
    done = {k: prefix_length(recs, sentences) for k, (recs, _) in loaded.items()}
    for k in sorted(done):
        print(f"{k}: {done[k]}/{len(sentences)} test sentences done ({runs[k][0]})")

    if args.n is not None:
        short = [k for k, d in done.items() if d < args.n]
        if short:
            raise SystemExit(f"--n {args.n} is more than these runs have done: {short}")
        n = args.n
    else:
        n = min(done.values())
        n = n if n == len(sentences) else n - n % ALIGN
    if n <= 0:
        raise SystemExit("no common completed prefix to score")

    subset = sentences[:n]
    results = {k: subset_metrics(subset, recs, is_llm) for k, (recs, is_llm) in loaded.items()}
    for k, m in results.items():
        m["source"] = runs[k][0]
        m["run_sentences_done"] = done[k]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"test_first{n}.json"
    out.write_text(json.dumps({"n": n, "total_test_sentences": len(sentences), "runs": results}, indent=2))
    body = table(results, n, len(sentences))
    print(f"\n{body}\n\nwrote {out.relative_to(ROOT)}")
    if args.update_doc:
        update_doc(body)
        print(f"updated {DOC.relative_to(ROOT)}")
    return results


if __name__ == "__main__":
    main()
