"""Export unfinished LLM test runs as contract prediction files covering what they completed.

A Groq run limited by the free tier may not reach all 5,865 test sentences. This writes
results/predictions/<model_id>-partial__bc5cdr__test.jsonl (+ .meta.json) from the run cache,
covering the completed prefix of the test set, so the app and the zip can include it.

    python scripts/export_partial.py            # every unfinished test run in data/llm_cache/

The "-partial" suffix keeps it apart from the real test file: the run itself can keep going,
and its own guard ("test predictions already exist") is never tripped. Re-running replaces
the export with the latest progress. Finished runs are skipped (they have their own file).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.config import DATA_DIR, RESULTS_DIR             # noqa: E402
from src.data import _read_jsonl                          # noqa: E402
from src.schema import Prediction, RunMeta, write_predictions  # noqa: E402
from score_subset import prefix_length, read_jsonl_tolerant    # noqa: E402

DATASET = "bc5cdr"
CACHE_DIR = DATA_DIR / "llm_cache"
PRED_DIR = RESULTS_DIR / "predictions"


def export_run(stem, sentences, cache_dir=CACHE_DIR, pred_dir=PRED_DIR):
    """Write the partial file for one run stem (<model_id>__bc5cdr__test). Returns n exported or None."""
    model_id = stem.split("__")[0]
    if (Path(pred_dir) / f"{stem}.jsonl").exists():
        return None                                    # finished: the real file exists
    config = json.loads((Path(cache_dir) / f"{stem}.config.json").read_text())
    records = {r["id"]: r for r in read_jsonl_tolerant(Path(cache_dir) / f"{stem}.partial.jsonl")}
    n = prefix_length(records, sentences)
    if config["batch_size"] > 1:
        n -= n % config["batch_size"]                  # whole requests only, so token totals are exact
    if n == 0:
        return 0
    recs = [records[s["id"]] for s in sentences[:n]]
    fields = Prediction.__dataclass_fields__
    preds = [Prediction(**{k: v for k, v in r.items() if k in fields}) for r in recs]
    per_request = {r["batch_index"]: r for r in recs}
    settings = {k: config[k] for k in ("backend", "model", "variant", "batch_size", "reasoning_effort",
                                       "max_tokens", "json_mode", "prompt_sha1")}
    settings.update({
        "partial": True, "source_model_id": model_id,
        "n_sentences": n, "n_test_sentences": len(sentences),
        "coverage_note": f"first {n} of {len(sentences)} test sentences in corpus order "
                         f"(free-tier daily token limit); score on the same prefix as other runs",
        "n_requests": len(per_request),
        "tokens_in": sum(r["request_tokens_in"] for r in per_request.values()),
        "tokens_out": sum(r["request_tokens_out"] for r in per_request.values()),
        "price_in_per_mtok": config.get("price_in"), "price_out_per_mtok": config.get("price_out"),
        "latency_note": "latency_ms is the request time divided by batch_size" if config["batch_size"] > 1
                        else "latency_ms is the successful API call only (no retry waits)",
    })
    meta = RunMeta(model_id=f"{model_id}-partial", family="llm",
                   train_size=config["k"] or 0, seed=config["seed"], owner="soham", settings=settings)
    write_predictions(preds, meta, DATASET, "test", pred_dir)
    return n


def main():
    """Export every unfinished test run found in the LLM cache."""
    sentences = _read_jsonl(DATA_DIR / DATASET / "test.jsonl")
    for cfg in sorted(CACHE_DIR.glob(f"*__{DATASET}__test.config.json")):
        stem = cfg.name[: -len(".config.json")]
        n = export_run(stem, sentences)
        if n is None:
            print(f"{stem}: finished, nothing to export")
        else:
            print(f"{stem}: exported {n}/{len(sentences)} sentences as {stem.split('__')[0]}-partial")


if __name__ == "__main__":
    main()
