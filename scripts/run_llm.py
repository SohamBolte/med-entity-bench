"""Run a prompted LLM over a BC5CDR split and write predictions in the contract format.

Examples (run from the repo root, after `python -m src.data`):

    # local model via Ollama, zero-shot, on a fixed 500-sentence validation sample
    python scripts/run_llm.py --backend ollama --model qwen2.5:7b --variant zs --limit 500

    # Groq free tier, 5 random few-shot examples (seed 13); pass the paid-tier list prices
    # (USD per 1M tokens, from the provider's pricing page) so cost_usd is meaningful
    python scripts/run_llm.py --backend groq --model openai/gpt-oss-120b --variant fsrand \
        --k 5 --seed 13 --limit 500 --price-in <input price> --price-out <output price>

Runs are resumable: every finished sentence is appended to data/llm_cache/, so if a
free-tier limit or a crash stops the run, the same command continues where it left off.
"""
import argparse
import json
import random
import re
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_DIR, RESULTS_DIR          # noqa: E402
from src.data import _read_jsonl                       # noqa: E402
from src.evaluate import evaluate_llm                  # noqa: E402
from src.models.llm import LLMModel, make_backend      # noqa: E402
from src.prompts import BASE_INSTRUCTIONS, GUIDELINES  # noqa: E402
from src.retrieval import RandomSelector               # noqa: E402
from src.schema import Prediction, RunMeta, write_predictions  # noqa: E402

CACHE_DIR = DATA_DIR / "llm_cache"
METRICS_DIR = RESULTS_DIR / "metrics"


def default_model_id(model, variant, k=None, seed=None):
    """Contract-style id, e.g. ("qwen2.5:7b", "fsrand", 5, 13) -> "qwen25-7b-fsrand-k5-s13"."""
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower().replace(".", "")).strip("-")
    parts = [slug, variant]
    if variant.startswith("fs"):
        parts.append(f"k{k}")
    if variant == "fsrand":
        parts.append(f"s{seed}")
    return "-".join(parts)


def sample_sentences(sentences, limit=None, sample_seed=0):
    """A fixed random sample of `limit` sentences, kept in corpus order (all of them if limit is None).

    The same sample_seed gives the same sentences for every model, so runs stay comparable.
    """
    if limit is None or limit >= len(sentences):
        return list(sentences)
    keep = sorted(random.Random(sample_seed).sample(range(len(sentences)), limit))
    return [sentences[i] for i in keep]


def load_cache(path):
    """Finished sentences from an earlier, interrupted run: {id: cache record}."""
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["id"]: r for r in map(json.loads, filter(str.strip, f))}


def run(model, sentences, cache_path, log_every=25):
    """Predict every sentence not already in the cache, appending each result as it finishes."""
    cache = load_cache(cache_path)
    todo = [s for s in sentences if s["id"] not in cache]
    print(f"{len(sentences) - len(todo)} sentences already done, {len(todo)} to go")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "a") as f:
        for i, sent in enumerate(todo, 1):
            before_in, before_out = model.tokens_in, model.tokens_out
            pred = model.predict([sent])[0]
            record = asdict(pred)
            record["tokens_in"] = model.tokens_in - before_in
            record["tokens_out"] = model.tokens_out - before_out
            f.write(json.dumps(record) + "\n")
            f.flush()
            cache[sent["id"]] = record
            if i % log_every == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  last latency {pred.latency_ms:.0f} ms")
    return [cache[s["id"]] for s in sentences]


def parse_args(argv=None):
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", required=True, choices=["ollama", "groq", "gemini"])
    p.add_argument("--model", required=True, help="backend model name, e.g. qwen2.5:7b")
    p.add_argument("--variant", default="zs", choices=["zs", "guide", "fsrand"])
    p.add_argument("--k", type=int, default=5, help="few-shot examples")
    p.add_argument("--seed", type=int, default=13, help="seed for random few-shot examples")
    p.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    p.add_argument("--limit", type=int, default=None, help="run on a fixed random sample of N sentences")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--model-id", default=None, help="override the automatic model_id")
    p.add_argument("--price-in", type=float, default=None, help="list price, USD per 1M input tokens")
    p.add_argument("--price-out", type=float, default=None, help="list price, USD per 1M output tokens")
    p.add_argument("--owner", default="soham")
    return p.parse_args(argv)


def main(argv=None):
    """Run one configuration end to end: predict, write contract files, print and save scores."""
    args = parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")   # API keys from the repo-root .env
    except ImportError:
        pass

    dataset = "bc5cdr"
    sentences = sample_sentences(_read_jsonl(DATA_DIR / dataset / f"{args.split}.jsonl"),
                                 args.limit, args.sample_seed)
    selector = None
    if args.variant == "fsrand":
        selector = RandomSelector(_read_jsonl(DATA_DIR / dataset / "train.jsonl"), args.k, args.seed)
    model_id = args.model_id or default_model_id(args.model, args.variant, args.k, args.seed)

    backend = make_backend(args.backend, args.model)
    model = LLMModel(backend, model_id, args.variant, selector, args.price_in, args.price_out)
    print(f"{model_id}: {args.backend}/{args.model} on {dataset} {args.split} ({len(sentences)} sentences)")

    records = run(model, sentences, CACHE_DIR / f"{model_id}__{dataset}__{args.split}.partial.jsonl")
    fields = Prediction.__dataclass_fields__
    preds = [Prediction(**{k: v for k, v in r.items() if k in fields}) for r in records]

    tokens_in = sum(r["tokens_in"] for r in records)
    tokens_out = sum(r["tokens_out"] for r in records)
    settings = {
        "backend": args.backend, "model": args.model, "variant": args.variant,
        "n_sentences": len(sentences), "limit": args.limit, "sample_seed": args.sample_seed,
        "price_in_per_mtok": args.price_in, "price_out_per_mtok": args.price_out,
        "cost_note": "cost_usd is the list-price equivalent; runs used free tiers or local hardware",
        "tokens_in": tokens_in, "tokens_out": tokens_out,
        "system_prompt": BASE_INSTRUCTIONS + ("\n\n" + GUIDELINES if args.variant == "guide" else ""),
    }
    if selector:
        settings.update(selector.describe())
    meta = RunMeta(model_id=model_id, family="llm", train_size=args.k if selector else 0,
                   seed=args.seed if selector else None, owner=args.owner, settings=settings)
    path = write_predictions(preds, meta, dataset, args.split)

    scores = evaluate_llm(sentences, [p.raw_output for p in preds])
    scores.update({"total_cost_usd": round(sum(p.cost_usd for p in preds), 6),
                   "mean_latency_ms": round(sum(p.latency_ms for p in preds) / max(len(preds), 1), 1),
                   "tokens_in": tokens_in, "tokens_out": tokens_out})
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / f"{model_id}__{dataset}__{args.split}.json", "w") as f:
        json.dump(scores, f, indent=2)

    print(f"wrote {path}")
    print(f"strict F1 {scores['strict']['micro']['f1']:.4f} | partial F1 {scores['partial']['micro']['f1']:.4f}"
          f" | invalid {scores['invalid_output_rate']:.2%} | hallucinated {scores['hallucination_rate']:.2%}"
          f" | mean latency {scores['mean_latency_ms']:.0f} ms | list-price cost ${scores['total_cost_usd']:.4f}")
    return scores


if __name__ == "__main__":
    main()
