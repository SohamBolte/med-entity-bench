"""Run a prompted LLM over a BC5CDR split and write predictions in the contract format.

Examples (run from the repo root, after `python -m src.data`):

    # local model via Ollama, zero-shot, on a fixed 500-sentence validation sample
    python scripts/run_llm.py --backend ollama --model qwen2.5:7b --variant zs --limit 500

    # Groq free tier, 20 sentences per request, paced under 7000 tokens/minute; pass the
    # paid-tier list prices (USD per 1M tokens, from the provider's pricing page) for cost_usd
    python scripts/run_llm.py --backend groq --model openai/gpt-oss-120b --variant zs \
        --batch-size 20 --reasoning-effort low --max-tokens 3072 --tpm 7000 --limit 500 \
        --price-in <input price> --price-out <output price>

Runs are resumable: every finished request is appended to data/llm_cache/, so if a
free-tier limit or a crash stops the run, the same command continues where it left off.
The raw replies are kept in results/raw/ for error analysis.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_DIR, RESULTS_DIR          # noqa: E402
from src.data import _read_jsonl                       # noqa: E402
from src.evaluate import bio_to_spans, evaluate_llm, score  # noqa: E402
from src.models.llm import (FATAL_STATUS, NON_RETRYABLE_STATUS, LLMModel,  # noqa: E402
                            RequestCapReached, TokenPacer, make_backend, status_of)
from src.prompts import BASE_INSTRUCTIONS, BATCH_INSTRUCTIONS, GUIDELINES, build_batch_prompt, build_prompt  # noqa: E402,E501
from src.retrieval import RandomSelector               # noqa: E402
from src.schema import Prediction, RunMeta, prediction_path, write_predictions  # noqa: E402

CACHE_DIR = DATA_DIR / "llm_cache"
METRICS_DIR = RESULTS_DIR / "metrics"
RAW_DIR = RESULTS_DIR / "raw"
# raw_output prefix for sentences whose request failed permanently (e.g. HTTP 400/413);
# like the BATCH_* prefixes it is unparseable, so those sentences count as invalid output.
REQUEST_FAILED = "REQUEST_FAILED: "
OUTPUT_ERROR_PREFIXES = ("BATCH_INVALID", "BATCH_MISSING", "JSON_VALIDATE_FAILED", "REQUEST_FAILED")


def default_model_id(model, variant, k=None, seed=None, batch_size=1, reasoning_effort=None, limit=None):
    """Contract-style id, e.g. ("qwen2.5:7b", "fsrand", 5, 13) -> "qwen25-7b-fsrand-k5-s13".

    Batched runs get "-b{size}", a reasoning effort "-r{effort}" and a sample "-n{limit}", so
    runs with different settings never share a file name (e.g. "openai-gpt-oss-120b-zs-b20-rlow-n500").
    """
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower().replace(".", "")).strip("-")
    parts = [slug, variant]
    if variant.startswith("fs"):
        parts.append(f"k{k}")
    if variant == "fsrand":
        parts.append(f"s{seed}")
    if batch_size > 1:
        parts.append(f"b{batch_size}")
    if reasoning_effort:
        parts.append(f"r{reasoning_effort}")
    if limit:
        parts.append(f"n{limit}")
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
    """Finished sentences from an earlier, interrupted run: {id: cache record}.

    Crash-tolerant: a half-written last line (power loss, kill -9) is cut off and any
    unreadable line is skipped with a warning, so its batch is simply sent again.
    """
    if not path.exists():
        return {}
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        print(f"warning: dropping a half-written line at the end of {path.name}")
        with open(path, "r+b") as f:
            f.truncate(cut)
        data = data[:cut]
    cache = {}
    for n, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            cache[record["id"]] = record
        except (json.JSONDecodeError, KeyError, TypeError):
            print(f"warning: skipping unreadable line {n} of {path.name}")
    return cache


def append_lines(f, lines):
    """Write one request's records in a single write and force them to disk."""
    f.write("".join(lines))
    f.flush()
    os.fsync(f.fileno())


def run(model, sentences, cache_path, raw_path=None, log_every=25):
    """Predict every sentence not already in the cache, appending results as each request finishes.

    Sentences are grouped into FIXED consecutive batches of model.batch_size (by position in
    `sentences`), so a resumed run sends exactly the same batches as an uninterrupted one.
    A batch is re-sent only if one of its sentences is missing from the cache.

    Each record carries its batch index and the request's exact token counts and latency,
    so totals are computed once per request (no rounding from per-sentence shares).
    A request that fails permanently (HTTP 400/413/422) is recorded as REQUEST_FAILED for its
    sentences and the run continues; bad key / no access / unknown model (401/403/404) stop it.
    """
    cache = load_cache(cache_path)
    size = model.batch_size
    batches = [sentences[i:i + size] for i in range(0, len(sentences), size)]
    todo = [(j, b) for j, b in enumerate(batches) if any(s["id"] not in cache for s in b)]
    n_todo = sum(len(b) for _, b in todo)
    print(f"{len(sentences) - n_todo} sentences already done, {n_todo} to go "
          f"({len(todo)} requests of up to {size})")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    raw_file = None
    if raw_path is not None:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_file = open(raw_path, "a")
    done = 0
    try:
        with open(cache_path, "a") as f:
            for step, (j, batch) in enumerate(todo, 1):
                try:
                    preds = model.predict(batch)
                    req = dict(model.last_request)
                except RequestCapReached:
                    raise
                except Exception as exc:
                    status = status_of(exc)
                    if status not in NON_RETRYABLE_STATUS or status in FATAL_STATUS:
                        raise
                    print(f"  request {j} failed permanently (HTTP {status}); recorded as invalid: {exc}")
                    msg = REQUEST_FAILED + str(exc)
                    preds = [Prediction(id=s["id"], spans=[], raw_output=msg) for s in batch]
                    req = {"raw": msg, "tokens_in": 0, "tokens_out": 0, "latency_ms": 0.0, "note": "request_failed"}
                lines = []
                for pred in preds:
                    record = asdict(pred)
                    record.update(batch_index=j, request_tokens_in=req["tokens_in"],
                                  request_tokens_out=req["tokens_out"], request_latency_ms=req["latency_ms"],
                                  request_note=req.get("note"))
                    lines.append(json.dumps(record) + "\n")
                    cache[pred.id] = record
                append_lines(f, lines)
                if raw_file:
                    append_lines(raw_file, [json.dumps({"batch_index": j, "ids": [s["id"] for s in batch],
                                                        **req}) + "\n"])
                done += len(batch)
                if step % max(1, log_every // size) == 0 or step == len(todo):
                    print(f"  {done}/{n_todo} sentences, {model.n_requests} requests this session, "
                          f"last request {req['latency_ms']:.0f} ms, "
                          f"tokens this session {model.tokens_in + model.tokens_out}")
    finally:
        if raw_file:
            raw_file.close()
    return [cache[s["id"]] for s in sentences]


def request_totals(records):
    """Exact per-request totals: (n_requests, tokens_in, tokens_out, request latencies in ms)."""
    per_request = {}
    for r in records:
        per_request.setdefault(r["batch_index"], r)
    reqs = list(per_request.values())
    return (len(reqs), sum(r["request_tokens_in"] for r in reqs),
            sum(r["request_tokens_out"] for r in reqs), [r["request_latency_ms"] for r in reqs])


def compute_metrics(sentences, preds, records, batch_size):
    """Scores from the STORED spans (what anyone scoring the prediction file will get),
    plus output-quality rates, cost, latency and token totals."""
    gold = [bio_to_spans(s["tags"]) for s in sentences]
    metrics = score(gold, [{tuple(sp) for sp in p.spans} for p in preds])
    rates = evaluate_llm(sentences, [p.raw_output for p in preds])
    for key in ("invalid_output_rate", "hallucination_rate", "wrong_type_rate"):
        metrics[key] = rates[key]
    n_req, t_in, t_out, req_ms = request_totals(records)
    lat = sorted(p.latency_ms for p in preds)
    errors = {prefix: sum(1 for p in preds if str(p.raw_output or "").startswith(prefix))
              for prefix in OUTPUT_ERROR_PREFIXES}
    metrics.update({
        "n_sentences": len(preds), "n_requests": n_req, "batch_size": batch_size,
        "tokens_in": t_in, "tokens_out": t_out,
        "total_cost_usd": round(sum(p.cost_usd for p in preds), 6),
        # with batching, per-sentence latency is the request time divided by its sentences
        ("amortized_latency_ms_per_sentence" if batch_size > 1 else "mean_latency_ms"):
            round(sum(lat) / max(len(lat), 1), 1),
        "median_latency_ms_per_sentence": round(lat[len(lat) // 2], 1) if lat else 0.0,
        "mean_request_latency_ms": round(sum(req_ms) / max(len(req_ms), 1), 1),
        "sentences_with_output_errors": errors,
        # requests whose answer was recovered from a rejected tool call (tokens estimated)
        "requests_recovered_tool_call": sum(1 for r in {r["batch_index"]: r for r in records}.values()
                                            if r.get("request_note") == "recovered_tool_call"),
    })
    return metrics


def prompt_fingerprint(variant, batch_size, examples):
    """Hash of the exact prompt text, so a resume never mixes two versions of the prompt."""
    builder = build_batch_prompt if batch_size > 1 else build_prompt
    probe = [["probe"]] if batch_size > 1 else ["probe"]
    system, messages = builder(probe, variant, examples)
    return hashlib.sha1(json.dumps([system, messages]).encode()).hexdigest()[:12]


def check_config(config_path, config):
    """Refuse to resume a cache that was written with different settings (it would mix two runs)."""
    if config_path.exists():
        old = json.loads(config_path.read_text())
        if old != config:
            diff = {k: (old.get(k), config.get(k)) for k in set(old) | set(config) if old.get(k) != config.get(k)}
            raise SystemExit(f"cache {config_path.name} was made with different settings {diff}; "
                             f"use a new --model-id or delete the cache to start over")
    else:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True))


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
    p.add_argument("--batch-size", type=int, default=1, help="sentences per request (zs/guide/fsrand)")
    p.add_argument("--reasoning-effort", default=None,
                   help="Groq reasoning models: gpt-oss low/medium/high, qwen3 none/default/...")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="output token cap per request (default: 1024 Ollama, 4096 Groq/Gemini)")
    p.add_argument("--json-mode", default="schema", choices=["schema", "object"],
                   help="Groq: strict JSON-schema decoding (default) or plain JSON mode")
    p.add_argument("--tpm", type=int, default=None,
                   help="tokens-per-minute limit to pace under (Groq free tier is 8000; use ~7000)")
    p.add_argument("--overwrite", action="store_true",
                   help="allow replacing existing TEST predictions (test runs are once per configuration)")
    p.add_argument("--owner", default="soham")
    return p.parse_args(argv)


def main(argv=None):
    """Run one configuration end to end: predict, save metrics, then write the contract files."""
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
    model_id = args.model_id or default_model_id(args.model, args.variant, args.k, args.seed,
                                                 args.batch_size, args.reasoning_effort, args.limit)
    if args.split == "test" and prediction_path(model_id, dataset, "test").exists() and not args.overwrite:
        raise SystemExit(f"test predictions for {model_id} already exist; the test set is run once per "
                         f"configuration (pass --overwrite only if you really mean to replace them)")

    examples = selector.examples if selector else ()
    config = {"model_id": model_id, "backend": args.backend, "model": args.model, "variant": args.variant,
              "k": args.k if selector else None, "seed": args.seed if selector else None,
              "split": args.split, "limit": args.limit, "sample_seed": args.sample_seed,
              "batch_size": args.batch_size, "reasoning_effort": args.reasoning_effort,
              "max_tokens": args.max_tokens, "json_mode": args.json_mode,
              "price_in": args.price_in, "price_out": args.price_out,
              "prompt_sha1": prompt_fingerprint(args.variant, args.batch_size, examples)}
    stem = f"{model_id}__{dataset}__{args.split}"
    check_config(CACHE_DIR / f"{stem}.config.json", config)

    backend_kwargs = {"reasoning_effort": args.reasoning_effort, "json_mode": args.json_mode}
    if args.max_tokens:
        backend_kwargs["max_tokens"] = args.max_tokens
    backend = make_backend(args.backend, args.model, **backend_kwargs)
    model = LLMModel(backend, model_id, args.variant, selector, args.price_in, args.price_out,
                     batch_size=args.batch_size, pacer=TokenPacer(args.tpm))
    print(f"{model_id}: {args.backend}/{args.model} on {dataset} {args.split} ({len(sentences)} sentences)")
    if hasattr(backend, "warm_up"):
        backend.warm_up()

    try:
        records = run(model, sentences, CACHE_DIR / f"{stem}.partial.jsonl", RAW_DIR / f"{stem}.raw.jsonl")
    except RequestCapReached as exc:
        print(f"\nStopped: the provider's daily limit is used up ({exc}).\n"
              f"Progress is saved; run the same command again later to continue.")
        raise SystemExit(2)

    fields = Prediction.__dataclass_fields__
    preds = [Prediction(**{k: v for k, v in r.items() if k in fields}) for r in records]
    metrics = compute_metrics(sentences, preds, records, args.batch_size)

    settings = {
        "backend": args.backend, "model": args.model, "variant": args.variant,
        "n_sentences": len(sentences), "limit": args.limit, "sample_seed": args.sample_seed,
        "price_in_per_mtok": args.price_in, "price_out_per_mtok": args.price_out,
        "cost_note": "cost_usd is the list-price equivalent; runs used free tiers or local hardware",
        "n_requests": metrics["n_requests"], "tokens_in": metrics["tokens_in"], "tokens_out": metrics["tokens_out"],
        "batch_size": args.batch_size, "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens, "json_mode": args.json_mode, "tpm_pacing": args.tpm,
        "prompt_sha1": config["prompt_sha1"],
        "latency_note": ("latency_ms is the request time divided by batch_size" if args.batch_size > 1
                         else "latency_ms is the successful API call only (no retry waits)"),
        "raw_output_note": ("batched runs: raw_output is this sentence's slice of the reply, re-serialised; "
                            "full replies are in results/raw/" if args.batch_size > 1
                            else "raw_output is the model's unparsed reply"),
        "span_note": "spans nested inside another predicted span are dropped (see drop_nested)",
        "system_prompt": (BATCH_INSTRUCTIONS if args.batch_size > 1 else BASE_INSTRUCTIONS)
                         + ("\n\n" + GUIDELINES if args.variant == "guide" else ""),
    }
    if selector:
        settings.update(selector.describe())
    meta = RunMeta(model_id=model_id, family="llm", train_size=args.k if selector else 0,
                   seed=args.seed if selector else None, owner=args.owner, settings=settings)

    # metrics first, prediction files last: a crash in between never trips the "test already exists" guard
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / f"{stem}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    path = write_predictions(preds, meta, dataset, args.split)

    lat_key = "amortized_latency_ms_per_sentence" if args.batch_size > 1 else "mean_latency_ms"
    print(f"wrote {path}")
    print(f"strict F1 {metrics['strict']['micro']['f1']:.4f} | partial F1 {metrics['partial']['micro']['f1']:.4f}"
          f" | invalid {metrics['invalid_output_rate']:.2%} | hallucinated {metrics['hallucination_rate']:.2%}"
          f" | {lat_key} {metrics[lat_key]:.0f} | requests {metrics['n_requests']}"
          f" | tokens {metrics['tokens_in']}+{metrics['tokens_out']} | list-price cost ${metrics['total_cost_usd']:.4f}")
    return metrics


if __name__ == "__main__":
    main()
