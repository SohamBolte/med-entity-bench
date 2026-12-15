"""Everything the app shows from saved results: the test sentences, every run's predictions,
summary tables, the learning curve and cost estimates. Reads only committed files
(results/predictions, results/encoder_runs.csv) and data/bc5cdr/test.jsonl.
"""
import json
import re
from functools import lru_cache
from statistics import mean, stdev

from src.config import DATA_DIR, RESULTS_DIR
from src.evaluate import bio_to_spans, score
from src.schema import list_runs, read_predictions

DATASET, SPLIT = "bc5cdr", "test"

# Published per-1M-token prices (USD) for the hosted models, from console.groq.com/docs/models
# (checked 2026-12-14). Our runs used the free tier, so these give the list-price equivalent.
PRICES = {"openai/gpt-oss-120b": (0.33, 0.71), "qwen/qwen3.8-27b": (0.80, 4.00)}

FAMILY_LABEL = {"encoder": "Fine-tuned encoder", "llm-local": "Local LLM (laptop)",
                "llm-hosted": "Hosted LLM (Groq API)", "other": "Other"}

_NAMES = {"qwen2.5:7b": "Qwen 2.5 7B", "llama3.1:8b": "Llama 3.1 8B", "gemma3:12b": "Gemma 3 12B",
          "openai/gpt-oss-120b": "gpt-oss 120B", "qwen/qwen3.8-27b": "Qwen3.8 27B"}
_VARIANTS = {"zs": "zero-shot", "fsrand": "5-shot", "guide": "guidelines", "fsret": "5-shot retrieved"}
_ENCODERS = {"pubmedbert": "PubMedBERT", "bertbase": "BERT-base"}


def load_sentences():
    """The BC5CDR test sentences, in corpus order: [{"id", "tokens", "tags"}]."""
    path = DATA_DIR / DATASET / f"{SPLIT}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run `python -m src.data` once (downloads BC5CDR).")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=None)
def sentences():
    """BC5CDR test sentences in corpus order (cached)."""
    return load_sentences()


@lru_cache(maxsize=None)
def gold_by_id():
    """Gold entity spans [(type, start, end)] for every test sentence, keyed by sentence id."""
    return {s["id"]: bio_to_spans(s["tags"]) for s in sentences()}


def run_ids():
    """Test runs to show. A '-partial' export is hidden once its run has a full file."""
    ids = list_runs(DATASET, SPLIT, RESULTS_DIR / "predictions")
    full = set(ids)
    return [i for i in ids if not (i.endswith("-partial") and i[: -len("-partial")] in full)]


@lru_cache(maxsize=None)
def load_run(model_id):
    """(predictions {id: Prediction}, meta) for one test run."""
    return read_predictions(model_id, DATASET, SPLIT, RESULTS_DIR / "predictions")


def family(meta):
    """'encoder', 'llm-local', 'llm-hosted' or 'other'."""
    if meta.family == "encoder":
        return "encoder"
    if meta.family == "llm":
        return "llm-local" if meta.settings.get("backend") == "ollama" else "llm-hosted"
    return "other"


def display_name(model_id, meta=None):
    """Readable label, e.g. 'Qwen 2.5 7B · 5-shot' or 'PubMedBERT · 100 sentences (seed 13)'."""
    meta = meta or load_run(model_id)[1]
    s = meta.settings
    if meta.family == "llm":
        name = _NAMES.get(s.get("model"), s.get("model", model_id))
        label = f"{name} · {_VARIANTS.get(s.get('variant'), s.get('variant'))}"
        return label + (" (partial)" if s.get("partial") else "")
    m = re.match(r"([a-z]+)-n(\w+?)-s(\d+)$", model_id)
    if m and m.group(1) in _ENCODERS:
        size = "all" if m.group(2) == "full" else m.group(2)
        return f"{_ENCODERS[m.group(1)]} · {size} training sentences (seed {m.group(3)})"
    return model_id


def coverage(model_id):
    """How many test sentences the run predicted, counted from the start of the test set."""
    preds = load_run(model_id)[0]
    n = 0
    for s in sentences():
        if s["id"] not in preds:
            break
        n += 1
    return n


def scores_on(model_id, n):
    """Strict/partial scores of a run on the first n test sentences."""
    preds = load_run(model_id)[0]
    subset = sentences()[:n]
    gold = [gold_by_id()[s["id"]] for s in subset]
    return score(gold, [{tuple(sp) for sp in preds[s["id"]].spans} for s in subset])


def cost_per_1k(meta):
    """List-price USD per 1,000 sentences for hosted LLMs; 0 for local models and encoders."""
    s = meta.settings
    price = PRICES.get(s.get("model"))
    if meta.family != "llm" or s.get("backend") == "ollama" or not price or not s.get("n_sentences"):
        return 0.0
    per_sentence = (s["tokens_in"] * price[0] + s["tokens_out"] * price[1]) / 1e6 / s["n_sentences"]
    return per_sentence * 1000


def mean_latency(model_id, n=None):
    """Mean per-sentence latency in ms over the first n predictions of a run (None if not recorded)."""
    preds = load_run(model_id)[0]
    ids = [s["id"] for s in sentences()[:n]] if n else list(preds)
    lat = [preds[i].latency_ms for i in ids if preds[i].latency_ms is not None]
    return mean(lat) if lat else None


def common_prefix(ids):
    """Largest number of leading test sentences every given run has predicted."""
    return min((coverage(i) for i in ids), default=0)


def summary_rows(ids=None, n=None):
    """One row per run, scored on the first n sentences (default: all runs' common prefix)."""
    ids = ids or run_ids()
    n = n or common_prefix(ids)
    rows = []
    for mid in ids:
        meta = load_run(mid)[1]
        sc = scores_on(mid, n)
        rows.append({
            "model_id": mid, "name": display_name(mid, meta), "family": family(meta),
            "strict_f1": sc["strict"]["micro"]["f1"], "partial_f1": sc["partial"]["micro"]["f1"],
            "chem_f1": sc["strict"]["Chemical"]["f1"], "dis_f1": sc["strict"]["Disease"]["f1"],
            "precision": sc["strict"]["micro"]["precision"], "recall": sc["strict"]["micro"]["recall"],
            "latency_ms": mean_latency(mid, n), "cost_per_1k": cost_per_1k(meta),
            "train_size": meta.train_size, "coverage": coverage(mid), "n": n,
        })
    return sorted(rows, key=lambda r: -r["strict_f1"])


def headline_ids():
    """The runs for the main comparison: every LLM run, plus each encoder size's seed-13 run."""
    out = []
    for mid in run_ids():
        meta = load_run(mid)[1]
        if meta.family == "llm" or (meta.family == "encoder" and str(meta.seed) == "13"):
            out.append(mid)
    return out


def learning_curve(model="pubmedbert", n=None):
    """Encoder test strict F1 by training size, mean and SD over seeds, scored from the prediction
    files on the first n test sentences (default: the headline runs' common prefix), so it is
    directly comparable with the LLM rows.

    Returns [(size_label, n_train or None for full, mean_f1, sd_f1, n_seeds)] sorted by size.
    """
    n = n or common_prefix(headline_ids())
    by_size = {}
    for mid in run_ids():
        m = re.match(rf"{model}-n(\w+?)-s(\d+)$", mid)
        if m:
            by_size.setdefault(m.group(1), []).append(scores_on(mid, n)["strict"]["micro"]["f1"])
    out = [(size, None if size == "full" else int(size), mean(v), stdev(v) if len(v) > 1 else 0.0, len(v))
           for size, v in by_size.items()]
    return sorted(out, key=lambda r: r[1] if r[1] is not None else float("inf"))


def train_sentences():
    """Number of sentences in the full BC5CDR training split (for plotting 'full')."""
    path = DATA_DIR / DATASET / "train.jsonl"
    return sum(1 for line in open(path) if line.strip()) if path.exists() else None
