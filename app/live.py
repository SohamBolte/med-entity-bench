"""Run models live on text the user types. Every model is optional:

* local LLMs through Ollama, when the Ollama app is running and the model is pulled;
* a fine-tuned encoder, when a checkpoint folder exists under checkpoints/ and torch +
  transformers are installed (pip install -r requirements-demo-encoder.txt);
* hosted LLMs on Groq, when GROQ_API_KEY is set in .env.

Each live LLM uses the same prompt its test run used (read from that run's meta file), so
what the app shows live is the configuration that was scored.
"""
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

from src.config import DATA_DIR, ROOT
from src.data import _read_jsonl
from src.schema import list_runs

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")   # BC5CDR style: hyphens and brackets split off
CHECKPOINT_DIR = ROOT / "checkpoints"


def tokenize(text):
    """[(token, char_start, char_end)] for free text."""
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def spans_to_char_entities(spans, toks):
    """Token spans [(type, start, end_excl)] -> HighlightedText entities with character offsets."""
    return [{"entity": t, "start": toks[a][1], "end": toks[b - 1][2]}
            for t, a, b in sorted(spans, key=lambda s: s[1]) if 0 <= a < b <= len(toks)]


# ---------- discovery ----------

def ollama_models():
    """Names of models pulled in the local Ollama, or [] when Ollama is not running/installed."""
    try:
        import ollama
        return [m.model for m in ollama.Client(timeout=3).list().models]
    except Exception:
        return []


@lru_cache(maxsize=1)
def llm_test_configs():
    """{run model_id: settings} for every LLM test run, to replay its exact prompt live."""
    out = {}
    pred_dir = ROOT / "results" / "predictions"
    for mid in list_runs("bc5cdr", "test", pred_dir):
        meta_path = pred_dir / f"{mid}__bc5cdr__test.meta.json"
        meta = json.loads(meta_path.read_text())
        if meta.get("family") == "llm":
            out[mid] = dict(meta["settings"], train_size=meta.get("train_size"), seed=meta.get("seed"))
    return out


def encoder_checkpoints():
    """Checkpoint folders (each with a config.json) under checkpoints/."""
    if not CHECKPOINT_DIR.exists():
        return []
    return sorted(p for p in CHECKPOINT_DIR.iterdir() if (p / "config.json").exists())


def encoder_available():
    """True when torch/transformers are installed and a fine-tuned encoder checkpoint exists."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def available_models():
    """[(label, key)] of everything that can run live right now."""
    out = []
    pulled = set(ollama_models())
    has_groq = bool(os.environ.get("GROQ_API_KEY"))
    for mid, s in sorted(llm_test_configs().items()):
        if s.get("partial") and mid[: -len("-partial")] in llm_test_configs():
            continue
        if s["backend"] == "ollama" and s["model"] in pulled:
            out.append((f"{s['model']} (local, {s['variant']})", f"llm:{mid}"))
        elif s["backend"] == "groq" and has_groq:
            out.append((f"{s['model']} (Groq API, {s['variant']})", f"llm:{mid}"))
    if encoder_available():
        out += [(f"{p.name} (fine-tuned encoder)", f"enc:{p}") for p in encoder_checkpoints()]
    return out


# ---------- running ----------

_cache = {}


def _llm_model(mid):
    """An LLMModel set up like the test run `mid` (same model, prompt variant and examples)."""
    if mid in _cache:
        return _cache[mid]
    from src.models.llm import LLMModel, make_backend
    from src.retrieval import RandomSelector
    s = llm_test_configs()[mid]
    selector = None
    if s["variant"] == "fsrand":
        selector = RandomSelector(_read_jsonl(DATA_DIR / "bc5cdr" / "train.jsonl"), s["train_size"], s["seed"])
    kwargs = {"reasoning_effort": s.get("reasoning_effort"), "json_mode": s.get("json_mode") or "schema"}
    if s.get("max_tokens"):
        kwargs["max_tokens"] = s["max_tokens"]
    if s["backend"] == "ollama":
        kwargs["keep_alive"] = "5m"          # free the memory a few minutes after the demo stops
    backend = make_backend(s["backend"], s["model"], **kwargs)
    if hasattr(backend, "warm_up"):
        backend.warm_up()                    # load the model now, so the shown time is the call itself
    model = LLMModel(backend, mid, s["variant"], selector, retries=2)   # one sentence: batch size 1
    _cache[mid] = model
    return model


def _encoder(path):
    """Load (once) the encoder checkpoint behind a Live-tab key."""
    key = f"enc:{path}"
    if key not in _cache:
        from src.models.encoder import EncoderNER
        _cache[key] = EncoderNER.from_pretrained(str(path), batch_size=1)
    return _cache[key]


def run_live(key, tokens):
    """Run one model on one tokenized sentence. Returns (spans, latency_ms, note); model loading is not timed."""
    sentence = {"id": "live-0", "tokens": tokens}
    if key.startswith("llm:"):
        model = _llm_model(key[4:])          # first use loads the model (not timed)
    elif key.startswith("enc:"):
        model = _encoder(Path(key[4:]))
    else:
        raise ValueError(key)
    t0 = time.perf_counter()
    pred = model.predict([sentence])[0]
    wall = (time.perf_counter() - t0) * 1000
    note = "" if pred.raw_output is None or str(pred.raw_output).startswith("{") else str(pred.raw_output)[:200]
    return [tuple(s) for s in pred.spans], wall, note


def first_known_example():
    """A test sentence with both entity types, used as the default live input."""
    return ("Famotidine-associated delirium. A series of six cases. Naloxone reversed the "
            "clonidine-induced hypotension in rats.")

