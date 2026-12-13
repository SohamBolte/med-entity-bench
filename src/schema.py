"""THE contract between the encoder side and the LLM side (see docs/CONTRACT.md).

Every model, whether PubMedBERT, GLiNER or Claude, writes its predictions in this
one format. The evaluator, the cascade and the app only ever read this format, so
each person can build their side independently.

Files live in results/predictions/:
    {model_id}__{dataset}__{split}.jsonl      one Prediction per line
    {model_id}__{dataset}__{split}.meta.json  one RunMeta for the whole run
"""
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .config import RESULTS_DIR, ENTITY_TYPES

PRED_DIR = RESULTS_DIR / "predictions"
FAMILIES = ("encoder", "gliner", "llm", "cascade")


@dataclass
class Prediction:
    """Output for ONE sentence.

    id                  sentence id from src/data.py, e.g. "bc5cdr-test-17"
    spans               [[type, start, end], ...] token offsets, end is exclusive
    sentence_confidence 0-1, model's confidence in the whole sentence (used by the cascade).
                        Encoders: min over tokens of the top softmax probability.
                        LLMs: None.
    latency_ms          wall-clock time to produce this sentence's prediction
    cost_usd            API cost for this sentence (0.0 for local models)
    raw_output          LLM only: the unparsed response text, kept for error analysis
    """
    id: str
    spans: list
    sentence_confidence: Optional[float] = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    raw_output: Optional[str] = None


@dataclass
class RunMeta:
    """Describes one run, e.g. PubMedBERT trained on 500 sentences with seed 13.

    model_id    unique name, see naming rules in docs/CONTRACT.md
    family      one of FAMILIES
    train_size  labelled sentences used ("full" for all, 0 for zero-shot)
    seed        random seed, or None if not applicable
    owner       who produced the run
    settings    free-form details: checkpoint, prompt variant, k shots, model version, prices
    created     filled in automatically
    """
    model_id: str
    family: str
    train_size: object
    seed: Optional[int]
    owner: str
    settings: dict = field(default_factory=dict)
    created: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


def validate_prediction(pred, n_tokens=None):
    """Raise ValueError if a prediction breaks the contract."""
    if not isinstance(pred.id, str) or not pred.id:
        raise ValueError("id must be a non-empty string")
    for span in pred.spans:
        if len(span) != 3:
            raise ValueError(f"{pred.id}: span must be [type, start, end], got {span}")
        etype, start, end = span
        if etype not in ENTITY_TYPES:
            raise ValueError(f"{pred.id}: unknown entity type {etype!r}")
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end):
            raise ValueError(f"{pred.id}: bad offsets {span}")
        if n_tokens is not None and end > n_tokens:
            raise ValueError(f"{pred.id}: span {span} past sentence end ({n_tokens} tokens)")
    if pred.sentence_confidence is not None and not 0.0 <= pred.sentence_confidence <= 1.0:
        raise ValueError(f"{pred.id}: sentence_confidence must be in [0, 1]")
    if pred.latency_ms < 0 or pred.cost_usd < 0:
        raise ValueError(f"{pred.id}: latency_ms and cost_usd must be >= 0")


def prediction_path(model_id, dataset, split, pred_dir=PRED_DIR):
    """Where a run's predictions file lives."""
    return Path(pred_dir) / f"{model_id}__{dataset}__{split}.jsonl"


def write_predictions(preds, meta, dataset, split, pred_dir=PRED_DIR):
    """Validate, then write predictions + metadata. Returns the predictions path."""
    if meta.family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    if "__" in meta.model_id:
        raise ValueError("model_id may not contain '__' (used as the file-name separator)")
    for p in preds:
        validate_prediction(p)
    path = prediction_path(meta.model_id, dataset, split, pred_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for p in preds:
            f.write(json.dumps(asdict(p)) + "\n")
    with open(path.with_suffix(".meta.json"), "w") as f:
        json.dump(asdict(meta), f, indent=2)
    return path


def read_predictions(model_id, dataset, split, pred_dir=PRED_DIR):
    """Returns (dict id -> Prediction, RunMeta)."""
    path = prediction_path(model_id, dataset, split, pred_dir)
    preds = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                p = Prediction(**json.loads(line))
                p.spans = [tuple(s) for s in p.spans]
                preds[p.id] = p
    meta = RunMeta(**json.load(open(path.with_suffix(".meta.json"))))
    return preds, meta


def list_runs(dataset, split, pred_dir=PRED_DIR):
    """All model_ids that have predictions for this dataset and split."""
    suffix = f"__{dataset}__{split}.jsonl"
    return sorted(p.name[: -len(suffix)] for p in Path(pred_dir).glob(f"*{suffix}"))
