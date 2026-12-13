"""Load BC5CDR / NCBI-disease as sentence-level BIO data and build learning-curve subsets.

Every sentence is a dict: {"id": str, "tokens": [str], "tags": ["O", "B-Chemical", ...]}
Run directly to download data and write subsets:  python -m src.data
"""
import json
import random
from pathlib import Path

from .config import DATA_DIR, SUBSET_DIR, SEEDS, SUBSET_SIZES

# tner/bc5cdr label ids (from the dataset card); overridden by label.json if the repo ships one
BC5CDR_LABELS = {"O": 0, "B-Chemical": 1, "B-Disease": 2, "I-Disease": 3, "I-Chemical": 4}
NCBI_LABELS = ["O", "B-Disease", "I-Disease"]


def _read_jsonl(path):
    """Read a file with one JSON object per line."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_bc5cdr():
    """Returns {"train": [...], "validation": [...], "test": [...]} from tner/bc5cdr.

    Downloads the raw JSON files directly, so it works with datasets>=4.0
    (which no longer runs loading scripts).
    """
    from huggingface_hub import snapshot_download

    repo = Path(snapshot_download("tner/bc5cdr", repo_type="dataset"))
    ds_dir = repo / "dataset"
    label2id = BC5CDR_LABELS
    if (ds_dir / "label.json").exists():
        label2id = json.load(open(ds_dir / "label.json"))
    id2label = {v: k for k, v in label2id.items()}

    split_files = {"train": "train.json", "validation": "valid.json", "test": "test.json"}
    splits = {}
    for split, fname in split_files.items():
        rows = _read_jsonl(ds_dir / fname)
        splits[split] = [
            {"id": f"bc5cdr-{split}-{i}",
             "tokens": r["tokens"],
             "tags": [id2label[t] if isinstance(t, int) else t for t in r["tags"]]}
            for i, r in enumerate(rows)
        ]
    return splits


def load_ncbi_disease():
    """Returns NCBI-disease splits in the same format (Disease entities only)."""
    from datasets import load_dataset

    try:
        ds = load_dataset("ncbi/ncbi_disease")
    except Exception:
        # Fallback: Hugging Face's auto-converted parquet copy of script datasets
        ds = load_dataset("ncbi/ncbi_disease", revision="refs/convert/parquet")
    splits = {}
    for split in ds:
        splits[split] = [
            {"id": f"ncbi-{split}-{i}",
             "tokens": r["tokens"],
             "tags": [NCBI_LABELS[t] for t in r["ner_tags"]]}
            for i, r in enumerate(ds[split])
        ]
    return splits


def save_jsonl(rows, path):
    """Write a list of dicts as one JSON object per line, creating folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def make_subsets(train, sizes=SUBSET_SIZES, seeds=SEEDS, out_dir=SUBSET_DIR):
    """Nested subsets per seed: the 50 set is inside the 100 set, which is inside the 500 set.

    Nesting means each learning-curve step only adds data, so differences between
    points come from data size, not from drawing a different random sample.
    """
    paths = {}
    for seed in seeds:
        order = list(range(len(train)))
        random.Random(seed).shuffle(order)
        for n in sizes:
            subset = [train[i] for i in order[:n]]
            p = Path(out_dir) / f"train_{n}_seed{seed}.jsonl"
            save_jsonl(subset, p)
            paths[(n, seed)] = p
    return paths


def summarize(splits, name):
    """Print sentence and entity counts per split (used for the report's dataset table)."""
    for split, rows in splits.items():
        n_ent = sum(t.startswith("B-") for r in rows for t in r["tags"])
        print(f"{name:8s} {split:10s} sentences={len(rows):6d} entities={n_ent:6d}")


if __name__ == "__main__":
    bc5 = load_bc5cdr()
    summarize(bc5, "BC5CDR")
    for split, rows in bc5.items():
        save_jsonl(rows, DATA_DIR / "bc5cdr" / f"{split}.jsonl")
    make_subsets(bc5["train"])
    print(f"Wrote subsets to {SUBSET_DIR}")

    ncbi = load_ncbi_disease()
    summarize(ncbi, "NCBI")
    for split, rows in ncbi.items():
        save_jsonl(rows, DATA_DIR / "ncbi" / f"{split}.jsonl")
