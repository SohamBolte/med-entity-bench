"""Fine-tune BERT-base / PubMedBERT on BC5CDR subsets and write predictions + scores.

Examples (run from the project root):
    python scripts/train_encoder.py --model pubmedbert --sizes 50 --seeds 13          # one quick run
    python scripts/train_encoder.py --model pubmedbert --sizes 50 100 500 1000 full   # learning curve, 3 seeds
    python scripts/train_encoder.py --model pubmedbert --sizes full --seeds 13 --save-dir checkpoints/pubmedbert-full

Every finished run appends rows to results/encoder_runs.csv and is skipped if run again,
so a Colab disconnect only loses the run in progress.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_DIR, SUBSET_DIR, RESULTS_DIR, SEEDS          # noqa: E402
from src.evaluate import bio_to_spans, score                               # noqa: E402
from src.schema import RunMeta, write_predictions                          # noqa: E402
from src.models.encoder import (CHECKPOINTS, LABELS, LABEL2ID, EncoderNER,  # noqa: E402
                                encode_sentence, pick_device)

# Fixed schedule (no early stopping on validation; see docs/CONTRACT.md and the report)
EPOCHS = {50: 20, 100: 20, 500: 10, 1000: 10, "full": 5}
RUNS_CSV = RESULTS_DIR / "encoder_runs.csv"
# (dataset, split, entity types scored). NCBI-disease only has diseases.
EVAL_SETS = [("bc5cdr", "validation", ("Chemical", "Disease")),
             ("bc5cdr", "test", ("Chemical", "Disease")),
             ("ncbi", "test", ("Disease",))]


def read_jsonl(path):
    """Read a file with one JSON object per line."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_train(size, seed):
    """Full training split, or the nested subset written by src/data.py."""
    if size == "full":
        return read_jsonl(DATA_DIR / "bc5cdr" / "train.jsonl")
    return read_jsonl(SUBSET_DIR / f"train_{size}_seed{seed}.jsonl")


def set_seed(seed):
    """Seed every random number generator for reproducible runs."""
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def done_runs():
    """model_ids already recorded in the results CSV."""
    if not RUNS_CSV.exists():
        return set()
    with open(RUNS_CSV) as f:
        return {row["model_id"] for row in csv.DictReader(f)}


def append_rows(rows):
    """Append result rows to results/encoder_runs.csv, writing the header the first time."""
    RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not RUNS_CSV.exists()
    with open(RUNS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def short_name(model_key):
    """Safe short name for model ids: 'pubmedbert' stays, 'org/Some-Model' -> 'some-model'."""
    if model_key in CHECKPOINTS:
        return model_key
    return re.sub(r"[^a-z0-9]+", "-", model_key.rstrip("/").split("/")[-1].lower()).strip("-")


def train_one(model_key, size, seed, args):
    """Fine-tune one model on one subset with one seed, then evaluate and record it."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, get_linear_schedule_with_warmup)

    model_id = f"{short_name(model_key)}-n{size}-s{seed}"
    checkpoint = CHECKPOINTS.get(model_key, model_key)
    epochs = args.epochs or EPOCHS[size]
    set_seed(seed)
    device = pick_device(args.device)
    print(f"\n=== {model_id} | {checkpoint} | {epochs} epochs | {device} ===")

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForTokenClassification.from_pretrained(
        checkpoint, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    model.to(device)

    train = load_train(size, seed)
    features = [encode_sentence(tokenizer, s["tokens"], s["tags"], args.max_length) for s in train]
    loader = DataLoader(features, batch_size=args.batch_size, shuffle=True,
                        collate_fn=DataCollatorForTokenClassification(tokenizer),
                        generator=torch.Generator().manual_seed(seed))

    # AdamW; no weight decay on biases and LayerNorm weights (standard BERT recipe)
    no_decay = ("bias", "LayerNorm.weight")
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
               "weight_decay": args.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
               "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    total_steps = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps), total_steps)
    use_fp16 = device.type == "cuda" and not args.no_fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    model.train()
    t0 = time.perf_counter()
    for epoch in range(epochs):
        running = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                loss = model(**batch).loss
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
        print(f"  epoch {epoch + 1}/{epochs}  loss {running / len(loader):.4f}")
    train_time = time.perf_counter() - t0

    # Evaluate on every eval set and save predictions in the contract format
    ner = EncoderNER(model, tokenizer, model_id, device=str(device), batch_size=args.eval_batch_size,
                     max_length=args.max_length)
    meta = RunMeta(model_id=model_id, family="encoder", train_size=size, seed=seed, owner=args.owner,
                   settings={"checkpoint": checkpoint, "epochs": epochs, "lr": args.lr,
                             "batch_size": args.batch_size, "max_length": args.max_length,
                             "fp16": use_fp16, "train_time_s": round(train_time, 1), "device": str(device)})
    rows = []
    for dataset, split, types in EVAL_SETS:
        path = DATA_DIR / dataset / f"{split}.jsonl"
        if not path.exists():
            continue
        sentences = read_jsonl(path)
        if args.max_eval:
            sentences = sentences[:args.max_eval]
        preds = ner.predict(sentences)
        write_predictions(preds, meta, dataset, split)
        res = score([bio_to_spans(s["tags"]) for s in sentences], [p.spans for p in preds], types)
        rows.append({
            "model_id": model_id, "model": short_name(model_key), "train_size": size, "seed": seed,
            "epochs": epochs, "dataset": dataset, "split": split,
            "strict_p": res["strict"]["micro"]["precision"], "strict_r": res["strict"]["micro"]["recall"],
            "strict_f1": res["strict"]["micro"]["f1"], "partial_f1": res["partial"]["micro"]["f1"],
            "chemical_f1": res["strict"].get("Chemical", {}).get("f1", ""),
            "disease_f1": res["strict"]["Disease"]["f1"],
            "latency_ms": round(sum(p.latency_ms for p in preds) / len(preds), 3),
            "train_time_s": round(train_time, 1), "device": str(device),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        print(f"  {dataset}/{split}: strict F1 {rows[-1]['strict_f1']:.4f}  partial F1 {rows[-1]['partial_f1']:.4f}")
    append_rows(rows)

    if args.save_dir:
        out = Path(args.save_dir)
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        print(f"  saved model to {out}")
    del model, ner
    if device.type == "cuda":
        torch.cuda.empty_cache()


def parse_args(argv=None):
    """Command-line options; defaults match the fixed training setup in the report."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="pubmedbert", help="bertbase, pubmedbert, or any Hugging Face checkpoint id")
    p.add_argument("--sizes", nargs="+", default=["50", "100", "500", "1000", "full"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--epochs", type=int, default=None, help="override the fixed schedule (testing only)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--max-eval", type=int, default=None, help="only score the first N sentences (testing only)")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--save-dir", default=None, help="save the trained model here (use with a single run)")
    p.add_argument("--owner", default=os.environ.get("USER", "tanish"))
    p.add_argument("--force", action="store_true", help="rerun even if already in results/encoder_runs.csv")
    args = p.parse_args(argv)
    args.sizes = [s if s == "full" else int(s) for s in args.sizes]
    return args


def main(argv=None):
    """Run every (size, seed) combination that isn't already recorded."""
    args = parse_args(argv)
    finished = set() if args.force else done_runs()
    for size in args.sizes:
        # The full training set is the same for every seed, but the seed still changes
        # initialization and shuffling, so we run all seeds for it too.
        for seed in args.seeds:
            model_id = f"{short_name(args.model)}-n{size}-s{seed}"
            if model_id in finished:
                print(f"skip {model_id} (already in {RUNS_CSV.name})")
                continue
            train_one(args.model, size, seed, args)


if __name__ == "__main__":
    main()
