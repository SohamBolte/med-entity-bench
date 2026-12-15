"""Build every number, table and figure used in the final report from the files in this repo.

Reads only committed results (results/predictions, results/metrics, results/encoder_runs.csv)
and the downloaded BC5CDR / NCBI-disease data, so the report can be regenerated at any time:

    .venv/bin/python report/make_assets.py      # writes report/assets.json and report/figures/*.png

The report HTML (report/report.html) is written by hand and quotes these numbers.
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import results as R  # noqa: E402
from app.main import curve_plot, scatter_plot  # noqa: E402
from src.cascade import cascade_point  # noqa: E402
from src.evaluate import bio_to_spans  # noqa: E402

OUT = ROOT / "report"
FIG = OUT / "figures"
DATA = ROOT / "data"


def read_jsonl(path):
    """Read one JSON object per line."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def dataset_stats():
    """Sentences, tokens and entity counts per split, for BC5CDR and NCBI-disease."""
    out = {}
    for name in ("bc5cdr", "ncbi"):
        for split in ("train", "validation", "test"):
            path = DATA / name / f"{split}.jsonl"
            if not path.exists():
                continue
            rows = read_jsonl(path)
            types = Counter(t for r in rows for t, _, _ in bio_to_spans(r["tags"]))
            out[f"{name}/{split}"] = {
                "sentences": len(rows),
                "tokens": sum(len(r["tokens"]) for r in rows),
                "with_entities": sum(1 for r in rows if any(t != "O" for t in r["tags"])),
                "Chemical": types.get("Chemical", 0),
                "Disease": types.get("Disease", 0),
            }
    return out


def encoder_table():
    """Mean and SD over seeds of each encoder setting, from results/encoder_runs.csv."""
    groups = defaultdict(list)
    with open(ROOT / "results" / "encoder_runs.csv") as f:
        for row in csv.DictReader(f):
            groups[(row["model"], row["train_size"], row["dataset"], row["split"])].append(row)
    out = []
    for (model, size, dataset, split), rows in groups.items():
        def agg(col):
            vals = [float(r[col]) for r in rows if r[col] not in ("", None)]
            return (round(mean(vals), 4), round(stdev(vals), 4) if len(vals) > 1 else 0.0) if vals else None
        out.append({"model": model, "train_size": size, "dataset": dataset, "split": split,
                    "seeds": len(rows), "strict_f1": agg("strict_f1"), "partial_f1": agg("partial_f1"),
                    "chemical_f1": agg("chemical_f1"), "disease_f1": agg("disease_f1"),
                    "precision": agg("strict_p"), "recall": agg("strict_r"),
                    "latency_ms": agg("latency_ms"), "train_time_s": agg("train_time_s")})
    order = {"50": 0, "100": 1, "500": 2, "1000": 3, "full": 4}
    return sorted(out, key=lambda r: (r["dataset"], r["split"], r["model"], order.get(r["train_size"], 9)))


def llm_full_test():
    """Full-test metrics for every LLM run that finished all 5,865 test sentences."""
    out = []
    for path in sorted((ROOT / "results" / "metrics").glob("*__bc5cdr__test.json")):
        m = json.loads(path.read_text())
        if m.get("n_sentences") != 5865:
            continue
        s = m["strict"]
        out.append({"model_id": path.name.split("__")[0],
                    "strict_f1": s["micro"]["f1"], "precision": s["micro"]["precision"],
                    "recall": s["micro"]["recall"], "partial_f1": m["partial"]["micro"]["f1"],
                    "chemical_f1": s["Chemical"]["f1"], "disease_f1": s["Disease"]["f1"],
                    "invalid": m["invalid_output_rate"], "ungrounded": m["hallucination_rate"],
                    "mean_ms": m["mean_latency_ms"], "median_ms": m["median_latency_ms_per_sentence"],
                    "tokens_in": m["tokens_in"], "tokens_out": m["tokens_out"]})
    return out


def subset_table():
    """Every headline model on the common test prefix (same sentences for all)."""
    ids = R.headline_ids()
    n = R.common_prefix(ids)
    return n, R.summary_rows(ids, n)


def cascades():
    """Cascade (encoder first, LLM for low-confidence sentences) on the full test set."""
    sents = R.sentences()
    out = []
    for enc in ("pubmedbert-n50-s13", "pubmedbert-n100-s13", "pubmedbert-n500-s13"):
        for llm in ("llama31-8b-zs", "gemma3-12b-zs"):
            e, l = R.load_run(enc)[0], R.load_run(llm)[0]
            curve = [cascade_point(sents, e, l, t / 100) for t in range(0, 101, 5)]
            best = max(curve, key=lambda p: p["f1"])
            out.append({"encoder": enc, "llm": llm, "encoder_f1": curve[0]["f1"],
                        "llm_f1": cascade_point(sents, e, l, 1.01)["f1"], "best": best})
    return out


def examples():
    """Test sentences where the encoder and the best local LLM disagree, for the Discussion."""
    sents = R.sentences()
    gold = R.gold_by_id()
    enc, llm = R.load_run("pubmedbert-nfull-s13")[0], R.load_run("llama31-8b-zs")[0]
    picked = []
    for s in sents:
        g = {tuple(x) for x in gold[s["id"]]}
        pe = {tuple(x) for x in enc[s["id"]].spans} if s["id"] in enc else set()
        pl = {tuple(x) for x in llm[s["id"]].spans} if s["id"] in llm else set()
        if pe == g and pl != g and 8 <= len(s["tokens"]) <= 30:
            def show(spans):
                return [f"{t}: {' '.join(s['tokens'][a:b])}" for t, a, b in sorted(spans, key=lambda x: x[1])]
            picked.append({"id": s["id"], "text": " ".join(s["tokens"]), "gold": show(g),
                           "llama_missed": show(g - pl), "llama_extra": show(pl - g)})
    return picked[:40]


def main():
    """Write report/assets.json and the two figures."""
    FIG.mkdir(parents=True, exist_ok=True)
    n, rows = subset_table()
    assets = {"datasets": dataset_stats(), "encoders": encoder_table(), "llm_full_test": llm_full_test(),
              "subset_n": n, "subset": rows, "cascades": cascades(), "examples": examples()}
    (OUT / "assets.json").write_text(json.dumps(assets, indent=1, default=str))
    scatter_plot(rows).savefig(FIG / "accuracy_vs_speed.png", dpi=200, bbox_inches="tight")
    curve_plot(rows).savefig(FIG / "learning_curve.png", dpi=200, bbox_inches="tight")
    plt.close("all")
    print(f"wrote {OUT / 'assets.json'} and figures in {FIG}")


if __name__ == "__main__":
    main()
