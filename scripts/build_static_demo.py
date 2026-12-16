"""Build a static, browser-only copy of the demo app (no Python server needed).

    python scripts/build_static_demo.py            # writes docs/index.html, docs/data.js, docs/*.png
    python scripts/build_static_demo.py --record-live   # also re-records the Live tab examples (needs Ollama)

Every number comes from the same code the Gradio app uses (app/results.py, app/main.py), computed
here once and saved as data. The page then recomputes the Compare, Cascade and Advisor views in
JavaScript from those saved predictions. The Live tab cannot run models in a browser, so it shows
outputs recorded from the local models with --record-live (kept in docs/live_examples.json).
"""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app import results as R  # noqa: E402
from app.main import curve_plot, scatter_plot, takeaway  # noqa: E402

OUT = ROOT / "docs"
LIVE_FILE = OUT / "live_examples.json"
LIVE_SENTENCES = [
    "Naloxone reversed the hypotension and bradycardia caused by clonidine in patients with acute renal failure.",
    "Late-onset scleroderma renal crisis induced by tacrolimus and prednisolone: a case report.",
    "Cisplatin-induced nephrotoxicity was reduced by magnesium supplementation.",
    "Long-term lithium therapy can cause hypothyroidism and nephrogenic diabetes insipidus.",
]


def png_b64(fig):
    """A matplotlib figure as a base64 PNG string (the figure is closed afterwards)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def enc_span(sp):
    """('Chemical', 3, 5) -> 'C3-5' (compact form used in data.js)."""
    return f"{sp[0][0]}{sp[1]}-{sp[2]}"


def row_out(r):
    """A summary row with only the fields the page shows."""
    keys = ("model_id", "name", "family", "strict_f1", "partial_f1", "chem_f1", "dis_f1",
            "precision", "recall", "latency_ms", "cost_per_1k", "n")
    return {k: r[k] for k in keys}


def scope_data(scope):
    """Rows, note and both chart images for one Results-tab scope."""
    ids = R.headline_ids()
    if scope == "own":
        rows = []
        for mid in ids:
            rows += R.summary_rows([mid], R.coverage(mid))
        rows.sort(key=lambda r: -r["strict_f1"])
    else:
        rows = R.summary_rows(ids)
    return {"rows": [row_out(r) for r in rows],
            "scatter": png_b64(scatter_plot(rows)), "curve": png_b64(curve_plot(rows))}


def run_data(mid):
    """Per-sentence predictions of one run, aligned with the test sentence order."""
    preds, meta = R.load_run(mid)
    n = R.coverage(mid)
    sents = R.sentences()[:n]
    ps = [preds[s["id"]] for s in sents]
    return {"name": R.display_name(mid, meta), "family": R.family(meta), "n": n,
            "cost_per_1k": R.cost_per_1k(meta),
            "spans": [" ".join(enc_span(sp) for sp in p.spans) for p in ps],
            "lat": [round(p.latency_ms or 0.0, 1) for p in ps],
            "cost": [p.cost_usd or 0.0 for p in ps] if any(p.cost_usd for p in ps) else None,
            "conf": ([p.sentence_confidence for p in ps]  # unrounded: routing compares it with the threshold
                     if ps and ps[0].sentence_confidence is not None else None)}


def record_live():
    """Run every available local model on LIVE_SENTENCES and save the outputs."""
    from app import live
    out = []
    models = [(label, key) for label, key in live.available_models() if key.startswith("llm:")] or \
        live.available_models()
    for text in LIVE_SENTENCES:
        tokens = [t for t, _, _ in live.tokenize(text)]
        runs = []
        for label, key in models:
            spans, ms, note = live.run_live(key, tokens)
            runs.append({"label": label, "spans": " ".join(enc_span(sp) for sp in spans),
                         "ms": round(ms), "note": note or ""})
            print(f"  {label}: {len(spans)} entities, {ms:.0f} ms")
        out.append({"text": text, "tokens": tokens, "runs": runs})
    LIVE_FILE.write_text(json.dumps(out, indent=1))
    return out


def main():
    """Compute everything the static page needs and write docs/."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record-live", action="store_true", help="re-record Live tab examples with Ollama")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    live_examples = record_live() if args.record_live or not LIVE_FILE.exists() else json.loads(LIVE_FILE.read_text())

    headline = R.headline_ids()
    enc_ids = [m for m in R.run_ids() if R.load_run(m)[1].family == "encoder"
               and next(iter(R.load_run(m)[0].values())).sentence_confidence is not None]
    llm_ids = [m for m in R.run_ids() if R.load_run(m)[1].family == "llm"]
    run_list = list(dict.fromkeys(headline + enc_ids + llm_ids))

    sents = R.sentences()
    curve = R.learning_curve()
    common = scope_data("common")
    own = scope_data("own")
    for name, sc in (("common", common), ("own", own)):
        (OUT / f"scatter_{name}.png").write_bytes(base64.b64decode(sc.pop("scatter")))
        (OUT / f"curve_{name}.png").write_bytes(base64.b64decode(sc.pop("curve")))

    data = {
        "takeaway": takeaway(),
        "total": len(sents),
        "n_full": R.train_sentences() or 5000,
        "scopes": {"common": common, "own": own},
        "curve": [list(c) for c in curve],
        "sentences": [{"id": s["id"], "tokens": s["tokens"],
                       "gold": " ".join(enc_span(sp) for sp in sorted(R.gold_by_id()[s["id"]], key=lambda x: x[1]))}
                      for s in sents],
        "runs": {m: run_data(m) for m in run_list},
        "compare_ids": headline,
        "compare_default": [m for m in headline
                            if R.load_run(m)[1].family == "llm" or "-n100-" in m or "-nfull-" in m],
        "cascade_enc": enc_ids, "cascade_llm": llm_ids,
        "live": live_examples,
    }
    js = "window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n"
    (OUT / "data.js").write_text(js)
    print(f"wrote {OUT / 'data.js'} ({len(js) / 1e6:.1f} MB), {len(run_list)} runs, "
          f"{len(live_examples)} live examples")


if __name__ == "__main__":
    main()
