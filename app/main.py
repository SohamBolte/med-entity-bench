"""Prompt or Train? -- interactive demo.

    python -m app            # from the project root; opens http://127.0.0.1:7860

Tabs:
  Results  - every model on the same test sentences: accuracy vs speed vs cost, learning curve
  Compare  - one test sentence, every model's entities side by side, errors marked
  Live     - type any text; run whatever models are available on this machine
  Cascade  - encoder first, unsure sentences to an LLM: slide the threshold
  Advisor  - your data, volume, speed and budget -> which approach to use

Results, Compare, Cascade and Advisor read saved prediction files only, so they work offline
with no models installed. Live needs Ollama (local LLMs), a checkpoint (encoder) or a Groq key.
"""
import html
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from app import live, results as R  # noqa: E402
from src.cascade import cascade_curve, cascade_point  # noqa: E402
from src.config import ROOT  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from app.render import (BERTBASE_COLOR, FAMILY_COLOR, GRID, INK, INK2, LEGEND, card, fmt_ms,  # noqa: E402
                        highlight_html)

# the highlight colors are designed for a light page: always open in Gradio's light theme
FORCE_LIGHT = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
  }
}"""


def style_axes(ax):
    """Give a matplotlib axis the demo's light, low-ink look (grid behind, no top/right spines)."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- Results tab

def results_table(scope):
    """Results tab: (table, coverage note, accuracy-vs-speed scatter, learning curve) for the chosen scope."""
    ids = R.headline_ids()
    if scope == "Each run's own coverage":
        rows = []
        for mid in ids:
            n = R.coverage(mid)
            rows += R.summary_rows([mid], n)
        rows.sort(key=lambda r: -r["strict_f1"])
    else:
        rows = R.summary_rows(ids)
    df = pd.DataFrame([{
        "Model": r["name"], "Type": R.FAMILY_LABEL[r["family"]],
        "Strict F1": round(r["strict_f1"], 3), "Partial F1": round(r["partial_f1"], 3),
        "Chemical F1": round(r["chem_f1"], 3), "Disease F1": round(r["dis_f1"], 3),
        "Precision": round(r["precision"], 3), "Recall": round(r["recall"], 3),
        "Time / sentence": fmt_ms(r["latency_ms"]),
        "API cost / 1K sentences": f"${r['cost_per_1k']:.3f}" if r["cost_per_1k"] else "$0",
        "Sentences scored": r["n"],
    } for r in rows])
    n = rows[0]["n"] if rows else 0
    total = len(R.sentences())
    note = (f"Scored on the **first {n:,} of {total:,}** BC5CDR test sentences, the same sentences for every "
            f"model (some hosted-LLM runs stopped early at the free tier's daily limit)."
            if scope != "Each run's own coverage" else
            "Each model scored on all the test sentences it completed (not identical sets: compare with care).")
    return df, note, scatter_plot(rows), curve_plot(rows)


def short_label(r):
    """Compact point label: 'n=100' for encoders, model name for LLMs."""
    if r["family"] == "encoder":
        size = r["name"].split("· ")[1].split(" training")[0]
        return f"n={size}"
    return r["name"].split(" · ")[0]


def scatter_plot(rows):
    """Strict F1 against time per sentence (log scale), one point per model, coloured by model family."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=110)
    groups = [  # (legend label, colour, marker, which rows)
        ("PubMedBERT, fine-tuned", FAMILY_COLOR["encoder"], "o",
         lambda r: r["family"] == "encoder" and not r["model_id"].startswith("bertbase")),
        ("BERT-base, fine-tuned", BERTBASE_COLOR, "s", lambda r: r["model_id"].startswith("bertbase")),
        (R.FAMILY_LABEL["llm-local"], FAMILY_COLOR["llm-local"], "o", lambda r: r["family"] == "llm-local"),
        (R.FAMILY_LABEL["llm-hosted"], FAMILY_COLOR["llm-hosted"], "o", lambda r: r["family"] == "llm-hosted"),
    ]
    for label, color, marker, keep in groups:
        pts = sorted([r for r in rows if keep(r) and r["latency_ms"]], key=lambda r: r["strict_f1"])
        if not pts:
            continue
        ax.scatter([r["latency_ms"] for r in pts], [r["strict_f1"] for r in pts], s=64, marker=marker,
                   color=color, edgecolor="white", linewidth=1.5, label=label, zorder=3)
        last_y = -1
        for r in pts:   # nudge labels apart when points sit close together
            y = max(r["strict_f1"], last_y + 0.012)
            ax.annotate(short_label(r), (r["latency_ms"], r["strict_f1"]), xytext=(r["latency_ms"] * 1.25, y),
                        textcoords="data", fontsize=7.5, color=INK2, va="center")
            last_y = y
    ax.set_xscale("log")
    ax.set_xlim(left=1, right=max([r["latency_ms"] or 1 for r in rows] + [10]) * 12)
    ax.set_xlabel("Time per sentence (ms, log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("Strict F1", color=INK2, fontsize=9)
    ax.set_title("Accuracy vs speed", color=INK, fontsize=11, loc="left", pad=36)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              handletextpad=0.2, columnspacing=1.0)
    fig.text(0.01, 0.005, "Encoders timed on a Colab GPU, local LLMs on an M2 laptop, Groq per sentence "
             "in batches of 20. n = labelled training sentences.", fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def curve_plot(rows):
    """Encoder (PubMedBERT, BERT-base) test F1 vs number of labelled training sentences, LLMs as reference lines."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=110)
    n_full = R.train_sentences() or 5000
    encoders = [("pubmedbert", "PubMedBERT", FAMILY_COLOR["encoder"], "o"),
                ("bertbase", "BERT-base", BERTBASE_COLOR, "s")]
    for model, label, color, marker in encoders:
        curve = R.learning_curve(model)
        if not curve:
            continue
        xs = [c[1] if c[1] is not None else n_full for c in curve]
        ys, sds = [c[2] for c in curve], [c[3] for c in curve]
        ax.fill_between(xs, [y - s for y, s in zip(ys, sds)], [y + s for y, s in zip(ys, sds)],
                        color=color, alpha=0.15, linewidth=0)
        ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=6,
                markeredgecolor="white", label=f"{label} fine-tuned (± SD, {curve[0][4]} seeds)", zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([c[0] if c[0] != "full" else f"all\n({n_full:,})" for c in curve])
    llms = [r for r in rows if r["family"].startswith("llm")]
    styles = ["--", ":", "-.", (0, (5, 1)), (0, (3, 1, 1, 1))]
    for k, r in enumerate(llms[:5]):
        ax.axhline(r["strict_f1"], color=FAMILY_COLOR[r["family"]], linestyle=styles[k % len(styles)],
                   linewidth=1.5, label=f"{r['name']} (prompted)")
    ax.set_xlabel("Labelled training sentences", color=INK2, fontsize=9)
    ax.set_ylabel("Strict F1", color=INK2, fontsize=9)
    ax.set_title("How much labelled data beats prompting?", color=INK, fontsize=11, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    fig.tight_layout()
    return fig


def takeaway():
    """One-paragraph Markdown summary of the headline result (best LLM vs fine-tuned PubMedBERT)."""
    rows = R.summary_rows(R.headline_ids())
    llms = [r for r in rows if r["family"].startswith("llm")]
    curve = R.learning_curve()
    if not llms or not curve:
        return ""
    best = max(llms, key=lambda r: r["strict_f1"])
    beat = next((c for c in curve if c[2] > best["strict_f1"]), None)
    full = curve[-1]
    lines = [f"**Best prompted LLM:** {best['name']}, strict F1 **{best['strict_f1']:.3f}** with no training data.",
             f"**Fine-tuned PubMedBERT on all labelled data:** **{full[2]:.3f}**, at a few ms per sentence."]
    if beat:
        lines.append(f"**Break-even:** PubMedBERT trained on just **{beat[0]} labelled sentences** "
                     f"({beat[2]:.3f} ± {beat[3]:.3f}) already beats the best LLM.")
    return "\n\n".join(lines)


# ---------------------------------------------------------------- Compare tab

def compare_choices():
    """Models offered in the Compare tab: (label, model_id) for every headline run."""
    return [(R.display_name(m), m) for m in R.headline_ids()]


def compare(idx, model_ids):
    """Compare tab: one test sentence with gold entities and each chosen model's prediction highlighted."""
    sents = R.sentences()
    idx = int(max(0, min(idx, len(sents) - 1)))
    s = sents[idx]
    gold = R.gold_by_id()[s["id"]]
    parts = [card("Answer key", f"test sentence {idx} · {s['id']}", highlight_html(s["tokens"], gold))]
    for mid in model_ids:
        preds, meta = R.load_run(mid)
        p = preds.get(s["id"])
        if p is None:
            parts.append(card(R.display_name(mid, meta), "", f'<i style="color:{INK2}">not run on this sentence '
                              f'(the run stopped at the free-tier limit before reaching it)</i>'))
            continue
        pred = {tuple(x) for x in p.spans}
        tp = len(pred & gold)
        sub = f"{tp}/{len(gold)} found, {len(pred) - tp} wrong · {fmt_ms(p.latency_ms)}"
        if p.sentence_confidence is not None:
            sub += f" · confidence {p.sentence_confidence:.3f}"
        parts.append(card(R.display_name(mid, meta), sub, highlight_html(s["tokens"], p.spans, gold)))
    return LEGEND + "".join(parts), idx


def random_disagreement(model_ids):
    """A random sentence (within every chosen run's coverage) where the chosen models disagree."""
    sents = R.sentences()
    n = min([R.coverage(m) for m in model_ids] or [len(sents)])
    order = list(range(n))
    random.shuffle(order)
    runs = [R.load_run(m)[0] for m in model_ids]
    for i in order:
        sid = sents[i]["id"]
        sets = {frozenset(tuple(x) for x in r[sid].spans) for r in runs if sid in r}
        if len(sets) > 1 and R.gold_by_id()[sid]:
            return compare(i, model_ids)
    return compare(order[0] if order else 0, model_ids)


# ---------------------------------------------------------------- Live tab

def live_status():
    """Markdown saying which models can run live right now and how to enable the others."""
    avail = live.available_models()
    lines = []
    if not live.ollama_models():
        lines.append("Local LLMs: **Ollama is not running** (start the Ollama app, then `ollama pull qwen2.5:7b`).")
    if not os.environ.get("GROQ_API_KEY"):
        lines.append("Hosted LLMs: no `GROQ_API_KEY` in `.env` (optional).")
    if not live.encoder_available():
        lines.append("Encoder: torch/transformers not installed (optional: `pip install -r requirements-demo-encoder.txt`).")
    elif not live.encoder_checkpoints():
        lines.append("Encoder: no checkpoint in `checkpoints/` (optional).")
    head = f"**{len(avail)} model(s) ready to run live.**" if avail else "**No live models available on this machine.**"
    return head + ("\n\n" + "\n\n".join("- " + l for l in lines) if lines else "")


def run_live_text(text, keys):
    """Live tab: run the chosen models on the typed text; returns highlighted HTML and a timing table."""
    text = (text or "").strip()
    if not text:
        return "Type some text first.", None
    if not keys:
        return "Pick at least one model.", None
    toks = live.tokenize(text)
    tokens = [t for t, _, _ in toks]
    labels = dict((k, l) for l, k in live.available_models())
    parts, table = [LEGEND.split("&nbsp;")[0] + "</div>"], []
    for key in keys:
        try:
            spans, ms, note = live.run_live(key, tokens)
            body = highlight_html(tokens, spans)
            if note:
                body += f'<div style="color:{INK2};font-size:0.85em">Model reply could not be used: {html.escape(note)}</div>'
            parts.append(card(labels.get(key, key), fmt_ms(ms), body))
            table.append({"Model": labels.get(key, key), "Entities": len(spans), "Time": fmt_ms(ms)})
        except Exception as exc:  # show the problem instead of crashing the demo
            parts.append(card(labels.get(key, key), "error", html.escape(str(exc)[:300])))
    return "".join(parts), pd.DataFrame(table)


def refresh_live():
    """Re-detect Ollama / Groq / encoder availability and update the Live tab's model list."""
    choices = live.available_models()
    return gr.update(choices=choices, value=[k for _, k in choices[:2]]), live_status()


# ---------------------------------------------------------------- Cascade tab

def cascade_options():
    """Encoder and LLM runs that can be combined in the Cascade tab (both must cover the same sentences)."""
    enc = [(R.display_name(m), m) for m in R.run_ids()
           if R.load_run(m)[1].family == "encoder"
           and next(iter(R.load_run(m)[0].values())).sentence_confidence is not None]
    llm = [(R.display_name(m), m) for m in R.run_ids() if R.load_run(m)[1].family == "llm"]
    return enc, llm


def cascade_view(enc_id, llm_id, threshold):
    """Cascade tab: F1, share sent to the LLM and latency across thresholds, plus the point at the chosen threshold."""
    if not enc_id or not llm_id:
        return "Pick an encoder run and an LLM run.", None
    enc, llm = R.load_run(enc_id)[0], R.load_run(llm_id)[0]
    n = min(R.coverage(enc_id), R.coverage(llm_id))
    sents = R.sentences()[:n]
    curve = cascade_curve(sents, enc, llm)
    here = cascade_point(sents, enc, llm, threshold)
    enc_only, llm_only = curve[0], cascade_point(sents, enc, llm, 1.01)
    llm_meta = R.load_run(llm_id)[1]
    cost_1k = R.cost_per_1k(llm_meta) * here["share_to_llm"]
    md = (f"On the first **{n:,}** test sentences:\n\n"
          f"| | Strict F1 | Sent to LLM | Time / sentence | API cost / 1K sentences |\n|---|---|---|---|---|\n"
          f"| Encoder only | {enc_only['f1']:.3f} | 0% | {fmt_ms(enc_only['latency_ms'])} | $0 |\n"
          f"| **Cascade at {threshold:.2f}** | **{here['f1']:.3f}** | **{here['share_to_llm']:.0%}** "
          f"| **{fmt_ms(here['latency_ms'])}** | **${cost_1k:.3f}** |\n"
          f"| LLM only | {llm_only['f1']:.3f} | 100% | {fmt_ms(llm_only['latency_ms'])} "
          f"| ${R.cost_per_1k(llm_meta):.3f} |\n\n"
          f"Sentences where the encoder's confidence (its least sure word) is below the threshold go to the LLM.")
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=110)
    ax.plot([c["share_to_llm"] * 100 for c in curve], [c["f1"] for c in curve], color=FAMILY_COLOR["encoder"],
            linewidth=2, marker="o", markersize=4, markeredgecolor="white")
    ax.scatter([here["share_to_llm"] * 100], [here["f1"]], s=90, color=FAMILY_COLOR["llm-local"],
               edgecolor="white", linewidth=2, zorder=4, label=f"threshold {threshold:.2f}")
    ax.axhline(enc_only["f1"], color=INK2, linestyle=":", linewidth=1, label="encoder only")
    ax.axhline(llm_only["f1"], color=INK2, linestyle="--", linewidth=1, label="LLM only")
    ax.set_xlabel("Sentences sent to the LLM (%)", color=INK2, fontsize=9)
    ax.set_ylabel("Strict F1", color=INK2, fontsize=9)
    ax.set_title("Cascade: accuracy vs share sent to the LLM", color=INK, fontsize=11, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return md, fig


# ---------------------------------------------------------------- Advisor tab

def advise(n_labelled, per_month, max_ms, budget, needs_offline):
    """Advisor tab: recommend prompting, fine-tuning or a cascade from the user's data, volume, latency and budget."""
    rows = R.summary_rows(R.headline_ids())
    curve = R.learning_curve()
    n_full = R.train_sentences() or 5000
    options = []
    # fine-tuned encoder: best curve point you can afford with your labels
    usable = [c for c in curve if (c[1] or n_full) <= n_labelled]
    if usable:
        c = usable[-1]
        enc_ms = next((r["latency_ms"] for r in rows if r["family"] == "encoder"), 5.0) or 5.0
        options.append({"Approach": f"Fine-tune PubMedBERT on your {n_labelled:,} labelled sentences",
                        "Expected F1": c[2], "Time / sentence": enc_ms, "Monthly API cost": 0.0,
                        "Offline": True, "Note": f"measured with {c[0]} training sentences"})
    for r in rows:
        if not r["family"].startswith("llm"):
            continue
        hosted = r["family"] == "llm-hosted"
        options.append({"Approach": f"Prompt {r['name']}" + (" (API)" if hosted else " (local)"),
                        "Expected F1": r["strict_f1"], "Time / sentence": r["latency_ms"] or 0,
                        "Monthly API cost": r["cost_per_1k"] * per_month / 1000, "Offline": not hosted,
                        "Note": "no labelled data needed"})
    ok = [o for o in options if o["Time / sentence"] <= max_ms and o["Monthly API cost"] <= budget
          and (o["Offline"] or not needs_offline)]
    # throughput check for local LLMs on one laptop
    for o in ok:
        if "(local)" in o["Approach"] and o["Time / sentence"]:
            capacity = 30 * 24 * 3600 * 1000 / o["Time / sentence"]
            if per_month > capacity:
                o["Note"] += f"; one laptop handles ~{capacity:,.0f}/month"
    ok.sort(key=lambda o: -o["Expected F1"])
    if not ok:
        verdict = "**No option meets all your constraints.** Relax the time limit or the budget."
    else:
        top = ok[0]
        verdict = f"### Recommended: {top['Approach']}\nExpected strict F1 **{top['Expected F1']:.3f}**."
        if usable and not top["Approach"].startswith("Fine-tune"):
            verdict += " (Your labelled data is not yet enough for fine-tuning to win.)"
        nxt = next((c for c in curve if (c[1] or n_full) > n_labelled and c[2] > top["Expected F1"]), None)
        if nxt:
            verdict += (f"\n\nLabelling up to **{nxt[0]}** sentences would let a fine-tuned PubMedBERT reach "
                        f"**{nxt[2]:.3f}**, at no per-sentence API cost.")
    df = pd.DataFrame([{**o, "Expected F1": round(o["Expected F1"], 3), "Time / sentence": fmt_ms(o["Time / sentence"]),
                        "Monthly API cost": f"${o['Monthly API cost']:,.2f}", "Offline": "yes" if o["Offline"] else "no"}
                       for o in options])
    return verdict, df


# ---------------------------------------------------------------- layout

def build():
    """Assemble the Gradio Blocks app with its five tabs."""
    sents = R.sentences()
    with gr.Blocks(title="Prompt or Train? Biomedical NER") as demo:
        gr.Markdown("# Prompt or Train?\nPrompted LLMs vs fine-tuned encoders for biomedical named-entity "
                    "recognition (BC5CDR: chemicals and diseases). CS 6120 final project, group 115.")
        with gr.Tab("Results"):
            gr.Markdown(takeaway())
            scope = gr.Radio(["Same sentences for every model", "Each run's own coverage"],
                             value="Same sentences for every model", label="Scoring")
            note = gr.Markdown()
            with gr.Row():
                scatter = gr.Plot(show_label=False)
                curve = gr.Plot(show_label=False)
            table = gr.Dataframe(interactive=False, wrap=True)
            scope.change(results_table, scope, [table, note, scatter, curve])
            demo.load(results_table, scope, [table, note, scatter, curve])

        with gr.Tab("Compare"):
            choices = compare_choices()
            default = [m for _, m in choices if "nfull" in m or "n100-" in m or R.load_run(m)[1].family == "llm"]
            with gr.Row():
                idx = gr.Number(value=0, precision=0, minimum=0, maximum=len(sents) - 1,
                                label=f"Test sentence (0-{len(sents) - 1})", scale=1)
                prev_b, next_b = gr.Button("◀ Previous", scale=0), gr.Button("Next ▶", scale=0)
                rand_b = gr.Button("Random sentence where models disagree", variant="primary", scale=1)
            models = gr.CheckboxGroup(choices, value=default, label="Models")
            view = gr.HTML()
            idx.submit(compare, [idx, models], [view, idx])
            models.change(compare, [idx, models], [view, idx])
            prev_b.click(lambda i, m: compare((i or 0) - 1, m), [idx, models], [view, idx])
            next_b.click(lambda i, m: compare((i or 0) + 1, m), [idx, models], [view, idx])
            rand_b.click(random_disagreement, models, [view, idx])
            demo.load(compare, [idx, models], [view, idx])

        with gr.Tab("Live"):
            status = gr.Markdown(live_status())
            text = gr.Textbox(value=live.first_known_example(), lines=3, label="Text")
            avail = live.available_models()
            live_models = gr.CheckboxGroup(avail, value=[k for _, k in avail[:2]], label="Models to run")
            with gr.Row():
                run_b = gr.Button("Find entities", variant="primary")
                refresh_b = gr.Button("Refresh available models")
            live_view = gr.HTML()
            live_table = gr.Dataframe(interactive=False)
            run_b.click(run_live_text, [text, live_models], [live_view, live_table])
            refresh_b.click(refresh_live, None, [live_models, status])
            gr.Markdown("Local LLMs take a few seconds the first time (the model loads into memory).")

        with gr.Tab("Cascade"):
            enc_opts, llm_opts = cascade_options()
            enc_default = next((m for _, m in enc_opts if "n100-s13" in m), enc_opts[0][1] if enc_opts else None)
            llm_default = R.summary_rows([m for _, m in llm_opts])[0]["model_id"] if llm_opts else None
            with gr.Row():
                enc_dd = gr.Dropdown(enc_opts, value=enc_default, label="Encoder (answers first)")
                llm_dd = gr.Dropdown(llm_opts, value=llm_default, label="LLM (gets the unsure sentences)")
            thr = gr.Slider(0, 1, value=0.9, step=0.01, label="Confidence threshold")
            casc_md = gr.Markdown()
            casc_plot = gr.Plot(show_label=False)
            for comp in (enc_dd, llm_dd, thr):
                comp.change(cascade_view, [enc_dd, llm_dd, thr], [casc_md, casc_plot])
            demo.load(cascade_view, [enc_dd, llm_dd, thr], [casc_md, casc_plot])

        with gr.Tab("Advisor"):
            gr.Markdown("Tell us about your project; the recommendation uses the measured results above.")
            with gr.Row():
                n_lab = gr.Dropdown([0, 50, 100, 500, 1000, R.train_sentences() or 5000], value=0,
                                    label="Labelled sentences you have")
                vol = gr.Number(value=100000, label="Sentences to process per month")
            with gr.Row():
                max_ms = gr.Number(value=1000, label="Max time per sentence (ms)")
                budget = gr.Number(value=50, label="Monthly API budget (USD)")
                offline = gr.Checkbox(value=False, label="Data must stay on our machines")
            adv_b = gr.Button("Recommend", variant="primary")
            verdict = gr.Markdown()
            adv_table = gr.Dataframe(interactive=False, wrap=True)
            adv_b.click(advise, [n_lab, vol, max_ms, budget, offline], [verdict, adv_table])
            demo.load(advise, [n_lab, vol, max_ms, budget, offline], [verdict, adv_table])
    return demo


def main():
    """Launch the demo on 127.0.0.1 (port from $PORT, default 7860) and open the browser."""
    port = int(os.environ.get("PORT", 7860))
    build().launch(server_name="127.0.0.1", server_port=port, inbrowser=True, js=FORCE_LIGHT)


if __name__ == "__main__":
    main()
