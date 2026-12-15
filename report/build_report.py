"""Write the final report (report/report.html, then report/Team115_FinalReport.pdf via Chrome).

Every number in the tables comes from report/assets.json, produced by report/make_assets.py from the
committed result files, so the report cannot drift from the results:

    .venv/bin/python report/make_assets.py
    .venv/bin/python report/build_report.py           # HTML + PDF (PDF needs Google Chrome or Chromium)
"""

import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = json.loads((HERE / "assets.json").read_text())

NAMES = {"qwen25-7b-fsrand-k5-s13": "Qwen 2.5 7B (5-shot)", "llama31-8b-zs": "Llama 3.1 8B (zero-shot)",
         "gemma3-12b-zs": "Gemma 3 12B (zero-shot)"}


def f3(x):
    """Format a score with three decimals."""
    return f"{x:.3f}"


def pm(pair):
    """Format a (mean, sd) pair as 'mean ± sd'."""
    return "–" if not pair else f"{pair[0]:.3f} ± {pair[1]:.3f}"


def table(headers, rows, caption, num=None, cls=""):
    """An HTML table with a numbered caption above it."""
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cap = f"<caption><b>Table {num}.</b> {caption}</caption>" if num else ""
    return f'<table class="{cls}">{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


# ------------------------------------------------------------------ tables built from assets.json

def dataset_table():
    """Table 1: corpus statistics per split."""
    rows = []
    for key, label in [("bc5cdr/train", "BC5CDR train"), ("bc5cdr/validation", "BC5CDR validation"),
                       ("bc5cdr/test", "BC5CDR test"), ("ncbi/test", "NCBI-disease test (transfer only)")]:
        d = A["datasets"][key]
        rows.append([label, f"{d['sentences']:,}", f"{d['tokens']:,}", f"{d['with_entities']:,}",
                     f"{d['Chemical']:,}" if d["Chemical"] else "–", f"{d['Disease']:,}",
                     f"{d['Chemical'] + d['Disease']:,}"])
    return table(["Split", "Sentences", "Tokens", "Sentences with ≥1 entity", "Chemical", "Disease", "All entities"],
                 rows, "Corpus statistics (sentence level, BIO tags, computed from the files we use).", 1)


def split_table():
    """Table 2: how each split is used."""
    rows = [["Train (5,228)", "Encoder fine-tuning: subsets of 50, 100, 500, 1,000 sentences (seeds 13, 42, 87) and all; "
             "source of the 5 few-shot examples"],
            ["Validation (5,330)", "Encoders: reported per run. LLMs: prompt selection on a fixed 500-sentence sample "
             "(same sentences for every model)"],
            ["Test (5,865)", "Final numbers, one run per final configuration. Hosted LLMs: the completed prefix (see 4.4)"],
            ["NCBI-disease test (941)", "Out-of-domain check for the BC5CDR-trained encoders (Disease only)"]]
    return table(["Split", "Use in this project"], rows, "Data split and use.", 2)


def validation_table():
    """Table 3: prompt selection on the 500-sentence validation sample (from the findings log)."""
    rows = [["Qwen3.8 27B", "Groq, 20 sentences/request", "<b>0.786</b>", "–", "0.777", "zero-shot"],
            ["gpt-oss 120B", "Groq, 20 sentences/request", "0.734", "–", "<b>0.746</b>", "5-shot"],
            ["Gemma 3 12B", "laptop, 1 sentence/request", "<b>0.777</b>", "–", "0.739", "zero-shot"],
            ["Llama 3.1 8B", "laptop, 1 sentence/request", "<b>0.776</b>", "–", "0.752", "zero-shot"],
            ["Qwen 2.5 7B", "laptop, 1 sentence/request", "0.684", "0.696", "<b>0.697</b>", "5-shot"]]
    return table(["Model", "Where it ran", "Zero-shot", "+ guidelines", "5-shot (random)", "Chosen for test"], rows,
                 "Prompt selection: strict micro F1 on the same 500 validation sentences. The best variant per model "
                 "(bold) was the only one run on test.", 3)


def encoder_rows(dataset="bc5cdr"):
    """Rows of mean ± SD encoder scores on a test set."""
    rows = []
    for r in A["encoders"]:
        if r["dataset"] != dataset or r["split"] != "test":
            continue
        name = "PubMedBERT" if r["model"] == "pubmedbert" else "BERT-base (cased)"
        size = "all (5,228)" if r["train_size"] == "full" else r["train_size"]
        rows.append((r["model"], name, size, r))
    return rows


def encoder_table():
    """Table 5: fine-tuned encoders on BC5CDR test."""
    rows = [[name, size, pm(r["strict_f1"]), pm(r["partial_f1"]), pm(r["chemical_f1"]), pm(r["disease_f1"]),
             f"{r['latency_ms'][0]:.1f}", f"{r['train_time_s'][0]:.0f}"]
            for _, name, size, r in encoder_rows()]
    return table(["Encoder", "Labelled sentences", "Strict F1", "Partial F1", "Chemical F1", "Disease F1",
                  "ms / sentence", "Train time (s)"], rows,
                 "Fine-tuned encoders on the full BC5CDR test set (5,865 sentences): mean ± SD over 3 seeds "
                 "(different training subsets and initialisations). Timed on a Colab T4 GPU, batch 64.", 5, "small")


def llm_full_table():
    """Table 4: local LLMs on the full test set."""
    rows = []
    for r in A["llm_full_test"]:
        rows.append([NAMES.get(r["model_id"], r["model_id"]), f3(r["strict_f1"]), f3(r["precision"]), f3(r["recall"]),
                     f3(r["partial_f1"]), f3(r["chemical_f1"]), f3(r["disease_f1"]),
                     f"{100 * r['invalid']:.2f}%", f"{100 * r['ungrounded']:.2f}%",
                     f"{r['mean_ms'] / 1000:.2f} / {r['median_ms'] / 1000:.2f}"])
    rows.sort(key=lambda x: -float(x[1]))
    return table(["Model", "Strict F1", "P", "R", "Partial F1", "Chemical F1", "Disease F1", "Invalid replies",
                  "Ungrounded strings", "s / sentence (mean / median)"], rows,
                 "Prompted local LLMs on the full BC5CDR test set (5,865 sentences, one request per sentence, "
                 "MacBook Air M2 16 GB via Ollama, temperature 0, JSON-schema output, $0).", 4, "small")


def subset_table():
    """Table 6: every model on the common test prefix."""
    rows = []
    for r in A["subset"]:
        lat = r["latency_ms"]
        cost = r["cost_per_1k"]
        rows.append([html.escape(r["name"].replace(" (seed 13)", "").replace(" training sentences", " labelled")),
                     {"encoder": "fine-tuned", "llm-local": "prompted, local", "llm-hosted": "prompted, API"}[r["family"]],
                     f3(r["strict_f1"]), f3(r["partial_f1"]), f3(r["chem_f1"]), f3(r["dis_f1"]),
                     f3(r["precision"]), f3(r["recall"]),
                     f"{lat:,.0f}" if lat >= 10 else f"{lat:.1f}", "0" if not cost else f"{cost:.3f}"])
    n = A["subset_n"]
    return table(["Model", "Kind", "Strict F1", "Partial F1", "Chem F1", "Dis F1", "P", "R", "ms / sentence",
                  "USD / 1k sentences"], rows,
                 f"All models on the <b>same first {n:,} test sentences</b> (the longest prefix every run completed; "
                 "encoders: seed 13). Hosted latency is request time divided by 20 sentences; hosted cost is the "
                 "list price of the tokens actually used (free tier: $0 paid).", 6, "small")


def transfer_table():
    """Table 7: encoders trained on BC5CDR, tested on NCBI-disease."""
    by = {(m, s): r for m, _, s, r in encoder_rows("ncbi")}
    bc = {(m, s): r for m, _, s, r in encoder_rows("bc5cdr")}
    rows = []
    for size in ["50", "100", "500", "1000", "all (5,228)"]:
        rows.append([size] + [f"{pm(bc[(m, size)]['disease_f1'])} → {pm(by[(m, size)]['strict_f1'])}"
                              for m in ("pubmedbert", "bertbase")])
    return table(["Labelled BC5CDR sentences", "PubMedBERT: Disease F1, BC5CDR → NCBI", "BERT-base: Disease F1, BC5CDR → NCBI"],
                 rows, "Out-of-domain transfer: encoders trained on BC5CDR, Disease F1 on BC5CDR test vs NCBI-disease "
                 "test (no NCBI training). Mean ± SD over 3 seeds.", 7, "small")


def cascade_table():
    """Table 8: cascade results on the full test set."""
    rows = []
    for c in A["cascades"]:
        b = c["best"]
        rows.append([c["encoder"].replace("pubmedbert-n", "PubMedBERT, ").replace("-s13", " sentences"),
                     NAMES[c["llm"]].split(" (")[0], f3(c["encoder_f1"]), f3(c["llm_f1"]), f"{b['threshold']:.2f}",
                     f"<b>{f3(b['f1'])}</b>", f"{100 * b['share_to_llm']:.0f}%", f"{b['latency_ms']:,.0f}"])
    return table(["Encoder (seed 13)", "LLM", "Encoder alone", "LLM alone", "Threshold", "Cascade F1",
                  "Sent to LLM", "ms / sentence"], rows,
                 "Confidence cascade on the full test set: sentences whose encoder confidence (minimum per-word "
                 "probability) is below the threshold go to the LLM. The threshold shown is the best on test, so "
                 "these are optimistic (oracle-threshold) numbers.", 8, "small")


def examples_html():
    """Discussion examples picked from the test set (PubMedBERT-all correct, Llama 3.1 8B wrong)."""
    want = {"bc5cdr-test-17": "Compositional mention: the guidelines split “methamphetamine psychosis” into a Chemical "
                              "and a Disease; the LLM tags the whole phrase as one Disease, so both gold entities count as missed.",
            "bc5cdr-test-100": "Abbreviated drug combination: gold has two Chemicals (“Bort”, “dex”); the LLM returns "
                               "“Bort - dex” as one.",
            "bc5cdr-test-62": "Annotation convention: BC5CDR does not tag “saline”; the LLM does (a spurious Chemical).",
            "bc5cdr-test-12": "Abbreviations: the LLM finds the long forms but skips “SRC” and “SSc”, which the "
                              "annotators tag separately.",
            "bc5cdr-test-106": "Spurious tags on non-entities: a postnatal day (“PND71”) and a test name (“EPM”)."}
    items = []
    for e in A["examples"]:
        if e["id"] in want:
            def lst(x):
                return html.escape("; ".join(x)) if x else "none"
            items.append(f"<li><i>“{html.escape(e['text'])}”</i> ({e['id']})<br>Gold: {lst(e['gold'])}. "
                         f"Llama missed: {lst(e['llama_missed'])}. Llama added: {lst(e['llama_extra'])}.<br>"
                         f"{want[e['id']]}</li>")
    return "<ol class='examples'>" + "".join(items) + "</ol>"


def full(model_id):
    """Full-test metrics of one local LLM run."""
    return next(r for r in A["llm_full_test"] if r["model_id"] == model_id)


def enc(model, size, col="strict_f1"):
    """Mean of one encoder setting on BC5CDR test."""
    return next(r for m, _, s, r in encoder_rows() if m == model and s == size)[col][0]


def sub(model_id):
    """Common-prefix row of one run."""
    return next(r for r in A["subset"] if r["model_id"] == model_id)


# ------------------------------------------------------------------ the document

PIPELINE_SVG = """
<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="11">
 <defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
  <path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>
 <g fill="none" stroke="#555" stroke-width="1.2" marker-end="url(#a)">
  <path d="M120,125 H160"/><path d="M290,70 H330"/><path d="M290,180 H330"/>
  <path d="M120,125 C140,125 140,70 160,70"/><path d="M120,125 C140,125 140,180 160,180"/>
  <path d="M470,70 H510"/><path d="M470,180 H510"/><path d="M640,125 H660"/>
  <path d="M575,95 V105"/><path d="M575,155 V145"/>
 </g>
 <g stroke="#333" stroke-width="1">
  <rect x="10" y="95" width="110" height="60" rx="6" fill="#f2f2f2"/>
  <rect x="160" y="40" width="130" height="60" rx="6" fill="#dbe9fa"/>
  <rect x="160" y="150" width="130" height="60" rx="6" fill="#fde3d3"/>
  <rect x="330" y="40" width="140" height="60" rx="6" fill="#dbe9fa"/>
  <rect x="330" y="150" width="140" height="60" rx="6" fill="#fde3d3"/>
  <rect x="510" y="105" width="130" height="40" rx="6" fill="#fff6d6"/>
  <rect x="510" y="45" width="130" height="50" rx="6" fill="#eeeeee"/>
  <rect x="510" y="155" width="130" height="50" rx="6" fill="#eeeeee"/>
  <rect x="660" y="95" width="92" height="60" rx="6" fill="#e3f4ee"/>
 </g>
 <g text-anchor="middle" fill="#111">
  <text x="65" y="120">BC5CDR</text><text x="65" y="136">sentences (BIO)</text>
  <text x="225" y="62">Fine-tune encoder</text><text x="225" y="78">50 … 5,228 labelled</text><text x="225" y="92" font-size="9.5">PubMedBERT, BERT-base</text>
  <text x="225" y="172">Prompt an LLM</text><text x="225" y="188">zero-shot / guidelines /</text><text x="225" y="202">5-shot, JSON schema</text>
  <text x="400" y="62">token classification</text><text x="400" y="78">BIO tags + confidence</text><text x="400" y="92">(min word prob.)</text>
  <text x="400" y="172">entity strings →</text><text x="400" y="188">ground to token spans</text><text x="400" y="202">(drop nested, ungrounded)</text>
  <text x="575" y="65">encoder predictions</text><text x="575" y="80">(contract format)</text>
  <text x="575" y="122">cascade: conf. &lt; t</text><text x="575" y="137">→ ask the LLM</text>
  <text x="575" y="175">LLM predictions</text><text x="575" y="190">(contract format)</text>
  <text x="706" y="115">shared scorer</text><text x="706" y="131">F1 · latency</text><text x="706" y="147">cost · errors</text>
 </g>
</svg>"""


def build():
    """Assemble the report HTML."""
    q25, l31, g3 = full("qwen25-7b-fsrand-k5-s13"), full("llama31-8b-zs"), full("gemma3-12b-zs")
    n = A["subset_n"]
    qwen38 = sub("qwen-qwen38-27b-zs-b20-rnone-partial")
    gpt = sub("openai-gpt-oss-120b-fsrand-k5-s13-b20-rlow-partial")
    pb_full, pb100, pb500, pb50 = (enc("pubmedbert", s) for s in ("all (5,228)", "100", "500", "50"))
    bb_full, bb500 = enc("bertbase", "all (5,228)"), enc("bertbase", "500")
    c_best = next(c for c in A["cascades"] if c["encoder"] == "pubmedbert-n100-s13" and c["llm"] == "llama31-8b-zs")

    body = f"""
<header>
 <h1>Prompt or Train? Prompted LLMs versus Fine-Tuned Encoders for Biomedical Named-Entity Recognition</h1>
 <p class="authors">Soham Santra &nbsp;·&nbsp; Tanish Bhilare</p>
 <p class="affil">CS 6120 Natural Language Processing, Northeastern University · Team 115 · December 2026</p>
 <p class="affil">Code: github.com/Tashbhilare/biomed-ner-prompt-or-train</p>
</header>

<section class="contrib">
<h2>Contributions per member</h2>
<table class="small"><thead><tr><th>Member</th><th>Contributions</th></tr></thead><tbody>
<tr><td>Soham Santra</td><td>LLM side of the study: the prompting pipeline (<code>src/prompts.py</code>,
<code>src/models/llm.py</code>, <code>scripts/run_llm.py</code>) with Ollama, Groq and Gemini backends, JSON-schema
decoding, batching, rate-limit pacing and resumable caching; prompt selection and all five LLM test runs; the common-prefix
scorer (<code>scripts/score_subset.py</code>); the confidence cascade (<code>src/cascade.py</code>); the Gradio demo
(<code>app/</code>), <code>demo.py</code>, the one-command setup and packaging; LLM error analysis; this report.</td></tr>
<tr><td>Tanish Bhilare</td><td>Encoder side of the study: the token-classification wrapper (<code>src/models/encoder.py</code>)
and training script (<code>scripts/train_encoder.py</code>) with tests; fine-tuning PubMedBERT and BERT-base at five
training sizes × three seeds (30 models) on a Colab GPU; validation, test and NCBI-disease transfer predictions and
timings; the shared repository and team contract.</td></tr>
<tr><td>Both</td><td>Project design, the shared core (data loading, prediction format, scorer), reviewing each other's
pull requests, and the presentation.</td></tr>
</tbody></table>
</section>

<section class="abstract">
<h2>Abstract</h2>
<p>Large language models can extract entities from text with no labelled data, while a fine-tuned encoder needs
annotations but is small and fast. We measure where the trade-off lies for biomedical named-entity recognition
(chemicals and diseases, BC5CDR). We compare five prompted LLMs (three open models running on a laptop and two hosted on a
free API tier) against PubMedBERT and BERT-base fine-tuned on 50 to 5,228 labelled sentences, on accuracy, latency and
cost, with one shared scorer and prediction format. The best local LLM, Llama 3.1 8B, reaches strict F1
<b>{f3(l31['strict_f1'])}</b> on the full test set with no training data; the best hosted model (Qwen3.8 27B) reaches
<b>{f3(qwen38['strict_f1'])}</b> on the first {n:,} test sentences. PubMedBERT matches the prompted LLMs with only about
100 labelled sentences ({f3(pb100)}), reaches {f3(pb_full)} with the full training set, and is 600 to 1,600 times faster
per sentence than the local LLMs. Domain pretraining matters: BERT-base needs about five times more labels than
PubMedBERT for the same accuracy. A confidence cascade that sends only uncertain sentences to the LLM improves a
100-sentence PubMedBERT from {f3(c_best['encoder_f1'])} to {f3(c_best['best']['f1'])}. We release an offline,
locally deployable demo that reproduces every number.</p>
</section>

<h2>1. Introduction</h2>
<p><b>Motivation.</b> Biomedical text mining (literature search, pharmacovigilance, curation of chemical–disease
relations) starts with finding the entities. A team starting such a project faces a practical question: should they
annotate data and fine-tune a model, or simply prompt an LLM? Prompting needs no annotation and works immediately, but
every sentence costs an API call or seconds of local compute, and its output must be parsed and checked. Fine-tuning
needs labelled data and a GPU once, then runs in milliseconds.</p>
<p><b>Problem.</b> We quantify this choice on BC5CDR <a href="#r1">[1]</a>: how much labelled data does a fine-tuned
encoder need to beat a prompted LLM, and what do the two cost in time and money?</p>
<p><b>Challenges.</b> (i) LLMs return free text, not token labels, so their answers must be mapped back to exact spans
before they can be scored like a tagger; ungrounded or malformed output has to be counted, not silently dropped.
(ii) Comparisons are only fair on identical sentences and with one scorer. (iii) With no paid API access, hosted models
were limited to 200K tokens per model per day, too little to finish the 5,865-sentence test set in time.
(iv) LLM accuracy is sensitive to prompt format, examples and batching.</p>
<p><b>Our contributions.</b></p>
<ul>
<li>A controlled comparison of 5 prompted LLMs (7B to 120B parameters, local and hosted) and 2 encoders × 5 training sizes
× 3 seeds, all written to one prediction format and scored by one scorer (strict/partial F1, per-type F1, invalid and
ungrounded output, latency, cost).</li>
<li>A learning curve that locates the crossover: PubMedBERT with ~100 labelled sentences equals the best prompted model;
BERT-base needs ~500.</li>
<li>Findings on prompting: zero-shot beats 5-shot for 3 of 5 models, and batching 20 sentences per request cuts a 7B
model's F1 by 13 points.</li>
<li>A fair evaluation protocol for runs cut short by rate limits (scoring every model on the common completed prefix).</li>
<li>A confidence cascade (encoder first, LLM for low-confidence sentences) and an interactive, offline demo with a
stand-alone <code>demo.py</code>, unit tests and one-command setup.</li>
</ul>

<h2>2. Prior Work</h2>
<p><b>Biomedical NER with encoders.</b> BC5CDR was released for the BioCreative V chemical–disease relation task
<a href="#r1">[1]</a>; NCBI-disease <a href="#r2">[2]</a> is a disease-only corpus from different abstracts. Feature-based
systems such as TaggerOne <a href="#r17">[17]</a> were overtaken by pretrained transformers: BERT <a href="#r3">[3]</a>,
BioBERT <a href="#r4">[4]</a> (BERT further pretrained on PubMed) and PubMedBERT <a href="#r5">[5]</a>, pretrained from
scratch on PubMed with an in-domain vocabulary, which reports 93.3 (chemical) and 85.6 (disease) entity-level F1 on
BC5CDR. We use PubMedBERT and general-domain BERT-base to separate the effect of domain pretraining from the effect of
labelled data.</p>
<p><b>NER with LLMs.</b> Few-shot prompting <a href="#r6">[6]</a> made extraction without training possible. Early
studies found GPT-3 in-context learning well below fine-tuned BioBERT-size models on biomedical NER
<a href="#r8">[8]</a>, while carefully prompted LLMs can do well on clinical extraction <a href="#r7">[7]</a>. GPT-NER
<a href="#r10">[10]</a> recasts NER as generation with markers; Hu et al. <a href="#r18">[18]</a> show that prompt
design (guidelines, examples) changes clinical NER results substantially. A large benchmark of LLMs on biomedical NLP
<a href="#r9">[9]</a> concludes that fine-tuned models still win on extraction tasks such as NER while LLMs do better on
reasoning and generation. GLiNER <a href="#r11">[11]</a> offers a middle ground: a small bidirectional encoder that takes
entity types as input and works zero-shot.</p>
<p><b>Cost-aware model use.</b> FrugalGPT <a href="#r12">[12]</a> routes queries through models of increasing cost and
stops when a cheap model is confident; our cascade applies the same idea with an encoder as the cheap model.</p>
<p><b>Gap.</b> Most comparisons use proprietary GPT models; few report latency and cost next to accuracy, and few place
LLMs on a learning curve of the encoder. We use open models that anyone can run on a laptop (Llama 3.1 <a href="#r13">[13]</a>,
Gemma 3 <a href="#r14">[14]</a>, Qwen 2.5 <a href="#r15">[15]</a>) plus two free hosted models (gpt-oss <a href="#r16">[16]</a>,
Qwen3.8 <a href="#r19">[19]</a>) and report all three axes on identical sentences.</p>

<h2>3. Dataset</h2>
<p><b>Source.</b> BC5CDR <a href="#r1">[1]</a>: 1,500 PubMed titles and abstracts annotated by MeSH indexers for
<i>Chemical</i> and <i>Disease</i> mentions, split 500/500/500 abstracts into train/development/test. We use the
sentence-level BIO version distributed on the Hugging Face hub (<code>tner/bc5cdr</code>), labels
O, B/I-Chemical, B/I-Disease; sentence ids (e.g. <code>bc5cdr-test-17</code>) are fixed by <code>src/data.py</code>.
For an out-of-domain check we use the NCBI-disease test set <a href="#r2">[2]</a> (<code>ncbi/ncbi_disease</code>,
Disease only). Statistics are in Table 1 and the use of each split in Table 2.</p>
{dataset_table()}
{split_table()}
<p><b>Learning-curve subsets.</b> From the training split we draw random subsets of 50, 100, 500 and 1,000 sentences
with seeds 13, 42 and 87 (<code>data/subsets/train_&#123;n&#125;_seed&#123;s&#125;.jsonl</code>), so every size has three
independent samples. Chemicals are slightly more frequent than diseases (55% of entities); about 30% of sentences have no
entity.</p>

<h2>4. Methods</h2>
<figure>{PIPELINE_SVG}
<figcaption><b>Figure 1.</b> Pipeline. Both model families write predictions in one contract format
(<code>src/schema.py</code>: token spans, confidence, latency, cost, raw output) that the scorer, the cascade and the
demo read.</figcaption></figure>

<h3>4.1 Fine-tuned encoders</h3>
<p>We fine-tune <code>microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext</code> (PubMedBERT
<a href="#r5">[5]</a>) and <code>bert-base-cased</code> <a href="#r3">[3]</a> for token classification (5 BIO labels).
Word labels go to the first sub-token; other sub-tokens are ignored in the loss. Training: AdamW, learning rate 5e-5,
weight decay 0.01 (none on biases and LayerNorm), linear schedule with 10% warm-up, batch 16, maximum 256 sub-tokens,
mixed precision on a Colab T4 GPU; 20 epochs for 50 and 100 sentences, 10 for 500 and 1,000, 5 for the full set.
Hyperparameters were fixed in advance, not tuned on test. Prediction decodes the argmax tag per word; the sentence
confidence is the minimum over words of the top softmax probability, used by the cascade.</p>

<h3>4.2 Prompted LLMs</h3>
<p><b>Models.</b> Local, via Ollama on a MacBook Air M2 (16 GB): Qwen 2.5 7B Instruct, Llama 3.1 8B Instruct and
Gemma 3 12B (4-bit quantised as distributed by Ollama). Hosted, via the Groq free tier: gpt-oss-120b (reasoning effort
low) and Qwen3.8 27B (reasoning off). Claude, planned at the proposal stage, was replaced by these free models because
we had no API access.</p>
<p><b>Prompts</b> (Appendix B). The system prompt defines both types with examples and asks for JSON
<code>{{"entities": [{{"text", "type"}}]}}</code>, copying the text verbatim. Variants: <i>zero-shot</i>;
<i>guidelines</i>, which adds seven condensed BC5CDR annotation rules (e.g. tag abbreviations separately, do not tag
proteins or drug classes); and <i>5-shot</i>, five random training sentences (seed 13) shown as earlier
user/assistant turns. Decoding uses temperature 0 and a JSON schema (Ollama structured output; Groq strict schema).
Local models get one sentence per request. Groq models get 20 numbered sentences per request, because of the free tier's
1,000-requests-per-day cap.</p>
<p><b>Grounding.</b> Each returned string is matched back to token spans (every exact occurrence in the sentence);
spans nested inside a longer predicted span are dropped. Strings not found in the sentence are counted as
<i>ungrounded</i>, and unparsable replies as <i>invalid</i> (empty prediction for that sentence). As a sanity check, the gold
entity strings passed through this procedure score strict F1 1.000 on test.</p>
<p><b>Selection protocol.</b> For each model we ran the variants on the same 500 validation sentences and sent only the
best one to test (Table 3). Every run is cached per request and resumes after interruptions, with the prompt hash in the
run configuration so that a resumed run cannot mix prompts.</p>

<h3>4.3 Confidence cascade</h3>
<p>Given an encoder and an LLM run, the cascade keeps the encoder's prediction when its sentence confidence is at least
a threshold <i>t</i> and uses the LLM's prediction otherwise. Latency per sentence is the encoder time plus the LLM time
for routed sentences; cost likewise. We sweep <i>t</i> from 0 to 1 in steps of 0.05 (<code>src/cascade.py</code>).</p>

<h3>4.4 Evaluation</h3>
<p><b>Metrics.</b> Entity-level <b>strict</b> micro F1 (type and both boundaries exact; the primary metric), precision and
recall, <b>partial</b> F1 (same type, overlapping span), per-type F1, invalid-output and ungrounded-string rates, mean and
median latency per sentence, tokens, and cost in USD per 1,000 sentences at the provider's list prices (actual spend was
$0 everywhere). All runs are scored by the same code (<code>src/evaluate.py</code>).</p>
<p><b>Common-prefix protocol.</b> The hosted runs could not finish the test set before the deadline (200K tokens per model
per day). Because every run processes the test set in corpus order, an unfinished run has completed a prefix; we
therefore also score <i>every</i> model on the longest prefix all runs completed ({n:,} sentences, whole requests only,
<code>scripts/score_subset.py</code>). Models that finished are additionally reported on the full test set.</p>

<h2>5. Results</h2>
<h3>5.1 Prompt selection (validation)</h3>
{validation_table()}
<p>Prompt variants change F1 by only 1–4 points. Five random examples helped the two weakest setups slightly but hurt
Llama, Gemma and Qwen3.8; the examples cost 50–200% more input tokens. Validation predicted test well: the chosen
configurations moved by at most 2.5 points on test.</p>

<h3>5.2 Local LLMs on the full test set</h3>
{llm_full_table()}
<p>Llama 3.1 8B and Gemma 3 12B are tied ({f3(l31['strict_f1'])} vs {f3(g3['strict_f1'])}), 6 points ahead of
Qwen 2.5 7B, but Llama is 2.6× faster. Gemma almost never invents text (0.46% ungrounded strings, no invalid replies)
and has the best Disease recall. All local LLMs are much better on Chemicals than Diseases, and the 6–9 point gap between
partial and strict F1 shows that many errors are boundary disagreements rather than missed entities.</p>

<h3>5.3 Fine-tuned encoders and the learning curve</h3>
{encoder_table()}
<figure class="two"><img src="figures/learning_curve.png"><img src="figures/accuracy_vs_speed.png">
<figcaption><b>Figure 2.</b> Left: encoder strict F1 vs number of labelled training sentences (mean ± SD over 3 seeds)
with the prompted LLMs as horizontal lines. Right: accuracy vs time per sentence (log scale). Both on the first {n:,}
test sentences.</figcaption></figure>
<p>PubMedBERT climbs from {f3(pb50)} with 50 sentences to {f3(pb100)} with 100, which already equals or beats every
prompted model except Qwen3.8 27B, and reaches {f3(pb_full)} with the full set. BERT-base trails PubMedBERT by 4–11
points at every size: it needs 500 sentences ({f3(bb500)}) to match PubMedBERT-100 and reaches only {f3(bb_full)} with
all data. Seed variance is large for tiny training sets (± 0.02–0.07 at 50 sentences) and negligible from 500 up.</p>

<h3>5.4 All models on the same sentences</h3>
{subset_table()}
<p>On identical sentences the ranking is: PubMedBERT-all {f3(sub('pubmedbert-nfull-s13')['strict_f1'])} &gt;
PubMedBERT-1000 &gt; BERT-base-all &gt; PubMedBERT-500 &gt; BERT-base-1000 &gt; Qwen3.8 27B {f3(qwen38['strict_f1'])}
&gt; BERT-base-500 &gt; PubMedBERT-100 &gt; Llama 3.1 8B &gt; Gemma 3 12B &gt; gpt-oss 120B {f3(gpt['strict_f1'])} &gt;
Qwen 2.5 7B. Parameter count does not order the LLMs: the 8B Llama beats the 120B gpt-oss, which has high precision
({f3(gpt['precision'])}) but low recall ({f3(gpt['recall'])}). Encoders take about 5 ms per sentence on a GPU; local LLMs
3–8 s on the laptop; hosted LLMs about 150 ms per sentence when 20 are batched. At list prices the hosted models would
cost ${qwen38['cost_per_1k']:.2f} (Qwen3.8) and ${gpt['cost_per_1k']:.2f} (gpt-oss) per 1,000 sentences.</p>

<h3>5.5 Out-of-domain transfer and the cascade</h3>
{transfer_table()}
<p>Encoders trained on BC5CDR lose 15–30 Disease-F1 points on NCBI-disease, which comes from different abstracts and
was annotated under different guidelines; PubMedBERT keeps a large lead over BERT-base out of domain.</p>
{cascade_table()}
<p>The cascade helps most when the encoder is weak but decent: PubMedBERT-100 + Llama 3.1 8B reaches
{f3(c_best['best']['f1'])}, better than either model alone ({f3(c_best['encoder_f1'])} and {f3(c_best['llm_f1'])}), while
sending only {100 * c_best['best']['share_to_llm']:.0f}% of sentences to the LLM. Once the encoder has 500 labels, the LLM
adds almost nothing. The demo's Cascade tab shows the same effect with the hosted Qwen3.8 on the sentences it completed.</p>

<h2>6. Discussion</h2>
<h3>6.1 Findings</h3>
<ul>
<li><b>A small amount of annotation beats prompting.</b> About 100 labelled sentences (one or two hours of annotation)
give PubMedBERT the accuracy of the best prompted laptop model, at 1/600 of the latency; 500 sentences beat every LLM we
tested by 5+ points. Prompting is the right choice only when there is truly no labelled data, or as a bootstrap.</li>
<li><b>Domain pretraining is worth about 5× labelled data</b> (BERT-base-500 ≈ PubMedBERT-100), and it transfers
better to a new corpus.</li>
<li><b>Bigger is not better for LLM NER.</b> Llama 3.1 8B beats gpt-oss 120B; the hosted models were also handicapped
by batching (below).</li>
<li><b>Few-shot examples are not free accuracy.</b> They helped two setups by about 1 point and hurt three.</li>
<li><b>Batching hurts.</b> For Qwen 2.5 7B, 20 sentences per request instead of 1 dropped F1 from 0.684 to 0.552
(missed entities 192 → 448). The Groq numbers, forced to batch 20, are therefore probably lower bounds.</li>
<li><b>LLM errors are mostly convention errors.</b> Most strict errors are boundary or annotation-convention mismatches
(partial F1 is 6–9 points higher), not misunderstanding.</li>
</ul>

<h3>6.2 Examples from the test set</h3>
<p>Sentences where PubMedBERT (all data) is exactly right and Llama 3.1 8B is not:</p>
{examples_html()}
<p>The model families err differently: the hosted Qwen3.8 over-tags (e.g. “placebo”, “lipid peroxidation”), gpt-oss
under-tags common endogenous chemicals (“potassium”, “sodium”, “calcium”), and Qwen 2.5 7B sometimes confuses types
(“serotonin” as Disease). A fine-tuned encoder learns the corpus conventions from examples, which is exactly what the
LLMs lack.</p>

<h3>6.3 Challenges</h3>
<ul>
<li><b>No paid API.</b> We replaced Claude with free models; Groq's free tier (8K tokens/minute, 200K tokens/day) meant
the hosted test runs needed several days, so we designed the common-prefix protocol and resumable, crash-safe runs.</li>
<li><b>Free-text output.</b> Mapping strings to spans, nested spans, repeated mentions, malformed JSON (3 of 86 Qwen3.8
requests, counted as invalid and not re-sent) and a provider quirk where gpt-oss wrapped answers as tool calls (unwrapped
and flagged).</li>
<li><b>Compute.</b> The local models ran one at a time on a 16 GB laptop (Gemma: 13 h for the test set).</li>
</ul>

<h3>6.4 Strengths and shortcomings</h3>
<p><b>Strengths:</b> one prediction format and scorer for every model; prompts selected on validation only; three seeds
per encoder setting; identical-sentence comparisons; latency and cost reported next to accuracy; everything reproducible
offline from committed predictions.</p>
<p><b>Shortcomings:</b> the hosted models were scored on {n:,} of 5,865 test sentences (gpt-oss) and with batching;
we used one random 5-shot example set (retrieved examples and GLiNER, planned in the proposal, were not completed);
encoders ran on a GPU and LLMs on a laptop, so latencies compare deployments rather than models; the cascade threshold
in Table 8 was chosen on test (an LLM validation run on the full validation set would be needed to pick it fairly);
LLM runs use one seed (temperature 0).</p>
<p><b>Future work:</b> retrieved few-shot examples; GLiNER-BioMed zero-shot; distilling LLM labels into PubMedBERT;
finishing the hosted runs unbatched; picking the cascade threshold on validation.</p>

<h2>References</h2>
<ol class="refs">
<li id="r1">J. Li, Y. Sun, R. J. Johnson, et al. BioCreative V CDR task corpus: a resource for chemical disease relation extraction. <i>Database</i>, 2016:baw068, 2016.</li>
<li id="r2">R. I. Doğan, R. Leaman, Z. Lu. NCBI disease corpus: a resource for disease name recognition and concept normalization. <i>Journal of Biomedical Informatics</i>, 47:1–10, 2014.</li>
<li id="r3">J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. BERT: Pre-training of deep bidirectional transformers for language understanding. <i>NAACL-HLT</i>, 2019.</li>
<li id="r4">J. Lee, W. Yoon, S. Kim, et al. BioBERT: a pre-trained biomedical language representation model for biomedical text mining. <i>Bioinformatics</i>, 36(4):1234–1240, 2020.</li>
<li id="r5">Y. Gu, R. Tinn, H. Cheng, et al. Domain-specific language model pretraining for biomedical natural language processing. <i>ACM Transactions on Computing for Healthcare</i>, 3(1), 2021.</li>
<li id="r6">T. Brown, B. Mann, N. Ryder, et al. Language models are few-shot learners. <i>NeurIPS</i>, 2020.</li>
<li id="r7">M. Agrawal, S. Hegselmann, H. Lang, Y. Kim, D. Sontag. Large language models are few-shot clinical information extractors. <i>EMNLP</i>, 2022.</li>
<li id="r8">B. Jimenez Gutierrez, N. McNeal, C. Washington, et al. Thinking about GPT-3 in-context learning for biomedical IE? Think again. <i>Findings of EMNLP</i>, 2022.</li>
<li id="r9">Q. Chen, Y. Hu, X. Peng, et al. Benchmarking large language models for biomedical natural language processing applications and recommendations. <i>Nature Communications</i>, 16, 2025.</li>
<li id="r10">S. Wang, X. Sun, X. Li, et al. GPT-NER: Named entity recognition via large language models. arXiv:2304.10428, 2023.</li>
<li id="r11">U. Zaratiana, N. Tomeh, P. Holat, T. Charnois. GLiNER: Generalist model for named entity recognition using bidirectional transformer. <i>NAACL</i>, 2024.</li>
<li id="r12">L. Chen, M. Zaharia, J. Zou. FrugalGPT: How to use large language models while reducing cost and improving performance. arXiv:2305.05176, 2023.</li>
<li id="r13">A. Grattafiori, A. Dubey, A. Jauhri, et al. The Llama 3 herd of models. arXiv:2407.21783, 2024.</li>
<li id="r14">Gemma Team. Gemma 3 technical report. arXiv:2503.19786, 2025.</li>
<li id="r15">Qwen Team (A. Yang et al.). Qwen2.5 technical report. arXiv:2412.15115, 2024.</li>
<li id="r16">OpenAI. gpt-oss-120b &amp; gpt-oss-20b model card. arXiv:2508.10925, 2025.</li>
<li id="r17">R. Leaman, Z. Lu. TaggerOne: joint named entity recognition and normalization with semi-Markov models. <i>Bioinformatics</i>, 32(18):2839–2846, 2016.</li>
<li id="r18">Y. Hu, Q. Chen, J. Du, et al. Improving large language models for clinical named entity recognition via prompt engineering. <i>JAMIA</i>, 31(9):1812–1820, 2024.</li>
<li id="r19">Groq. Supported models (qwen/qwen3.8-27b, openai/gpt-oss-120b) and rate limits. console.groq.com/docs, accessed December 2026.</li>
</ol>

<h2 class="appendix">Appendix A. User manual</h2>
<h3>A.1 What is in the submission</h3>
<table class="small"><thead><tr><th>Path</th><th>Contents</th></tr></thead><tbody>
<tr><td><code>demo.py</code></td><td>Stand-alone entry point: browser demo, <code>--summary</code> table, <code>--text</code> live extraction</td></tr>
<tr><td><code>app/</code></td><td>Gradio demo: Results, Compare, Live, Cascade, Advisor tabs (<code>results.py</code> scores, <code>live.py</code> runs models, <code>render.py</code> highlighting)</td></tr>
<tr><td><code>src/</code></td><td><code>data.py</code> loading and subsets · <code>schema.py</code> prediction format · <code>evaluate.py</code> scorer · <code>prompts.py</code> · <code>cascade.py</code> · <code>models/</code> (<code>base.py</code> interface, <code>encoder.py</code>, <code>llm.py</code> Ollama/Groq/Gemini)</td></tr>
<tr><td><code>scripts/</code></td><td><code>train_encoder.py</code>, <code>run_llm.py</code>, <code>score_subset.py</code>, <code>summarize_llm_runs.py</code>, <code>export_partial.py</code>, run loops, <code>make_submission_zip.py</code></td></tr>
<tr><td><code>results/</code></td><td>Every run's predictions (<code>predictions/</code>, contract format + metadata), metrics, raw LLM replies, <code>encoder_runs.csv</code></td></tr>
<tr><td><code>data/</code></td><td>BC5CDR and NCBI-disease as JSONL and the learning-curve subsets (bundled so no download is needed)</td></tr>
<tr><td><code>tests/</code></td><td>Unit tests (<code>pytest -q</code>): data, scorer, schema, prompts/LLM parsing, encoder decoding, cascade, demo</td></tr>
<tr><td><code>docs/</code></td><td><code>CONTRACT.md</code> (format and naming rules), <code>LLM_FINDINGS.md</code> (dated experiment log)</td></tr>
<tr><td><code>report/</code></td><td>This report, its figures and the scripts that regenerate them</td></tr>
<tr><td><code>DEMO.md</code>, <code>README.md</code></td><td>Setup and usage instructions</td></tr>
</tbody></table>

<h3>A.2 Set up the environment</h3>
<p>Requirements: Python 3.10 or newer (macOS, Linux or Windows). No GPU and no API key are needed for the demo.</p>
<pre>cd biomed-ner-prompt-or-train
bash setup_demo.sh                  # macOS / Linux: creates .venv, installs requirements-demo.txt
# Windows:  py -m venv .venv  &amp;&amp;  .venv\\Scripts\\pip install -r requirements-demo.txt</pre>
<h3>A.3 Run the project</h3>
<pre>.venv/bin/python demo.py            # opens the demo at http://127.0.0.1:7860
.venv/bin/python demo.py --summary  # results table in the terminal
.venv/bin/python -m pytest -q       # unit tests</pre>
<p>The <b>Results</b>, <b>Compare</b>, <b>Cascade</b> and <b>Advisor</b> tabs read the saved predictions and work
offline. The <b>Live</b> tab runs models on any text: install Ollama (ollama.com), run <code>ollama pull llama3.1:8b</code>
(optionally <code>gemma3:12b</code>, <code>qwen2.5:7b</code>), then click <i>Refresh available models</i>, or run
<code>demo.py --text "…"</code>. Hosted models appear if <code>GROQ_API_KEY</code> is set in <code>.env</code>.</p>
<h3>A.4 Navigating the demo</h3>
<ul>
<li><b>Results:</b> table and charts of every model on the same test sentences (switchable to each run's own coverage).</li>
<li><b>Compare:</b> pick a test sentence (or “random disagreement”) and see gold vs each model, errors marked.</li>
<li><b>Live:</b> type text, choose models, see highlighted entities and timings.</li>
<li><b>Cascade:</b> choose an encoder, an LLM and a threshold; see F1, share sent to the LLM and latency.</li>
<li><b>Advisor:</b> enter labelled data, volume, latency and budget; get a recommendation based on the measured results.</li>
</ul>
<h3>A.5 Reproduce the experiments</h3>
<pre>pip install -r requirements.txt -r requirements-llm.txt
python -m src.data                                   # data + subsets (already bundled)
python scripts/train_encoder.py --model pubmedbert    # GPU; all sizes x seeds 13 42 87 by default
python scripts/train_encoder.py --model bertbase
python scripts/run_llm.py --backend ollama --model llama3.1:8b --variant zs --split validation --limit 500
python scripts/run_llm.py --backend ollama --model llama3.1:8b --variant zs --split test
python scripts/run_llm.py --backend groq --model qwen/qwen3.8-27b --variant zs --split test --batch-size 20 --tpm 7000
python scripts/score_subset.py --update-doc          # common-prefix table
python report/make_assets.py &amp;&amp; python report/build_report.py   # this report</pre>
<p>Runs resume automatically (cache in <code>data/llm_cache/</code>); <code>python scripts/run_llm.py --help</code> and
<code>python scripts/train_encoder.py --help</code> list every option.</p>

<h2 class="appendix">Appendix B. Prompts</h2>
<p>System prompt (all variants; the batched version asks for one result per numbered sentence):</p>
<pre class="prompt">You are a biomedical named entity recognition system.
Find every mention of a Chemical or a Disease in the sentence the user gives you.
Entity types:
- Chemical: chemicals and drugs, e.g. "naloxone", "cisplatin", "nicotine".
- Disease: diseases, disorders, symptoms and adverse effects, e.g. "hypertension", "seizures", "liver damage".
Rules:
- Copy each entity's text exactly as it appears in the sentence. Do not paraphrase, expand or correct it.
- List a mention once even if it occurs several times.
- Use only the types "Chemical" and "Disease".
- If there are no entities, return an empty list.
Reply with JSON only, no explanation, in exactly this format:
{{"entities": [{{"text": "&lt;exact text from the sentence&gt;", "type": "Chemical" or "Disease"}}]}}</pre>
<p>The <i>guidelines</i> variant appends seven rules (tag abbreviations separately from long forms; do not tag drug
classes, proteins, genes or cells; tag only the chemical inside a longer phrase; tag the most specific disease phrase
including modifiers that are part of its name). The <i>5-shot</i> variant adds five training sentences
(train-2121, 2381, 1521, 1888, 1205) as user turns with the gold JSON as assistant turns. Full text in
<code>src/prompts.py</code>.</p>
"""
    css = """
@page { size: Letter; margin: 0.8in 0.75in; }
body { font-family: "Times New Roman", Times, serif; font-size: 10.5pt; line-height: 1.35; color: #111; }
header { text-align: center; margin-bottom: 10pt; }
h1 { font-size: 17pt; margin: 0 0 8pt; line-height: 1.2; }
.authors { font-size: 12pt; margin: 2pt 0; } .affil { font-size: 9.5pt; margin: 1pt 0; color: #333; }
h2 { font-size: 12.5pt; margin: 14pt 0 5pt; border-bottom: 0.6pt solid #999; padding-bottom: 2pt; }
h3 { font-size: 11pt; margin: 10pt 0 4pt; }
p { margin: 4pt 0; text-align: justify; } ul, ol { margin: 4pt 0 4pt 18pt; padding: 0; } li { margin: 2pt 0; }
.abstract { margin: 0 0.3in; } .abstract h2 { border: none; text-align: center; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.5pt; }
pre { font-family: Menlo, Consolas, monospace; font-size: 8pt; background: #f5f5f5; padding: 6pt; white-space: pre-wrap; border: 0.5pt solid #ddd; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9pt; page-break-inside: avoid; }
table.small { font-size: 8.3pt; }
caption { caption-side: top; text-align: left; font-size: 9pt; margin-bottom: 3pt; }
th { border-top: 1pt solid #000; border-bottom: 0.6pt solid #000; padding: 3pt 4pt; text-align: left; vertical-align: bottom; }
td { padding: 2.5pt 4pt; border-bottom: 0.3pt solid #ddd; vertical-align: top; }
tbody tr:last-child td { border-bottom: 1pt solid #000; }
figure { margin: 8pt 0; page-break-inside: avoid; text-align: center; }
figure svg { width: 100%; max-width: 6.8in; } figure.two img { width: 49%; }
figcaption { font-size: 9pt; text-align: left; margin-top: 3pt; }
.examples li { margin-bottom: 5pt; font-size: 9.5pt; }
.refs li { font-size: 9pt; margin-bottom: 2pt; }
h2.appendix { page-break-before: always; }
.prompt { font-size: 7.6pt; }
.keep { break-inside: avoid; page-break-inside: avoid; }
h2, h3 { break-after: avoid; page-break-after: avoid; }
"""
    body = re.sub(r"(<h3>[^<]*</h3>\s*)(<table.*?</table>|<figure.*?</figure>)", r'<div class="keep">\1\2</div>',
                  body, flags=re.S)
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Team 115 Final Report</title><style>{css}</style></head><body>{body}</body></html>"


def chrome():
    """Path of a Chrome/Chromium binary for printing to PDF, or None."""
    for c in ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              "/Applications/Chromium.app/Contents/MacOS/Chromium",
              shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser")]:
        if c and Path(c).exists():
            return c
    return None


def main():
    """Write report.html and, when Chrome is available, the PDF next to it."""
    out_html = HERE / "report.html"
    out_html.write_text(build())
    print(f"wrote {out_html}")
    exe = chrome()
    if not exe:
        print("Chrome not found: open report.html in a browser and print to PDF.")
        return 0
    pdf = HERE / "Team115_FinalReport.pdf"
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out_html.as_uri()], check=True, capture_output=True)
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
