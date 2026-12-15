# Prompt or Train? LLMs vs. Fine-Tuned BERT for Biomedical NER

CS 6120 final project, Group 115. We compare prompted LLMs (Claude, zero/few-shot with
JSON output), zero-shot encoders (GLiNER) and fine-tuned BERT / PubMedBERT for finding
chemicals and diseases in biomedical text (BC5CDR), measuring accuracy, cost and latency.

**Team members: start with [docs/CONTRACT.md](docs/CONTRACT.md).**

## Layout

    src/config.py        paths, seeds, subset sizes                  (shared)
    src/data.py          load BC5CDR + NCBI-disease, build subsets   (shared)
    src/evaluate.py      strict/partial F1, invalid-output and hallucination rates (shared)
    src/schema.py        prediction file format: THE contract        (shared)
    src/models/base.py   model interface + stub model                (shared)
    scripts/             training and inference entry points
    app/                 Gradio demo (Results / Compare / Live / Cascade / Advisor), see DEMO.md
    results/predictions/ every model's outputs in the contract format
    tests/               unit tests (pytest -q)
    demo.py              stand-alone entry point (browser demo, --summary, --text)
    report/              final report PDF, figures and the scripts that build them
    presentation/        slides (placeholder until the final deck is added)

## Demo

    bash setup_demo.sh                     # creates .venv and installs the demo requirements
    .venv/bin/python demo.py               # interactive demo in the browser
    .venv/bin/python demo.py --summary     # results table in the terminal
    .venv/bin/python demo.py --text "Naloxone reversed the clonidine-induced hypotension."

Full instructions (Windows, local LLMs, bundled models): [DEMO.md](DEMO.md).

Static web copy (no install): [docs/index.html](docs/index.html), served by GitHub Pages from the
`docs/` folder on `main`. It has the same five tabs, computed from the saved predictions; the Live
tab shows recorded runs. Rebuild it with `python scripts/build_static_demo.py` (add `--record-live`
to re-record the Live examples with Ollama).
Final report: [report/Team115_FinalReport.pdf](report/Team115_FinalReport.pdf) (rebuild with
`python report/make_assets.py && python report/build_report.py`). Build the course submission
`Team115.FinalProject.zip` with `python scripts/make_submission_zip.py`.

## Setup

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env        # then add your own keys to .env
    pytest -q                   # unit tests
    python -m src.data          # download data + write learning-curve subsets

In Colab: set the runtime to GPU (T4), clone the repo, run pip install -r requirements.txt,
and store keys in Colab Secrets, never in the notebook.

## LLM experiments (free models)

We prompt free LLMs instead of a paid API: open models running locally through
[Ollama](https://ollama.com), and hosted models on the Groq and Gemini free tiers.

    pip install -r requirements-llm.txt
    # local: install the Ollama app, then
    ollama pull qwen2.5:7b
    python scripts/run_llm.py --backend ollama --model qwen2.5:7b --variant zs --limit 500
    # hosted: put GROQ_API_KEY / GEMINI_API_KEY in .env, then e.g.
    python scripts/run_llm.py --backend groq --model openai/gpt-oss-120b --variant fsrand --k 5 --seed 13 --limit 500

Variants: zs (zero-shot), guide (with annotation guidelines), fsrand (k random training examples).
Runs resume automatically after an interruption (cache in data/llm_cache/). Each run writes
results/predictions/{model_id}__bc5cdr__{split}.jsonl (+ .meta.json) and results/metrics/.
cost_usd is the list-price equivalent: pass --price-in/--price-out (USD per 1M tokens) from the
provider's pricing page; actual spend on free tiers is $0. Exact token counts are always recorded.

Free-tier Groq runs use --batch-size 20 --tpm 7000 (see scripts/run_llm.py --help). Multi-day test
runs: list them in scripts/groq_test_plan.txt and start the hourly resume loop

    nohup caffeinate -i bash scripts/groq_job_loop.sh > data/logs/groq_loop.out 2>&1 &

Findings and an auto-generated results table: docs/LLM_FINDINGS.md
(refresh with python scripts/summarize_llm_runs.py).
