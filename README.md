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
    app/                 Gradio app (Compare / Cascade / Advisor)
    results/predictions/ every model's outputs in the contract format
    tests/               unit tests (pytest -q)

## Setup

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env        # then add your own keys to .env
    pytest -q                   # unit tests
    python -m src.data          # download data + write learning-curve subsets

In Colab: set the runtime to GPU (T4), clone the repo, run pip install -r requirements.txt,
and store keys in Colab Secrets, never in the notebook.
