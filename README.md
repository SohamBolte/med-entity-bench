# med-entity-bench

**Should you prompt an LLM or fine-tune a small model to pull drugs and diseases out of medical text?**

med-entity-bench answers that with numbers. It runs prompted LLMs (local and hosted) and fine-tuned
BERT models on the same biomedical named-entity recognition benchmark (BC5CDR), scores them with one
shared scorer, and compares accuracy, speed and cost. It also ships a cascade that combines the two,
and an interactive app to explore every prediction.

```
"Naloxone reversed the hypotension caused by clonidine."
 ^^^^^^^^ Chemical  ^^^^^^^^^^^ Disease    ^^^^^^^^^ Chemical
```

## Key findings

| Approach | Strict F1 | Time / sentence | Labelled data needed |
|---|---|---|---|
| PubMedBERT, fine-tuned on all 5,228 training sentences | **0.900** | ~5 ms | 5,228 sentences |
| PubMedBERT, fine-tuned on 500 sentences | 0.853 | ~5 ms | 500 |
| PubMedBERT, fine-tuned on 100 sentences | 0.786 | ~5 ms | 100 |
| Best prompted LLM (Qwen3.8 27B, zero-shot)\* | 0.795 | ~0.2 s | none |
| Llama 3.1 8B, zero-shot, on a laptop | 0.756 | ~3 s | none |
| Gemma 3 12B, zero-shot, on a laptop | 0.753 | ~8 s | none |
| Cascade: PubMedBERT-100 + Llama, 18% of sentences sent to the LLM | **0.792** | ~0.8 s | 100 |

Full test set of 5,865 sentences unless marked. \*Scored on the first 2,640 test sentences shared
by every model (the hosted runs were rate-limited).

- **With no labelled data, prompting works:** open LLMs reach about 0.76 to 0.80 strict F1 out of the box.
- **A few hundred labels beat it:** PubMedBERT trained on 100 sentences beats every local LLM, and
  about 500 sentences beat the best hosted one, while running about a thousand times faster.
- **LLM errors are mostly boundaries, not hallucinations:** under 2% of LLM entities are not in the
  text, and partial-match F1 is about 8 points above strict F1 ("scleroderma" vs "scleroderma renal crisis").
- **Chemicals are easy, diseases are hard:** Llama scores 0.82 on chemicals but 0.68 on diseases.
- **Bigger is not automatically better:** gpt-oss 120B scored below Llama 3.1 8B.
- **Domain pre-training matters:** PubMedBERT beats general BERT-base by 4 to 11 points at every data size.
- **A cascade helps when the two are close:** routing the encoder's least-confident sentences to an LLM
  beats both models on their own (0.792 vs 0.773 and 0.756).

The technical write-up, with tables, error analysis and references, is in
[report/med-entity-bench-report.pdf](report/med-entity-bench-report.pdf).

## Try it

```bash
bash setup_demo.sh                     # creates .venv and installs the app's requirements
.venv/bin/python demo.py               # opens the app in your browser
.venv/bin/python demo.py --summary     # results table in the terminal
.venv/bin/python demo.py --text "Naloxone reversed the clonidine-induced hypotension."
```

The app has five tabs:

| Tab | What it does |
|---|---|
| **Results** | Every model's scores, an accuracy-vs-speed chart and the labelled-data learning curve |
| **Compare** | Any test sentence with every model's entities side by side, mistakes marked |
| **Live** | Type any text and tag it with the LLMs installed on your machine |
| **Cascade** | Pick an encoder, an LLM and a confidence threshold; F1, speed and cost update instantly |
| **Advisor** | Enter your labelled data, volume, latency and budget; get a recommendation from the measured results |

Everything except Live reads saved predictions, so it works offline with no models installed.
For Live, install [Ollama](https://ollama.com) and run `ollama pull llama3.1:8b`.
More detail, including Windows: [DEMO.md](DEMO.md).

A browser-only version of the app (no install, Live shows recorded runs) lives in
[docs/index.html](docs/index.html) and can be served with GitHub Pages from the `docs/` folder.

## How it works

1. **Data:** BC5CDR (PubMed abstracts with expert-marked chemicals and diseases): 5,228 training,
   5,330 validation and 5,865 test sentences.
2. **Fine-tuned encoders:** PubMedBERT and BERT-base trained on 50, 100, 500, 1000 and all training
   sentences, three seeds each ([scripts/train_encoder.py](scripts/train_encoder.py)).
3. **Prompted LLMs:** five free models with no training: Qwen 2.5 7B, Llama 3.1 8B and Gemma 3 12B
   locally through Ollama, and Qwen3.8 27B and gpt-oss 120B on Groq
   ([scripts/run_llm.py](scripts/run_llm.py)). Prompts ask for JSON with exact entity text; decoding
   is greedy (temperature 0) and schema-constrained. Zero-shot and 5-shot prompts were compared on 500
   validation sentences, and each model's better style was run once on the test set.
4. **One scorer for everything:** LLM text is mapped back to token spans; entities that do not occur
   in the sentence are counted as ungrounded. All models get strict and partial micro P/R/F1, per-type
   F1, latency and list-price cost ([src/evaluate.py](src/evaluate.py)).
5. **Cascade:** the encoder tags every sentence; if its least-confident word is below a threshold,
   the LLM's answer is used for that sentence instead ([src/cascade.py](src/cascade.py)).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your own API keys here; .env is never committed
pytest -q                   # unit tests
python -m src.data          # download BC5CDR and NCBI-disease, write the learning-curve subsets
```

Fine-tune an encoder (a GPU such as a Colab T4 is recommended):

```bash
python scripts/train_encoder.py --model pubmedbert --sizes 50 100 500 1000 full
```

Prompt an LLM:

```bash
pip install -r requirements-llm.txt
ollama pull llama3.1:8b
python scripts/run_llm.py --backend ollama --model llama3.1:8b --variant zs
# hosted, with GROQ_API_KEY in .env:
python scripts/run_llm.py --backend groq --model openai/gpt-oss-120b --variant fsrand --k 5 --seed 13 \
    --batch-size 20 --tpm 7000
```

Prompt variants: `zs` (zero-shot), `guide` (with annotation guidelines), `fsrand` (k random training
examples). Runs resume automatically after an interruption (cache in `data/llm_cache/`), so free-tier
rate limits only pause them; `scripts/groq_job_loop.sh` retries every hour. Each run writes
`results/predictions/{model_id}__bc5cdr__{split}.jsonl` plus metadata and metrics. Costs are computed
at the provider's list prices from exact token counts. A running log of LLM results is in
[docs/LLM_FINDINGS.md](docs/LLM_FINDINGS.md).

Rebuild the write-up and the web version from the saved predictions:

```bash
python report/make_assets.py && python report/build_report.py
python scripts/build_static_demo.py
```

## Repository layout

```
src/            data loading, prompts, LLM backends, scorer, cascade, prediction format
scripts/        training, LLM runs, partial exports, web build
app/            the interactive app (Gradio)
demo.py         one entry point for the app and the command-line modes
results/        every model's predictions and metrics
tests/          unit tests (pytest -q)
report/         technical write-up (PDF) and the scripts that build its tables and figures
docs/           web version of the app, prediction format spec, LLM findings log
```

## Limitations

- The hosted LLM runs cover part of the test set; comparisons use the sentences every model completed.
- The cascade threshold shown was chosen on test results, so the cascade score is a best case.
- Speeds depend on hardware: encoders on a Colab GPU, local LLMs on an M2 MacBook Air, hosted LLMs on Groq.
- One dataset and two entity types; few-shot examples were random rather than retrieved.

## Authors

[Soham](https://github.com/SohamBolte): LLM experiments, scoring, cascade, app and write-up.
[Tanish Bhilare](https://github.com/Tashbhilare): encoder fine-tuning and learning-curve experiments.
