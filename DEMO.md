# Running the demo

The demo is a local web app (Gradio). It opens in your browser at http://127.0.0.1:7860.

| Tab | What it shows | Needs |
|---|---|---|
| Results | Every model on the same test sentences: accuracy vs speed vs cost, and how much labelled data a fine-tuned model needs to beat prompting | nothing extra |
| Compare | One test sentence, every model's entities side by side, mistakes marked against the answer key | nothing extra |
| Cascade | Encoder answers first, unsure sentences go to an LLM; slide the threshold | nothing extra |
| Advisor | Your labelled data, volume, speed limit and budget -> which approach to use | nothing extra |
| Live | Type any text and run the models on it | Ollama (local LLMs), optional |

Results, Compare, Cascade and Advisor read the saved predictions in `results/predictions/`, so they
work offline with no models installed.

## 1. Setup (once, ~2 minutes)

You need **Python 3.10 or newer**.

**macOS / Linux**

```bash
git clone https://github.com/SohamBolte/med-entity-bench.git
cd med-entity-bench
bash setup_demo.sh
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/SohamBolte/med-entity-bench.git
cd med-entity-bench
py -3 -m venv .venv
.venv\Scripts\pip install -r requirements-demo.txt
# only if data\bc5cdr\test.jsonl is missing:
.venv\Scripts\python -m src.data
```

## 2. Start the demo

```bash
.venv/bin/python demo.py           # Windows: .venv\Scripts\python demo.py
```

Your browser opens the app. Stop it with Ctrl+C in the terminal.

## 3. Optional: run the local LLMs live (Live tab)

1. Install Ollama from https://ollama.com/download and open it.
2. Pull the models used in the project (4.7 GB, 4.9 GB and 8.2 GB). If you only want one,
   `llama3.1:8b` is the best local model in our results (test F1 0.756, ~3 s per sentence):

   ```bash
   ollama pull qwen2.5:7b
   ollama pull llama3.1:8b
   ollama pull gemma3:12b
   ```

3. In the app's Live tab, click **Refresh available models**.

A 16 GB machine runs one model at a time comfortably; the first call to each model takes a few
seconds while it loads.

### Using the bundled models (if this folder has `ollama_models/`)

If you have a copy of the Ollama model folder, nothing has to be downloaded. Quit the Ollama app, then
start Ollama pointed at the bundled folder and leave that terminal open:

```bash
OLLAMA_MODELS="$PWD/ollama_models" ollama serve
# Windows (PowerShell): $env:OLLAMA_MODELS="$PWD\ollama_models"; ollama serve
```

Then start the demo in a second terminal (step 2).

### Hosted models (optional)

The two hosted models ran on Groq's API. To run them live, copy `.env.example` to `.env` and set
`GROQ_API_KEY` (free key at https://console.groq.com). Without a key, their saved results are still shown.

### Fine-tuned encoder live (optional)

If a `checkpoints/` folder with a saved PubMedBERT model is present:

```bash
.venv/bin/pip install -r requirements-demo-encoder.txt
```

## Notes on the numbers

- All scores are strict entity-level micro F1 on the BC5CDR test set, from the shared scorer
  `src/evaluate.py`.
- The two hosted-LLM runs used Groq's free tier, which allows 200K tokens per model per day, so they
  did not finish all 5,865 test sentences. The Results tab therefore scores **every model on the same
  first N test sentences** (corpus order) by default; "Each run's own coverage" shows the rest.
- Times are per sentence and come from different hardware: encoders on a Colab GPU, local LLMs on an
  Apple M2 laptop (16 GB), Groq in batches of 20 sentences per request.
- API cost uses Groq's published prices per 1M tokens (gpt-oss-120b $0.33 in / $0.71 out,
  Qwen3.8-27B $0.80 / $4.00) applied to the tokens each run actually used.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python3: command not found` / version too old | Install Python 3.10+ from https://www.python.org/downloads/ |
| Port 7860 in use | `PORT=7870 .venv/bin/python demo.py` |
| Live tab: "Ollama is not running" | Open the Ollama app (or `ollama serve`), then **Refresh available models** |
| Live tab: a model is slow the first time | It is loading into memory; later calls are fast |
