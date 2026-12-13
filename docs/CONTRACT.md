# Team Contract: Group 115

Both halves of the project (encoder side, LLM side) produce predictions in ONE format.
The evaluator, the cascade and the app only read that format. Follow this document and
your code plugs into everyone else's without waiting on each other.

## 1. Ownership

| Area | Owner | Files |
|---|---|---|
| Shared core (frozen) | Both | src/config.py, src/data.py, src/evaluate.py, src/schema.py, src/models/base.py |
| Encoders, GLiNER, distillation, analysis | [Teammate] | src/models/encoder.py, src/models/gliner_model.py, src/analysis.py, scripts/train_encoder.py, scripts/run_gliner.py |
| LLM, retrieval, cascade, app | Tanish | src/models/claude.py, src/prompts.py, src/retrieval.py, src/cascade.py, scripts/run_llm.py, app/, demo.py |

Changes to shared files need a PR approved by the other person.

## 2. Data rules

- Sentence ids come from src/data.py (e.g. bc5cdr-test-17). Never renumber them.
- Training subsets: only data/subsets/train_{n}_seed{s}.jsonl. Seeds: 13, 42, 87.
- Tune everything (prompts, thresholds, hyperparameters) on **validation**.
  Run on **test** only for final numbers, once per final configuration.
- Few-shot examples for Claude come from the **training** split only.

## 3. Prediction format (src/schema.py)

One file per run: results/predictions/{model_id}__{dataset}__{split}.jsonl
plus {model_id}__{dataset}__{split}.meta.json

Each line:

    {"id": "bc5cdr-test-17", "spans": [["Chemical", 0, 1], ["Disease", 8, 12]],
     "sentence_confidence": 0.93, "latency_ms": 41.2, "cost_usd": 0.0, "raw_output": null}

- spans: token offsets, end exclusive, types Chemical or Disease only.
- sentence_confidence: encoders give min over tokens of the top softmax probability; LLMs give null.
- cost_usd: API cost for that sentence; 0.0 for local models.
- raw_output: Claude's unparsed reply (needed for invalid-output and hallucination rates).
- Always write files with write_predictions(): it validates before saving.

## 4. Model id naming

Format: {model}-{setting}-s{seed}, lowercase, hyphens, never a double underscore.

| Run | model_id |
|---|---|
| PubMedBERT, 500 sentences, seed 13 | pubmedbert-n500-s13 |
| BERT-base, full train, seed 42 | bertbase-nfull-s42 |
| GLiNER-BioMed zero-shot | glinerbiomed-zs |
| Claude zero-shot | claude-zs |
| Claude few-shot, 5 retrieved examples | claude-fsret-k5 |
| Claude few-shot, 5 random examples, seed 13 | claude-fsrand-k5-s13 |
| Claude with annotation guidelines | claude-guide |
| PubMedBERT trained on Claude labels | pubmedbert-distill-s13 |
| Cascade at threshold 0.90 | cascade-t090 |

Record the exact Claude model version and per-token prices in RunMeta.settings.

## 5. Model interface (src/models/base.py)

Every model wrapper subclasses NERModel and implements _predict_one(tokens)
returning (spans, sentence_confidence, cost_usd, raw_output).
Until real models exist, use DictionaryStub so the app and cascade run end to end.

## 6. Git workflow

- Branch per task: tanish/claude-zeroshot, <teammate>/pubmedbert-train.
- Open a PR into main; the other person reviews. Tests must pass (pytest -q).
- Never commit data, checkpoints or API keys. Keys go in .env (local) or Colab Secrets.
- Prediction files ARE committed (they're small and the app reads them).

## 7. Definition of done (per task)

1. Code is commented, with a docstring per function.
2. Unit test added in tests/ for any new logic.
3. Prediction files written via write_predictions() for validation (and test, when final).
4. README updated if the task adds a command to run.
