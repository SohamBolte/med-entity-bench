"""Tests for the common-subset scorer (scripts/score_subset.py). No data download needed."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import score_subset  # noqa: E402

SENTS = [
    {"id": "s-0", "tokens": ["Aspirin", "caused", "nausea"], "tags": ["B-Chemical", "O", "B-Disease"]},
    {"id": "s-1", "tokens": ["No", "effect"], "tags": ["O", "O"]},
    {"id": "s-2", "tokens": ["Lithium", "toxicity"], "tags": ["B-Chemical", "B-Disease"]},
    {"id": "s-3", "tokens": ["Heparin"], "tags": ["B-Chemical"]},
]


def rec(i, spans, batch, t_in=30, t_out=10, raw='{"entities": []}'):
    return {"id": f"s-{i}", "spans": spans, "sentence_confidence": None, "latency_ms": 5.0,
            "cost_usd": 0.0, "raw_output": raw, "batch_index": batch,
            "request_tokens_in": t_in, "request_tokens_out": t_out, "request_latency_ms": 10.0,
            "request_note": None}


def test_prefix_length_stops_at_first_gap():
    records = {"s-0": {}, "s-1": {}, "s-3": {}}
    assert score_subset.prefix_length(records, SENTS) == 2
    assert score_subset.prefix_length({}, SENTS) == 0


def test_subset_metrics_scores_only_the_prefix_and_splits_tokens():
    # batch size 2: batch 0 = s-0,s-1 (perfect), batch 1 = s-2,s-3 (all wrong)
    records = {r["id"]: r for r in [
        rec(0, [["Chemical", 0, 1], ["Disease", 2, 3]], 0, 40, 20),
        rec(1, [], 0, 40, 20),
        rec(2, [], 1, 50, 10),
        rec(3, [["Disease", 0, 1]], 1, 50, 10),
    ]}
    m = score_subset.subset_metrics(SENTS[:2], records, is_llm=True)
    assert m["strict"]["micro"]["f1"] == 1.0
    assert m["n_sentences"] == 2 and m["n_requests"] == 1 and m["requests_cut_by_prefix"] == 0
    assert (m["tokens_in"], m["tokens_out"]) == (40, 20)      # whole request, not double-counted
    assert m["invalid_output_rate"] == 0.0

    full = score_subset.subset_metrics(SENTS, records, is_llm=True)
    assert full["strict"]["micro"]["f1"] < 1.0
    assert (full["tokens_in"], full["tokens_out"]) == (90, 30)

    cut = score_subset.subset_metrics(SENTS[:3], records, is_llm=True)
    assert cut["requests_cut_by_prefix"] == 1
    assert cut["tokens_in"] == 65                              # 40 + half of 50


def test_encoder_predictions_skip_llm_rates(tmp_path):
    pred_dir, cache_dir = tmp_path / "pred", tmp_path / "cache"
    pred_dir.mkdir(), cache_dir.mkdir()
    pf = pred_dir / "bert-x__bc5cdr__test.jsonl"
    pf.write_text("".join(json.dumps({"id": s["id"], "spans": [], "sentence_confidence": 0.9,
                                      "latency_ms": 1.0, "cost_usd": 0.0, "raw_output": None}) + "\n"
                          for s in SENTS))
    pf.with_suffix(".meta.json").write_text(json.dumps({"model_id": "bert-x", "family": "encoder"}))
    # an LLM with both a cache and a prediction file: the cache wins
    (pred_dir / "llm-y__bc5cdr__test.jsonl").write_text("")
    (cache_dir / "llm-y__bc5cdr__test.partial.jsonl").write_text(json.dumps(rec(0, [], 0)) + "\n{half")
    runs = score_subset.find_runs(cache_dir, pred_dir)
    assert runs["bert-x"][0] == "predictions" and runs["llm-y"][0] == "cache"

    records, is_llm = score_subset.load_records(*runs["bert-x"])
    assert not is_llm and len(records) == 4
    m = score_subset.subset_metrics(SENTS, records, is_llm)
    assert "invalid_output_rate" not in m and "tokens_in" not in m

    records, is_llm = score_subset.load_records(*runs["llm-y"])   # half-written line skipped
    assert is_llm and list(records) == ["s-0"]


def test_update_doc_adds_then_replaces_section(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("# Findings\n\ntext\n")
    score_subset.update_doc("table one", doc)
    score_subset.update_doc("table two", doc)
    text = doc.read_text()
    assert text.count(score_subset.START) == 1 and "table two" in text and "table one" not in text
    assert text.startswith("# Findings\n\ntext")
