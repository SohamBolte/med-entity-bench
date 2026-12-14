"""Tests for the cascade, the app's rendering/tokenizing helpers and the partial-run export.
None of them need Gradio, a model or the BC5CDR download."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from src.cascade import cascade_curve, cascade_point, route  # noqa: E402
from src.schema import Prediction, read_predictions          # noqa: E402
from app.render import highlight_html                       # noqa: E402
from app import live                                        # noqa: E402
import export_partial                                       # noqa: E402

SENTS = [
    {"id": "s-0", "tokens": ["Aspirin", "caused", "nausea"], "tags": ["B-Chemical", "O", "B-Disease"]},
    {"id": "s-1", "tokens": ["Lithium", "toxicity"], "tags": ["B-Chemical", "B-Disease"]},
]
ENC = {"s-0": Prediction("s-0", [["Chemical", 0, 1], ["Disease", 2, 3]], 0.99, 5.0, 0.0),
       "s-1": Prediction("s-1", [["Chemical", 0, 1]], 0.40, 5.0, 0.0)}           # misses toxicity
LLM = {"s-0": Prediction("s-0", [["Chemical", 0, 1]], None, 100.0, 0.001),       # misses nausea
       "s-1": Prediction("s-1", [["Chemical", 0, 1], ["Disease", 1, 2]], None, 100.0, 0.001)}


def test_route_sends_only_unsure_sentences():
    spans, sent = route(ENC, LLM, 0.5, ["s-0", "s-1"])
    assert sent == ["s-1"]
    assert spans[1] == {("Chemical", 0, 1), ("Disease", 1, 2)}


def test_cascade_beats_both_when_each_model_fails_elsewhere():
    enc_only = cascade_point(SENTS, ENC, LLM, 0.0)
    llm_only = cascade_point(SENTS, ENC, LLM, 1.01)
    best = cascade_point(SENTS, ENC, LLM, 0.5)
    assert enc_only["share_to_llm"] == 0 and llm_only["share_to_llm"] == 1
    assert best["f1"] == 1.0 > max(enc_only["f1"], llm_only["f1"])
    assert best["latency_ms"] == (5 + 5 + 100) / 2          # encoder always, LLM for one sentence
    assert abs(best["cost_usd"] - 0.0005) < 1e-12
    assert len(cascade_curve(SENTS, ENC, LLM)) == 22


def test_highlight_marks_wrong_and_missed():
    out = highlight_html(["Aspirin", "caused", "nausea"], [("Chemical", 0, 1), ("Disease", 1, 2)],
                         [("Chemical", 0, 1), ("Disease", 2, 3)])
    assert "Aspirin" in out and out.count("✗") == 1 and "Missed: <b>nausea</b>" in out
    plain = highlight_html(["a", "<b>"], [("Chemical", 1, 2)])
    assert "&lt;b&gt;" in plain and "Missed" not in plain    # escaped, no answer key -> no marks


def test_highlight_overlapping_spans_shows_longest():
    out = highlight_html(["breast", "cancer"], [("Disease", 0, 1), ("Disease", 0, 2)])
    assert "breast cancer" in out


def test_tokenize_matches_bc5cdr_style():
    toks = live.tokenize("Famotidine-associated delirium (n=6).")
    assert [t for t, _, _ in toks] == ["Famotidine", "-", "associated", "delirium", "(", "n", "=", "6", ")", "."]
    assert toks[3][1:] == (22, 30)
    ents = live.spans_to_char_entities([("Chemical", 0, 1), ("Disease", 3, 4)], toks)
    assert ents == [{"entity": "Chemical", "start": 0, "end": 10}, {"entity": "Disease", "start": 22, "end": 30}]


def _cache_record(i, batch):
    return {"id": f"t-{i}", "spans": [], "sentence_confidence": None, "latency_ms": 10.0, "cost_usd": 0.0,
            "raw_output": '{"entities": []}', "batch_index": batch, "request_tokens_in": 100,
            "request_tokens_out": 40, "request_latency_ms": 20.0, "request_note": None}


def test_export_partial_whole_requests_only(tmp_path):
    cache, pred = tmp_path / "cache", tmp_path / "pred"
    cache.mkdir()
    sentences = [{"id": f"t-{i}", "tokens": ["x"], "tags": ["O"]} for i in range(5)]
    stem = "groq-run-b2__bc5cdr__test"
    (cache / f"{stem}.config.json").write_text(json.dumps({
        "backend": "groq", "model": "m", "variant": "zs", "batch_size": 2, "reasoning_effort": None,
        "max_tokens": 10, "json_mode": "schema", "prompt_sha1": "x", "k": None, "seed": None,
        "price_in": None, "price_out": None}))
    # 3 sentences done: batch 0 complete, batch 1 half done (crash) -> export only batch 0
    (cache / f"{stem}.partial.jsonl").write_text("".join(json.dumps(_cache_record(i, i // 2)) + "\n" for i in range(3)))
    assert export_partial.export_run(stem, sentences, cache, pred) == 2
    preds, meta = read_predictions("groq-run-b2-partial", "bc5cdr", "test", pred)
    assert sorted(preds) == ["t-0", "t-1"] and meta.settings["partial"] is True
    assert (meta.settings["n_requests"], meta.settings["tokens_in"], meta.settings["tokens_out"]) == (1, 100, 40)
    (pred / f"{stem}.jsonl").write_text("")                    # run finished -> nothing to export
    assert export_partial.export_run(stem, sentences, cache, pred) is None
