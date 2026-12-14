"""Unit tests for the LLM side: prompts, few-shot selection, LLMModel and run_llm helpers.

A FakeBackend stands in for Ollama / Groq / Gemini, so no client library, API key or
network is needed (CI installs only pytest). Run: pytest -q
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from src.prompts import build_prompt, gold_entities, GUIDELINES  # noqa: E402
from src.retrieval import RandomSelector                         # noqa: E402
from src.models.llm import (LLMModel, with_retries, make_backend, split_batch_output,  # noqa: E402
                            TokenPacer, RequestCapReached, BATCH_INVALID, BATCH_MISSING, drop_nested)
from src.prompts import build_batch_prompt                       # noqa: E402
from src.evaluate import parse_llm_output                        # noqa: E402
from src.schema import validate_prediction                       # noqa: E402
import run_llm                                                   # noqa: E402

TOKENS = "Naloxone reverses the antihypertensive effect of clonidine in Parkinson ' s disease .".split()
TAGS = ["B-Chemical", "O", "O", "O", "O", "O", "B-Chemical", "O",
        "B-Disease", "I-Disease", "I-Disease", "I-Disease", "O"]
SENT = {"id": "bc5cdr-train-0", "tokens": TOKENS, "tags": TAGS}
TRAIN = [{"id": f"t{i}", "tokens": ["aspirin", "."], "tags": ["B-Chemical", "O"]} for i in range(20)]


class FakeBackend:
    """Returns canned replies in order and records every prompt it was sent."""

    needs_api_key = False

    def __init__(self, replies, n_in=100, n_out=20):
        self.replies, self.calls, self.n_in, self.n_out = list(replies), [], n_in, n_out

    def generate(self, system, messages, schema=None):
        self.calls.append((system, messages))
        return self.replies.pop(0), self.n_in, self.n_out


# ---------- prompts ----------

def test_zero_shot_prompt_is_one_user_turn():
    system, messages = build_prompt(TOKENS, "zs")
    assert "JSON" in system and GUIDELINES not in system
    assert messages == [{"role": "user", "content": " ".join(TOKENS)}]


def test_guide_prompt_adds_guidelines():
    system, _ = build_prompt(TOKENS, "guide")
    assert GUIDELINES in system


def test_few_shot_examples_become_earlier_turns():
    _, messages = build_prompt(["x"], "fsrand", examples=[SENT])
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert json.loads(messages[1]["content"])["entities"] == gold_entities(SENT)


def test_few_shot_without_examples_and_unknown_variant_rejected():
    with pytest.raises(ValueError):
        build_prompt(TOKENS, "fsrand")
    with pytest.raises(ValueError):
        build_prompt(TOKENS, "magic")


def test_gold_entities_in_order_without_duplicates():
    sent = {"tokens": "aspirin and aspirin cause seizures".split(),
            "tags": ["B-Chemical", "O", "B-Chemical", "O", "B-Disease"]}
    assert gold_entities(sent) == [{"text": "aspirin", "type": "Chemical"},
                                   {"text": "seizures", "type": "Disease"}]


# ---------- few-shot selection ----------

def test_random_selector_is_fixed_and_seeded():
    a, b, c = RandomSelector(TRAIN, 5, 13), RandomSelector(TRAIN, 5, 13), RandomSelector(TRAIN, 5, 42)
    assert a.select(["x"]) == a.select(["y"]) == b.select(["z"])
    assert a.describe()["example_ids"] != c.describe()["example_ids"]
    with pytest.raises(ValueError):
        RandomSelector(TRAIN, 50, 13)


# ---------- LLMModel ----------

def test_llm_model_grounds_entities_and_prices_tokens():
    reply = json.dumps({"entities": [{"text": "naloxone", "type": "Chemical"},
                                     {"text": "Parkinson's disease", "type": "Disease"}]})
    model = LLMModel(FakeBackend([reply], n_in=1000, n_out=100), "fake-zs", price_in=1.0, price_out=2.0)
    pred = model.predict([{"id": "s1", "tokens": TOKENS}])[0]
    assert pred.spans == [["Chemical", 0, 1], ["Disease", 8, 12]]
    assert pred.sentence_confidence is None and pred.raw_output == reply
    assert pred.cost_usd == pytest.approx((1000 * 1.0 + 100 * 2.0) / 1e6)
    assert (model.tokens_in, model.tokens_out) == (1000, 100)
    validate_prediction(pred, n_tokens=len(TOKENS))


def test_invalid_output_gives_no_spans_but_keeps_raw():
    model = LLMModel(FakeBackend(["Sure! Here are the entities: naloxone"]), "fake-zs")
    pred = model.predict([{"id": "s1", "tokens": TOKENS}])[0]
    assert pred.spans == [] and pred.raw_output.startswith("Sure")
    assert pred.cost_usd == 0.0   # no prices given


def test_few_shot_model_sends_selected_examples():
    backend = FakeBackend(['{"entities": []}'])
    model = LLMModel(backend, "fake-fsrand", variant="fsrand", selector=RandomSelector(TRAIN, 3, 13))
    model.predict([{"id": "s1", "tokens": TOKENS}])
    assert len(backend.calls[0][1]) == 3 * 2 + 1


def test_with_retries_recovers_then_gives_up():
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("429 rate limited")
        return "ok"

    assert with_retries(flaky, retries=5, sleep=lambda s: None) == "ok"

    def always_fails():
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        with_retries(always_fails, retries=2, sleep=lambda s: None)


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        make_backend("openai", "gpt")


# ---------- run_llm helpers ----------

def test_default_model_id_follows_contract():
    assert run_llm.default_model_id("qwen2.5:7b", "zs") == "qwen25-7b-zs"
    assert run_llm.default_model_id("openai/gpt-oss-120b", "fsrand", 5, 13) == \
        "openai-gpt-oss-120b-fsrand-k5-s13"
    assert run_llm.default_model_id("openai/gpt-oss-120b", "zs", batch_size=10, reasoning_effort="low") == \
        "openai-gpt-oss-120b-zs-b10-rlow"
    assert "__" not in run_llm.default_model_id("a__b", "guide")


def test_sample_is_fixed_and_in_corpus_order():
    sents = [{"id": str(i)} for i in range(100)]
    a = run_llm.sample_sentences(sents, 10, sample_seed=0)
    assert a == run_llm.sample_sentences(sents, 10, sample_seed=0)
    assert [int(s["id"]) for s in a] == sorted(int(s["id"]) for s in a)
    assert run_llm.sample_sentences(sents, None) == sents


def test_run_resumes_from_cache(tmp_path):
    sents = [{"id": f"s{i}", "tokens": TOKENS} for i in range(3)]
    cache = tmp_path / "cache.jsonl"
    first = LLMModel(FakeBackend(['{"entities": []}'] * 2), "fake-zs")
    run_llm.run(first, sents[:2], cache)
    second_backend = FakeBackend(['{"entities": [{"text": "clonidine", "type": "Chemical"}]}'])
    records = run_llm.run(LLMModel(second_backend, "fake-zs"), sents, cache)
    assert len(second_backend.calls) == 1             # only the unfinished sentence was sent
    assert [r["id"] for r in records] == ["s0", "s1", "s2"]
    assert records[2]["spans"] == [["Chemical", 6, 7]]


# ---------- batching ----------

SENTS3 = [{"id": "a", "tokens": "Aspirin causes seizures .".split()},
          {"id": "b", "tokens": "No entities here .".split()},
          {"id": "c", "tokens": "Clonidine lowers hypertension .".split()}]


class FakeError(Exception):
    """Mimics a client library HTTP error."""

    def __init__(self, status, retry_after=None):
        super().__init__(f"HTTP {status}")
        self.status_code = status
        self.response = type("R", (), {"headers": {"retry-after": retry_after} if retry_after else {}})()


def test_batch_prompt_numbers_sentences_and_shows_examples_as_one_batch():
    system, messages = build_batch_prompt([s["tokens"] for s in SENTS3], "fsrand", examples=[SENT, SENT])
    assert '"results"' in system
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[-1]["content"].splitlines() == ["1. Aspirin causes seizures .", "2. No entities here .",
                                                    "3. Clonidine lowers hypertension ."]
    assert [r["id"] for r in json.loads(messages[1]["content"])["results"]] == [1, 2]
    with pytest.raises(ValueError):
        build_batch_prompt([["x"]], "fsret", examples=[SENT])


def test_split_batch_output_matches_by_id_not_position():
    raw = json.dumps({"results": [{"id": 3, "entities": [{"text": "Clonidine", "type": "Chemical"}]},
                                  {"id": 1, "entities": []}]})          # out of order, id 2 missing
    out = split_batch_output(raw, 3)
    assert parse_llm_output(out[0]) == []
    assert out[1].startswith(BATCH_MISSING) and parse_llm_output(out[1]) is None
    assert parse_llm_output(out[2]) == [{"text": "Clonidine", "type": "Chemical"}]


def test_split_batch_output_invalid_and_duplicate_ids():
    assert all(o.startswith(BATCH_INVALID) for o in split_batch_output("not json", 2))
    # a reply in the single-sentence format must not be spread over the batch
    assert all(o.startswith(BATCH_INVALID) for o in split_batch_output('{"entities": []}', 2))
    dup = json.dumps({"results": [{"id": 1, "entities": []}, {"id": 1, "entities": []},
                                  {"id": "2", "entities": []}]})
    out = split_batch_output(dup, 2)
    assert out[0].startswith(BATCH_MISSING) and parse_llm_output(out[1]) == []


def test_batched_model_splits_cost_latency_and_spans():
    reply = json.dumps({"results": [
        {"id": 1, "entities": [{"text": "Aspirin", "type": "Chemical"}, {"text": "seizures", "type": "Disease"}]},
        {"id": 2, "entities": []},
        {"id": 3, "entities": [{"text": "hypertension", "type": "Disease"}]}]})
    backend = FakeBackend([reply], n_in=600, n_out=300)
    model = LLMModel(backend, "fake-zs-b3", price_in=1.0, price_out=2.0, batch_size=3)
    preds = model.predict(SENTS3)
    assert len(backend.calls) == 1 and model.n_requests == 1
    assert [p.id for p in preds] == ["a", "b", "c"]
    assert preds[0].spans == [["Chemical", 0, 1], ["Disease", 2, 3]]
    assert preds[1].spans == [] and preds[2].spans == [["Disease", 2, 3]]
    assert sum(p.cost_usd for p in preds) == pytest.approx((600 * 1.0 + 300 * 2.0) / 1e6)
    assert model.last_batch_tokens == (200, 100)
    for p, s in zip(preds, SENTS3):
        validate_prediction(p, n_tokens=len(s["tokens"]))


def test_batched_model_last_partial_batch():
    replies = [json.dumps({"results": [{"id": 1, "entities": []}, {"id": 2, "entities": []}]}),
               json.dumps({"results": [{"id": 1, "entities": []}]})]
    backend = FakeBackend(replies)
    preds = LLMModel(backend, "fake", batch_size=2).predict(SENTS3)
    assert len(backend.calls) == 2 and len(preds) == 3


def test_run_resumes_batches_with_fixed_grouping(tmp_path):
    sents = [{"id": f"s{i}", "tokens": TOKENS} for i in range(5)]
    ok2 = json.dumps({"results": [{"id": 1, "entities": []}, {"id": 2, "entities": []}]})
    cache = tmp_path / "cache.jsonl"
    run_llm.run(LLMModel(FakeBackend([ok2]), "fake", batch_size=2), sents[:2], cache)   # batch 1 done
    backend = FakeBackend([ok2, json.dumps({"results": [{"id": 1, "entities": []}]})])
    records = run_llm.run(LLMModel(backend, "fake", batch_size=2), sents, cache)
    assert len(backend.calls) == 2                       # batches [s2,s3] and [s4] only
    assert "1. " + " ".join(TOKENS) in backend.calls[0][1][-1]["content"]
    assert [r["id"] for r in records] == [f"s{i}" for i in range(5)]


def test_retries_skip_client_errors_and_detect_daily_cap():
    calls = []

    def bad_request():
        calls.append(1)
        raise FakeError(400)

    with pytest.raises(FakeError):
        with_retries(bad_request, sleep=lambda s: None)
    assert len(calls) == 1                               # not retried

    def daily_cap():
        raise FakeError(429, retry_after="3600")

    with pytest.raises(RequestCapReached):
        with_retries(daily_cap, sleep=lambda s: None)

    waits, n = [], []

    def minute_limit():
        n.append(1)
        if len(n) < 3:
            raise FakeError(429, retry_after="7")
        return "ok"

    assert with_retries(minute_limit, sleep=waits.append) == "ok"
    assert waits == [7.0, 7.0]                           # honours Retry-After when longer than backoff


def test_token_pacer_waits_for_the_window():
    now = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    pacer = TokenPacer(tpm=1000, clock=lambda: now[0], sleep=sleep)
    pacer.wait(600); pacer.record(600)
    now[0] = 10.0
    pacer.wait(600)                                      # 600 + 600 > 1000: wait until t=60
    assert now[0] == pytest.approx(60.0)
    pacer.record(600)
    TokenPacer(None).wait(10 ** 9)                       # pacing off: never waits


def test_check_config_refuses_mixed_settings(tmp_path):
    path = tmp_path / "x.config.json"
    run_llm.check_config(path, {"batch_size": 10})
    run_llm.check_config(path, {"batch_size": 10})       # same settings: fine
    with pytest.raises(SystemExit):
        run_llm.check_config(path, {"batch_size": 5})


# ---------- reviewer fixes ----------

def test_ids_outside_range_invalidate_the_batch():
    zero_based = json.dumps({"results": [{"id": 0, "entities": []}, {"id": 1, "entities": []}]})
    assert all(o.startswith(BATCH_INVALID) for o in split_batch_output(zero_based, 2))
    huge = '{"results": [{"id": 1e999, "entities": []}, {"id": 2, "entities": []}]}'
    out = split_batch_output(huge, 2)                     # infinite id is skipped, not a crash
    assert out[0].startswith(BATCH_MISSING) and parse_llm_output(out[1]) == []


def test_drop_nested_keeps_standalone_mentions():
    toks = "pulmonary hypertension and hypertension".split()
    model = LLMModel(FakeBackend([json.dumps({"entities": [
        {"text": "pulmonary hypertension", "type": "Disease"}, {"text": "hypertension", "type": "Disease"}]})]),
        "fake")
    pred = model.predict([{"id": "x", "tokens": toks}])[0]
    assert pred.spans == [["Disease", 0, 2], ["Disease", 3, 4]]
    assert drop_nested({("Disease", 0, 2), ("Chemical", 0, 2)}) == {("Disease", 0, 2), ("Chemical", 0, 2)}


def test_daily_cap_message_stops_cleanly():
    class Cap(FakeError):
        def __str__(self):
            return "Rate limit reached on tokens per day (TPD): Limit 200000"

    def capped():
        raise Cap(429, retry_after="30")

    with pytest.raises(RequestCapReached):
        with_retries(capped, sleep=lambda s: None)


def test_413_is_not_retried():
    calls = []

    def too_large():
        calls.append(1)
        raise FakeError(413)

    with pytest.raises(FakeError):
        with_retries(too_large, sleep=lambda s: None)
    assert len(calls) == 1


def test_load_cache_survives_a_half_written_line(tmp_path):
    cache = tmp_path / "c.jsonl"
    cache.write_text('{"id": "a", "spans": []}\n{"id": "b", "spa')
    assert list(run_llm.load_cache(cache)) == ["a"]
    assert cache.read_text() == '{"id": "a", "spans": []}\n'   # truncated so appends stay clean


class FailingBackend(FakeBackend):
    """Raises the given HTTP status on the listed call numbers (0-based)."""

    def __init__(self, replies, fail_on, status):
        super().__init__(replies)
        self.fail_on, self.status, self.n = set(fail_on), status, 0

    def generate(self, system, messages, schema=None):
        i, self.n = self.n, self.n + 1
        if i in self.fail_on:
            raise FakeError(self.status)
        return super().generate(system, messages, schema)


def test_permanent_request_failure_is_recorded_and_run_continues(tmp_path):
    sents = [{"id": f"s{i}", "tokens": TOKENS} for i in range(3)]
    backend = FailingBackend(['{"entities": []}'] * 2, fail_on=[1], status=400)
    records = run_llm.run(LLMModel(backend, "fake"), sents, tmp_path / "c.jsonl")
    assert [r["raw_output"].startswith("REQUEST_FAILED") for r in records] == [False, True, False]


def test_bad_key_stops_the_run(tmp_path):
    sents = [{"id": f"s{i}", "tokens": TOKENS} for i in range(2)]
    with pytest.raises(FakeError):
        run_llm.run(LLMModel(FailingBackend([], fail_on=[0], status=401), "fake"), sents, tmp_path / "c.jsonl")


def test_metrics_use_exact_request_totals_and_stored_spans(tmp_path):
    sents = [{"id": f"s{i}", "tokens": TOKENS, "tags": TAGS} for i in range(3)]
    reply2 = json.dumps({"results": [{"id": 1, "entities": [{"text": "Naloxone", "type": "Chemical"}]},
                                     {"id": 2, "entities": []}]})
    reply1 = json.dumps({"results": [{"id": 1, "entities": []}]})
    model = LLMModel(FakeBackend([reply2, reply1], n_in=301, n_out=7), "fake", batch_size=2,
                     price_in=1.0, price_out=1.0)
    records = run_llm.run(model, sents, tmp_path / "c.jsonl", tmp_path / "raw.jsonl")
    fields = run_llm.Prediction.__dataclass_fields__
    preds = [run_llm.Prediction(**{k: v for k, v in r.items() if k in fields}) for r in records]
    m = run_llm.compute_metrics(sents, preds, records, 2)
    assert (m["n_requests"], m["tokens_in"], m["tokens_out"]) == (2, 602, 14)   # exact ints
    assert m["total_cost_usd"] == pytest.approx(616 / 1e6)
    assert m["strict"]["Chemical"]["recall"] == pytest.approx(1 / 6, abs=1e-4)          # 1 of 6 gold chemicals
    assert len((tmp_path / "raw.jsonl").read_text().splitlines()) == 2


def test_recover_tool_call_unwraps_only_the_exact_wrapper():
    from src.models.llm import recover_tool_call
    wrapped = '{"name": "ner_result", "arguments": {"results": [{"id": 1, "entities": []}]}}'
    assert json.loads(recover_tool_call(wrapped)) == {"results": [{"id": 1, "entities": []}]}
    assert recover_tool_call('{"results": []}') is None
    assert recover_tool_call('{"name": "x", "arguments": "not an object"}') is None
    assert recover_tool_call("garbage") is None
