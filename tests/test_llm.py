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
from src.models.llm import LLMModel, with_retries, make_backend   # noqa: E402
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

    def generate(self, system, messages):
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
    assert run_llm.default_model_id("llama-3.3-70b-versatile", "fsrand", 5, 13) == \
        "llama-33-70b-versatile-fsrand-k5-s13"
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
