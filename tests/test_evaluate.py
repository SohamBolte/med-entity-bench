"""Unit tests for the shared scorer (src/evaluate.py). Run: pytest -q"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluate import (bio_to_spans, spans_to_bio, parse_llm_output,
                          strings_to_spans, score, evaluate_llm, evaluate_bio)

# Example sentence in corpus tokenization, with 2 chemicals and 1 disease
TOKENS = "Naloxone reverses the antihypertensive effect of clonidine in Parkinson ' s disease .".split()
TAGS = ["B-Chemical", "O", "O", "O", "O", "O", "B-Chemical", "O",
        "B-Disease", "I-Disease", "I-Disease", "I-Disease", "O"]
SENT = {"tokens": TOKENS, "tags": TAGS}
GOLD = {("Chemical", 0, 1), ("Chemical", 6, 7), ("Disease", 8, 12)}


def test_bio_to_spans_basic():
    assert bio_to_spans(TAGS) == GOLD


def test_bio_to_spans_handles_stray_inside_tags():
    # An I- tag with no matching B- starts a new entity instead of being dropped
    assert bio_to_spans(["I-Disease", "I-Disease", "O", "B-Chemical", "I-Disease"]) == {
        ("Disease", 0, 2), ("Chemical", 3, 4), ("Disease", 4, 5)}


def test_spans_bio_round_trip():
    assert spans_to_bio(GOLD, len(TOKENS)) == TAGS


def test_parse_valid_json_and_code_fences():
    fence = "`" * 3
    raw = fence + 'json\n{"entities": [{"text": "aspirin", "type": "Chemical"}]}\n' + fence
    assert parse_llm_output(raw) == [{"text": "aspirin", "type": "Chemical"}]


def test_parse_invalid_outputs_return_none():
    assert parse_llm_output("not json") is None
    assert parse_llm_output('{"entities": [{"text": "x"}]}') is None   # missing type
    assert parse_llm_output('{"entities": "aspirin"}') is None          # wrong shape


def test_strings_to_spans_matches_case_and_punctuation():
    ents = [{"text": "naloxone", "type": "chemical"},
            {"text": "Parkinson's disease", "type": "Disease"}]
    spans, halluc, bad = strings_to_spans(TOKENS, ents)
    assert spans == {("Chemical", 0, 1), ("Disease", 8, 12)}
    assert (halluc, bad) == (0, 0)


def test_strings_to_spans_flags_hallucination_and_bad_type():
    ents = [{"text": "aspirin", "type": "Chemical"}, {"text": "clonidine", "type": "Gene"}]
    spans, halluc, bad = strings_to_spans(TOKENS, ents)
    assert spans == set() and halluc == 1 and bad == 1


def test_strings_to_spans_labels_every_occurrence():
    toks = "aspirin and more aspirin".split()
    spans, _, _ = strings_to_spans(toks, [{"text": "aspirin", "type": "Chemical"}])
    assert spans == {("Chemical", 0, 1), ("Chemical", 3, 4)}


def test_score_perfect_and_empty():
    assert score([GOLD], [GOLD])["strict"]["micro"]["f1"] == 1.0
    assert score([GOLD], [set()])["strict"]["micro"]["f1"] == 0.0


def test_boundary_error_is_partial_not_strict():
    pred = {("Chemical", 0, 1), ("Chemical", 6, 7), ("Disease", 8, 9)}  # "Parkinson" only
    res = score([GOLD], [pred])
    assert res["strict"]["Disease"]["f1"] == 0.0
    assert res["partial"]["Disease"]["f1"] == 1.0


def test_partial_matching_is_one_to_one():
    # One long prediction overlapping two gold spans can match only one of them
    gold = {("Disease", 0, 1), ("Disease", 2, 3)}
    res = score([gold], [{("Disease", 0, 3)}])
    assert res["partial"]["Disease"]["recall"] == 0.5


def test_evaluate_llm_rates():
    outs = ['{"entities": [{"text": "aspirin", "type": "Chemical"}]}', "broken"]
    res = evaluate_llm([SENT, SENT], outs)
    assert res["invalid_output_rate"] == 0.5
    assert res["hallucination_rate"] == 1.0


def test_evaluate_bio_perfect():
    assert evaluate_bio([SENT], [TAGS])["strict"]["micro"]["f1"] == 1.0
