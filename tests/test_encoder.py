"""Unit tests for subword label alignment and decoding (src/models/encoder.py).

These are pure-Python checks, so they run without downloading any model or installing torch.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.encoder import IGNORE, LABEL2ID, LABELS, align_labels, decode_word_tags

# "Clonidine causes hypotension" split as: [CLS] cl ##oni ##dine causes hypo ##tension [SEP]
WORD_IDS = [None, 0, 0, 0, 1, 2, 2, None]
TAGS = ["B-Chemical", "O", "B-Disease"]


def test_align_labels_first_subword_only():
    assert align_labels(WORD_IDS, TAGS) == [
        IGNORE, LABEL2ID["B-Chemical"], IGNORE, IGNORE, LABEL2ID["O"],
        LABEL2ID["B-Disease"], IGNORE, IGNORE]


def _one_hot(label, p=0.9):
    """Probability row that puts p on `label` and spreads the rest evenly."""
    rest = (1 - p) / (len(LABELS) - 1)
    return [p if lab == label else rest for lab in LABELS]


def test_decode_reads_first_subword_and_min_confidence():
    probs = [_one_hot("O"), _one_hot("B-Chemical", 0.95), _one_hot("O"), _one_hot("O"),
             _one_hot("O", 0.6), _one_hot("B-Disease", 0.8), _one_hot("I-Disease"), _one_hot("O")]
    tags, conf = decode_word_tags(WORD_IDS, probs, n_words=3)
    assert tags == TAGS
    assert abs(conf - 0.6) < 1e-9          # lowest first-subword probability


def test_decode_truncated_words_stay_outside():
    # Only word 0 survived truncation; words 1-2 default to "O"
    tags, conf = decode_word_tags([None, 0, None], [_one_hot("O"), _one_hot("B-Chemical"), _one_hot("O")], 3)
    assert tags == ["B-Chemical", "O", "O"]
    assert abs(conf - 0.9) < 1e-9


def test_decode_empty_sentence_is_fully_confident():
    assert decode_word_tags([None, None], [_one_hot("O"), _one_hot("O")], 0) == ([], 1.0)
