"""Unit tests for the shared prediction contract (src/schema.py) and model interface."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.schema import (Prediction, RunMeta, validate_prediction, write_predictions,
                        read_predictions, list_runs)
from src.models.base import DictionaryStub

META = RunMeta(model_id="pubmedbert-n500-s13", family="encoder", train_size=500, seed=13, owner="test")


def test_round_trip(tmp_path):
    preds = [Prediction(id="s1", spans=[["Chemical", 0, 1]], sentence_confidence=0.9, latency_ms=3.0),
             Prediction(id="s2", spans=[])]
    write_predictions(preds, META, "bc5cdr", "test", pred_dir=tmp_path)
    loaded, meta = read_predictions("pubmedbert-n500-s13", "bc5cdr", "test", pred_dir=tmp_path)
    assert loaded["s1"].spans == [("Chemical", 0, 1)]
    assert loaded["s2"].spans == []
    assert meta.train_size == 500 and meta.created
    assert list_runs("bc5cdr", "test", pred_dir=tmp_path) == ["pubmedbert-n500-s13"]


@pytest.mark.parametrize("bad", [
    Prediction(id="x", spans=[["Gene", 0, 1]]),               # unknown type
    Prediction(id="x", spans=[["Disease", 2, 2]]),            # empty span
    Prediction(id="x", spans=[["Disease", 0]]),               # wrong shape
    Prediction(id="x", spans=[], sentence_confidence=1.5),    # confidence out of range
    Prediction(id="", spans=[]),                              # missing id
])
def test_invalid_predictions_rejected(bad):
    with pytest.raises(ValueError):
        validate_prediction(bad)


def test_span_past_sentence_end_rejected():
    with pytest.raises(ValueError):
        validate_prediction(Prediction(id="x", spans=[["Chemical", 3, 5]]), n_tokens=4)


def test_bad_model_id_and_family_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_predictions([], RunMeta("a__b", "encoder", 0, None, "t"), "bc5cdr", "test", pred_dir=tmp_path)
    with pytest.raises(ValueError):
        write_predictions([], RunMeta("ok", "magic", 0, None, "t"), "bc5cdr", "test", pred_dir=tmp_path)


def test_stub_model_follows_interface():
    preds = DictionaryStub().predict([{"id": "s1", "tokens": "Aspirin causes seizures .".split()}])
    assert preds[0].spans == [["Chemical", 0, 1], ["Disease", 2, 3]]
    validate_prediction(preds[0], n_tokens=4)
