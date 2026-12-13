"""Unit tests for learning-curve subsets (src/data.py). Run: pytest -q"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import make_subsets

TRAIN = [{"id": str(i), "tokens": ["word"], "tags": ["O"]} for i in range(2000)]


def _ids(path):
    return [json.loads(line)["id"] for line in open(path)]


def test_subset_sizes(tmp_path):
    paths = make_subsets(TRAIN, sizes=[50, 100], seeds=[13], out_dir=tmp_path)
    assert len(_ids(paths[(50, 13)])) == 50
    assert len(_ids(paths[(100, 13)])) == 100


def test_subsets_are_nested(tmp_path):
    paths = make_subsets(TRAIN, sizes=[50, 100, 500, 1000], seeds=[13, 42], out_dir=tmp_path)
    for seed in (13, 42):
        sets = [set(_ids(paths[(n, seed)])) for n in (50, 100, 500, 1000)]
        assert sets[0] <= sets[1] <= sets[2] <= sets[3]


def test_subsets_are_reproducible_and_seed_dependent(tmp_path):
    a = make_subsets(TRAIN, sizes=[50], seeds=[13], out_dir=tmp_path / "a")
    b = make_subsets(TRAIN, sizes=[50], seeds=[13], out_dir=tmp_path / "b")
    c = make_subsets(TRAIN, sizes=[50], seeds=[42], out_dir=tmp_path / "c")
    assert _ids(a[(50, 13)]) == _ids(b[(50, 13)])
    assert _ids(a[(50, 13)]) != _ids(c[(50, 42)])
