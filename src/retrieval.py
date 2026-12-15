"""Choosing few-shot examples from the TRAINING split (docs/CONTRACT.md, section 2).

RandomSelector: one fixed set of k examples per seed, shared by every input sentence
(the "fsrand" baseline). Retrieved examples ("fsret") will be added in a later change.
"""
import random


class RandomSelector:
    """Draw k training sentences once, with a fixed seed, and reuse them for every input."""

    def __init__(self, train, k=5, seed=13):
        """Index the training sentences for retrieval."""
        if k > len(train):
            raise ValueError(f"asked for {k} examples but the training pool has {len(train)}")
        self.k, self.seed = k, seed
        self.examples = random.Random(seed).sample(list(train), k)

    def select(self, tokens=None):
        """Examples for one input sentence (the same ones every time for random few-shot)."""
        return self.examples

    def describe(self):
        """Settings to record in RunMeta, so the run can be reproduced."""
        return {"selector": "random", "k": self.k, "seed": self.seed,
                "example_ids": [ex["id"] for ex in self.examples]}
