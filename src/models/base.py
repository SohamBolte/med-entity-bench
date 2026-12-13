"""Interface every model wrapper implements, so the app and cascade can swap models freely."""
import time
from abc import ABC, abstractmethod

from ..schema import Prediction


class NERModel(ABC):
    """Subclasses set model_id and implement _predict_one (or override predict for batching)."""

    model_id = "base"
    needs_api_key = False   # True for Claude: the app hides it when no key is set

    @abstractmethod
    def _predict_one(self, tokens):
        """Return (spans, sentence_confidence, cost_usd, raw_output) for one tokenized sentence."""

    def predict(self, sentences):
        """sentences: [{"id": str, "tokens": [str]}] -> [Prediction] in the same order."""
        out = []
        for s in sentences:
            start = time.perf_counter()
            spans, conf, cost, raw = self._predict_one(s["tokens"])
            out.append(Prediction(id=s["id"], spans=[list(x) for x in spans],
                                  sentence_confidence=conf,
                                  latency_ms=(time.perf_counter() - start) * 1000,
                                  cost_usd=cost, raw_output=raw))
        return out


class DictionaryStub(NERModel):
    """Placeholder model used until real models exist: tags a few known words.

    Lets the app, cascade and tests run end to end on day one.
    """

    model_id = "stub-dictionary"
    LEXICON = {"aspirin": "Chemical", "naloxone": "Chemical", "clonidine": "Chemical",
               "cancer": "Disease", "hypertension": "Disease", "seizures": "Disease"}

    def _predict_one(self, tokens):
        spans = [(self.LEXICON[t.lower()], i, i + 1)
                 for i, t in enumerate(tokens) if t.lower() in self.LEXICON]
        return spans, 0.5, 0.0, None
