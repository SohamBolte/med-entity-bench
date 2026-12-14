"""Fine-tuned BERT-family token classifier (BERT-base, PubMedBERT) behind the shared NERModel interface.

Key ideas:
- BERT splits words into subword pieces. We label only the FIRST piece of each word and
  ignore the rest (label -100), then read predictions back from the first piece too.
- sentence_confidence = lowest per-word probability in the sentence. The cascade sends
  low-confidence sentences to Claude.
"""
import time

from ..evaluate import bio_to_spans
from ..schema import Prediction
from .base import NERModel

LABELS = ["O", "B-Chemical", "I-Chemical", "B-Disease", "I-Disease"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
IGNORE = -100   # PyTorch's cross-entropy skips positions with this label

CHECKPOINTS = {
    "bertbase": "bert-base-cased",
    "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
}


def align_labels(word_ids, tags):
    """Give each subword position a label id: first piece of a word gets the word's tag,
    other pieces and special tokens ([CLS], [SEP], padding) get IGNORE."""
    labels, previous = [], None
    for w in word_ids:
        if w is None or w == previous:
            labels.append(IGNORE)
        else:
            labels.append(LABEL2ID[tags[w]])
        previous = w
    return labels


def decode_word_tags(word_ids, probs, n_words):
    """Turn per-subword probabilities back into one tag per word.

    word_ids: word index for each subword position (None for special tokens)
    probs:    list of per-position probability lists over LABELS
    Words cut off by truncation stay "O". Returns (tags, sentence_confidence).
    """
    tags, confidences, seen = ["O"] * n_words, [], set()
    for position, w in enumerate(word_ids):
        if w is None or w in seen:
            continue
        seen.add(w)
        row = probs[position]
        best = max(range(len(row)), key=row.__getitem__)
        tags[w] = LABELS[best]
        confidences.append(float(row[best]))
    return tags, (min(confidences) if confidences else 1.0)


def encode_sentence(tokenizer, tokens, tags=None, max_length=256):
    """Tokenize one pre-split sentence; add aligned labels when tags are given."""
    enc = tokenizer(tokens, is_split_into_words=True, truncation=True, max_length=max_length)
    features = {k: enc[k] for k in enc.keys()}
    if tags is not None:
        features["labels"] = align_labels(enc.word_ids(), tags)
    return features


def pick_device(preferred=None):
    """CUDA on Colab, otherwise CPU. (Apple's MPS is skipped: it is unreliable for this model.)"""
    import torch
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EncoderNER(NERModel):
    """Wraps a fine-tuned token-classification model so it outputs contract Predictions."""

    def __init__(self, model, tokenizer, model_id, device=None, batch_size=32, max_length=256):
        self.model, self.tokenizer = model, tokenizer
        self.model_id = model_id
        self.device = pick_device(device)
        self.batch_size, self.max_length = batch_size, max_length
        self.model.to(self.device).eval()

    @classmethod
    def from_pretrained(cls, path_or_hub_id, model_id=None, **kwargs):
        """Load a saved model from a local folder or the Hugging Face Hub (used by demo.py)."""
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(path_or_hub_id)
        model = AutoModelForTokenClassification.from_pretrained(path_or_hub_id)
        return cls(model, tokenizer, model_id or str(path_or_hub_id).split("/")[-1], **kwargs)

    def _predict_batch(self, token_lists):
        """Predict a batch of tokenized sentences. Returns [(spans, confidence), ...]."""
        import torch
        enc = self.tokenizer(token_lists, is_split_into_words=True, truncation=True,
                             max_length=self.max_length, padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits
        probs = logits.float().softmax(-1).cpu().tolist()
        results = []
        for i, tokens in enumerate(token_lists):
            tags, conf = decode_word_tags(enc.word_ids(i), probs[i], len(tokens))
            spans = sorted(bio_to_spans(tags), key=lambda s: (s[1], s[2]))
            results.append((spans, conf))
        return results

    def _predict_one(self, tokens):
        spans, conf = self._predict_batch([tokens])[0]
        return spans, conf, 0.0, None

    def predict(self, sentences):
        """Batched prediction. latency_ms is the batch time divided by batch size."""
        out = []
        for start in range(0, len(sentences), self.batch_size):
            batch = sentences[start:start + self.batch_size]
            t0 = time.perf_counter()
            results = self._predict_batch([s["tokens"] for s in batch])
            per_sentence_ms = (time.perf_counter() - t0) * 1000 / len(batch)
            for s, (spans, conf) in zip(batch, results):
                out.append(Prediction(id=s["id"], spans=[[t, int(a), int(b)] for t, a, b in spans],
                                      sentence_confidence=round(min(max(conf, 0.0), 1.0), 6),
                                      latency_ms=per_sentence_ms, cost_usd=0.0))
        return out
