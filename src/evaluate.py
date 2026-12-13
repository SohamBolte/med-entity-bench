"""One scorer for every model, so BERT, GLiNER and LLM results are directly comparable.

All predictions are converted to token spans (type, start, end_exclusive) before scoring.
- strict F1: type and both boundaries must match exactly
- partial F1: same type and at least one overlapping token (one-to-one matching)
LLM-specific metrics:
- invalid output rate: response could not be parsed into the expected JSON
- hallucination rate: predicted entity strings that do not occur in the sentence
"""
import json
import re
from collections import defaultdict

FENCE = "`" * 3   # markdown code fence that LLMs sometimes wrap JSON in


# ---------- BIO <-> spans ----------

def bio_to_spans(tags):
    """['B-Chemical','I-Chemical','O','B-Disease'] -> {('Chemical',0,2), ('Disease',3,4)}"""
    spans, start, etype = set(), None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        if tag.startswith("B-") or tag == "O" or (tag.startswith("I-") and tag[2:] != etype):
            if etype is not None:
                spans.add((etype, start, i))
            start, etype = (i, tag[2:]) if tag != "O" else (None, None)
    return spans


def spans_to_bio(spans, n_tokens):
    """Inverse of bio_to_spans. Overlapping spans are skipped; the first/longest wins."""
    tags = ["O"] * n_tokens
    for etype, s, e in sorted(spans, key=lambda x: (x[1], -x[2])):
        if all(t == "O" for t in tags[s:e]):
            tags[s] = f"B-{etype}"
            for j in range(s + 1, e):
                tags[j] = f"I-{etype}"
    return tags


# ---------- LLM output -> spans ----------

def parse_llm_output(raw):
    """Returns a list of {"text", "type"} dicts, or None if the output is invalid."""
    if isinstance(raw, dict):
        obj = raw
    else:
        text = re.sub(FENCE + r"(?:json)?", "", str(raw)).strip()
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return None
    ents = obj.get("entities") if isinstance(obj, dict) else obj
    if not isinstance(ents, list):
        return None
    clean = []
    for e in ents:
        if not isinstance(e, dict) or "text" not in e or "type" not in e:
            return None
        clean.append({"text": str(e["text"]), "type": str(e["type"])})
    return clean


def _norm_tokens(text):
    """Split punctuation the way the corpus does, e.g. "Parkinson's" -> ["parkinson", "'", "s"]."""
    return re.findall(r"\w+|[^\w\s]", text.lower())


def strings_to_spans(tokens, entities, valid_types=("Chemical", "Disease")):
    """Ground LLM entity strings back to token spans.

    Every occurrence of an entity string in the sentence is labelled (standard
    practice for string-based extraction). Returns (spans, n_hallucinated, n_bad_type).
    """
    # Map corpus tokens onto the same normalized pieces, remembering which token each came from
    norm, owner = [], []
    for i, tok in enumerate(tokens):
        for piece in _norm_tokens(tok):
            norm.append(piece)
            owner.append(i)

    spans, hallucinated, bad_type = set(), 0, 0
    for ent in entities:
        etype = ent["type"].strip().capitalize()
        if etype not in valid_types:
            bad_type += 1
            continue
        target = _norm_tokens(ent["text"])
        if not target:
            hallucinated += 1
            continue
        found = False
        for s in range(len(norm) - len(target) + 1):
            if norm[s:s + len(target)] == target:
                spans.add((etype, owner[s], owner[s + len(target) - 1] + 1))
                found = True
        if not found:
            hallucinated += 1
    return spans, hallucinated, bad_type


# ---------- scoring ----------

def _match_partial(gold, pred):
    """Greedy one-to-one matching on same type + token overlap. Returns #matches per type."""
    used, matches = set(), defaultdict(int)
    for p in sorted(pred, key=lambda x: (x[1], x[2])):
        for g in sorted(gold, key=lambda x: (x[1], x[2])):
            if g in used or g[0] != p[0]:
                continue
            if p[1] < g[2] and g[1] < p[2]:
                used.add(g)
                matches[p[0]] += 1
                break
    return matches


def _prf(tp, n_pred, n_gold):
    """Precision, recall and F1 from counts."""
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def score(gold_spans_list, pred_spans_list, types=("Chemical", "Disease")):
    """Lists of span sets, one per sentence. Returns strict and partial P/R/F1, micro and per type."""
    counts = {m: defaultdict(lambda: [0, 0, 0]) for m in ("strict", "partial")}  # tp, pred, gold
    for gold, pred in zip(gold_spans_list, pred_spans_list):
        gold, pred = {tuple(s) for s in gold}, {tuple(s) for s in pred}
        partial = _match_partial(gold, pred)
        for t in types:
            g = {s for s in gold if s[0] == t}
            p = {s for s in pred if s[0] == t}
            for m, tp in (("strict", len(g & p)), ("partial", partial[t])):
                counts[m][t][0] += tp
                counts[m][t][1] += len(p)
                counts[m][t][2] += len(g)

    out = {}
    for m, by_type in counts.items():
        res = {t: _prf(*by_type[t]) for t in types}
        tot = [sum(by_type[t][k] for t in types) for k in range(3)]
        res["micro"] = _prf(*tot)
        out[m] = res
    return out


def evaluate_llm(sentences, raw_outputs, types=("Chemical", "Disease")):
    """sentences: [{"tokens", "tags"}]; raw_outputs: raw LLM responses in the same order."""
    gold, pred = [], []
    invalid = halluc = bad_type = n_pred_strings = 0
    for sent, raw in zip(sentences, raw_outputs):
        gold.append(bio_to_spans(sent["tags"]))
        ents = parse_llm_output(raw)
        if ents is None:
            invalid += 1
            pred.append(set())
            continue
        spans, h, b = strings_to_spans(sent["tokens"], ents, types)
        pred.append(spans)
        halluc += h
        bad_type += b
        n_pred_strings += len(ents)
    res = score(gold, pred, types)
    res["invalid_output_rate"] = round(invalid / max(len(sentences), 1), 4)
    res["hallucination_rate"] = round(halluc / max(n_pred_strings, 1), 4)
    res["wrong_type_rate"] = round(bad_type / max(n_pred_strings, 1), 4)
    return res


def evaluate_bio(sentences, pred_tags_list, types=("Chemical", "Disease")):
    """For BERT / GLiNER: predictions already as BIO tags per sentence."""
    gold = [bio_to_spans(s["tags"]) for s in sentences]
    pred = [bio_to_spans(t) for t in pred_tags_list]
    return score(gold, pred, types)
