"""Cascade: a cheap fine-tuned encoder answers first, unsure sentences go to an LLM.

The encoder writes a sentence_confidence (its lowest per-word probability). For a threshold t,
every sentence with confidence < t is sent to the LLM and takes the LLM's spans; the rest keep
the encoder's spans. Everything here works on saved prediction files, so the app's slider is
instant and no model has to run.
"""
from .evaluate import bio_to_spans, score


def route(encoder_preds, llm_preds, threshold, ids):
    """Spans per sentence for one threshold.

    encoder_preds / llm_preds: {id: Prediction}; ids: the sentences to use, in order.
    Returns (list of span sets, list of ids that went to the LLM).
    """
    spans, sent = [], []
    for i in ids:
        enc = encoder_preds[i]
        conf = enc.sentence_confidence if enc.sentence_confidence is not None else 1.0
        if conf < threshold:
            spans.append({tuple(s) for s in llm_preds[i].spans})
            sent.append(i)
        else:
            spans.append({tuple(s) for s in enc.spans})
    return spans, sent


def cascade_point(sentences, encoder_preds, llm_preds, threshold):
    """Strict micro F1, share routed to the LLM and mean latency/cost per sentence at one threshold.

    sentences: [{"id", "tags"}] limited to sentences both runs predicted.
    Latency = encoder time for every sentence + LLM time for the routed ones (they run in sequence).
    """
    ids = [s["id"] for s in sentences]
    spans, sent = route(encoder_preds, llm_preds, threshold, ids)
    gold = [bio_to_spans(s["tags"]) for s in sentences]
    f1 = score(gold, spans)["strict"]["micro"]["f1"]
    n = max(len(ids), 1)
    sent_set = set(sent)
    latency = sum((encoder_preds[i].latency_ms or 0.0)
                  + ((llm_preds[i].latency_ms or 0.0) if i in sent_set else 0.0) for i in ids) / n
    cost = sum((encoder_preds[i].cost_usd or 0.0)
               + ((llm_preds[i].cost_usd or 0.0) if i in sent_set else 0.0) for i in ids) / n
    return {"threshold": threshold, "f1": f1, "share_to_llm": len(sent) / n,
            "latency_ms": latency, "cost_usd": cost, "n": len(ids)}


def cascade_curve(sentences, encoder_preds, llm_preds, thresholds=None):
    """cascade_point for a sweep of thresholds (default 0.0 to 1.0 in 0.05 steps, plus 0.99)."""
    if thresholds is None:
        thresholds = sorted({round(x * 0.05, 2) for x in range(21)} | {0.99})
    return [cascade_point(sentences, encoder_preds, llm_preds, t) for t in thresholds]
