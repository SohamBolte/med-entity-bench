"""Prompt templates for the LLM experiments (zero-shot, few-shot, annotation guidelines).

Every variant asks for the same JSON shape, which src/evaluate.parse_llm_output reads:

    {"entities": [{"text": "naloxone", "type": "Chemical"}, ...]}

Prompts are built as a system string plus a list of chat messages
({"role": "user" | "assistant", "content": str}), so every backend in
src/models/llm.py can send them unchanged. Few-shot examples are shown as earlier
user/assistant turns, which small open models follow more reliably than examples
pasted into one long instruction.
"""
import json

from .evaluate import bio_to_spans

VARIANTS = ("zs", "guide", "fsrand", "fsret")

BASE_INSTRUCTIONS = """You are a biomedical named entity recognition system.
Find every mention of a Chemical or a Disease in the sentence the user gives you.

Entity types:
- Chemical: chemicals and drugs, e.g. "naloxone", "cisplatin", "nicotine".
- Disease: diseases, disorders, symptoms and adverse effects, e.g. "hypertension", "seizures", "liver damage".

Rules:
- Copy each entity's text exactly as it appears in the sentence. Do not paraphrase, expand or correct it.
- List a mention once even if it occurs several times.
- Use only the types "Chemical" and "Disease".
- If there are no entities, return an empty list.

Reply with JSON only, no explanation, in exactly this format:
{"entities": [{"text": "<exact text from the sentence>", "type": "Chemical" or "Disease"}]}"""

# Condensed, paraphrased BC5CDR annotation conventions, used by the "guide" variant.
GUIDELINES = """Annotation guidelines (follow these closely):
Chemicals
1. Tag specific chemical and drug names, including brand names, abbreviations (e.g. "5-FU") and formulas.
2. Do not tag general classes or roles on their own, such as "drug", "agent", "antibiotic" or "inhibitor",
   unless they name a specific chemical group (e.g. "anthracyclines").
3. Do not tag proteins, genes, enzymes or cells; they are not chemicals here.
4. If a chemical name is part of a longer phrase, tag only the chemical (e.g. "lithium" in "lithium therapy").
Diseases
5. Tag diseases, disorders, syndromes, symptoms, signs and drug side effects (e.g. "pain", "hypotension",
   "nephrotoxicity").
6. Tag the most specific phrase that names the condition, including modifiers that are part of its name
   (e.g. "acute renal failure", "Parkinson's disease"), but not words like "patients with".
7. Tag an abbreviation separately from its long form (e.g. "myocardial infarction" and "MI")."""


def sentence_text(tokens):
    """The text shown to the model: corpus tokens joined by single spaces."""
    return " ".join(tokens)


def gold_entities(sentence):
    """Gold entities of a labelled sentence as [{"text", "type"}], in sentence order, no duplicates."""
    out, seen = [], set()
    for etype, start, end in sorted(bio_to_spans(sentence["tags"]), key=lambda s: (s[1], s[2])):
        item = (" ".join(sentence["tokens"][start:end]), etype)
        if item not in seen:
            seen.add(item)
            out.append({"text": item[0], "type": item[1]})
    return out


def example_messages(sentence):
    """One labelled training sentence as a user turn plus the ideal assistant reply."""
    answer = json.dumps({"entities": gold_entities(sentence)})
    return [{"role": "user", "content": sentence_text(sentence["tokens"])},
            {"role": "assistant", "content": answer}]


def build_prompt(tokens, variant="zs", examples=()):
    """Return (system, messages) for one sentence.

    variant   "zs" zero-shot, "guide" zero-shot plus annotation guidelines,
              "fsrand" / "fsret" few-shot (the caller picks the examples: random or retrieved)
    examples  labelled training sentences ({"tokens", "tags"}) shown before the input
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}; expected one of {VARIANTS}")
    if variant.startswith("fs") and not examples:
        raise ValueError(f"variant {variant!r} needs at least one example")
    system = BASE_INSTRUCTIONS
    if variant == "guide":
        system += "\n\n" + GUIDELINES
    messages = []
    for ex in examples:
        messages.extend(example_messages(ex))
    messages.append({"role": "user", "content": sentence_text(tokens)})
    return system, messages
