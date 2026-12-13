"""Prompted LLMs for NER, behind the shared NERModel interface (src/models/base.py).

One LLMModel class handles every prompt variant; the backend decides where the model runs:

    ollama   open models on your own machine (free, no limits), e.g. "qwen2.5:7b"
    groq     hosted open models on Groq's free tier, e.g. "llama-3.3-70b-versatile"
    gemini   Google's Gemini API free tier, e.g. "gemini-2.5-flash"

Client libraries are imported only when a backend is created, so the tests and the
CI job (which install only pytest) never need them.

Cost: free tiers bill nothing, so cost_usd is the LIST-PRICE equivalent: what the same
tokens would cost on the provider's paid tier. Pass the prices you read on the
provider's pricing page; with no prices, cost is recorded as 0.0.
"""
import os
import time

from .base import NERModel
from ..evaluate import parse_llm_output, strings_to_spans
from ..prompts import build_prompt

# JSON schema for the reply; backends that support structured output enforce it.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"entities": {"type": "array", "items": {
        "type": "object",
        "properties": {"text": {"type": "string"},
                       "type": {"type": "string", "enum": ["Chemical", "Disease"]}},
        "required": ["text", "type"]}}},
    "required": ["entities"],
}


def with_retries(call, retries=5, base_delay=2.0, sleep=time.sleep):
    """Run call(), retrying with exponential backoff (free tiers often answer 429 rate-limit errors)."""
    for attempt in range(retries + 1):
        try:
            return call()
        except Exception:   # client libraries raise different error classes; retry them all
            if attempt == retries:
                raise
            sleep(base_delay * 2 ** attempt)


# ---------- backends: generate(system, messages) -> (text, input_tokens, output_tokens) ----------

class OllamaBackend:
    """Local open models served by Ollama (https://ollama.com). Start the app, then `ollama pull <model>`."""

    name, needs_api_key = "ollama", False

    def __init__(self, model, host=None, max_tokens=1024):
        import ollama
        self.model, self.max_tokens = model, max_tokens
        self.client = ollama.Client(host=host or os.environ.get("OLLAMA_HOST"))

    def generate(self, system, messages):
        """One chat call with temperature 0 and the reply constrained to RESPONSE_SCHEMA."""
        resp = self.client.chat(model=self.model,
                                messages=[{"role": "system", "content": system}] + messages,
                                format=RESPONSE_SCHEMA,
                                options={"temperature": 0, "num_predict": self.max_tokens})
        return resp.message.content, resp.prompt_eval_count or 0, resp.eval_count or 0


class GroqBackend:
    """Hosted open models on Groq (https://console.groq.com). Needs GROQ_API_KEY."""

    name, needs_api_key = "groq", True

    def __init__(self, model, max_tokens=1024):
        from groq import Groq
        self.model, self.max_tokens = model, max_tokens
        self.client = Groq(max_retries=0)   # with_retries handles backoff

    def generate(self, system, messages):
        """One chat call in JSON mode (the system prompt mentions JSON, which Groq requires)."""
        resp = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}] + messages)
        usage = resp.usage
        return (resp.choices[0].message.content,
                usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0)


class GeminiBackend:
    """Google's Gemini API (https://aistudio.google.com). Needs GEMINI_API_KEY."""

    name, needs_api_key = "gemini", True

    def __init__(self, model, max_tokens=1024):
        from google import genai
        from google.genai import types
        self.model, self.types = model, types
        self.client = genai.Client()
        self.config = types.GenerateContentConfig(temperature=0, max_output_tokens=max_tokens,
                                                  response_mime_type="application/json")

    def generate(self, system, messages):
        """One call; Gemini calls the assistant role "model" and takes the system prompt in the config."""
        t = self.types
        contents = [t.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[t.Part(text=m["content"])]) for m in messages]
        config = self.config.model_copy(update={"system_instruction": system})
        resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
        usage = resp.usage_metadata
        n_in = (usage.prompt_token_count or 0) if usage else 0
        # thinking tokens are billed as output on Gemini, so count them too
        n_out = ((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)) if usage else 0
        return resp.text or "", n_in, n_out


BACKENDS = {"ollama": OllamaBackend, "groq": GroqBackend, "gemini": GeminiBackend}


def make_backend(name, model, **kwargs):
    """Create a backend by name ("ollama", "groq" or "gemini")."""
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; expected one of {sorted(BACKENDS)}")
    return BACKENDS[name](model, **kwargs)


# ---------- the NER model ----------

class LLMModel(NERModel):
    """Prompted LLM for Chemical/Disease NER.

    backend         object with generate(system, messages) -> (text, input_tokens, output_tokens)
    variant         prompt variant from src/prompts.py: "zs", "guide", "fsrand" or "fsret"
    selector        few-shot example picker with select(tokens) (src/retrieval.py); None for zero-shot
    price_in/out    list price in USD per 1M input / output tokens (None -> cost 0.0)
    """

    def __init__(self, backend, model_id, variant="zs", selector=None,
                 price_in=None, price_out=None, retries=5):
        self.backend, self.model_id, self.variant = backend, model_id, variant
        self.selector, self.retries = selector, retries
        self.price_in, self.price_out = price_in, price_out
        self.needs_api_key = getattr(backend, "needs_api_key", False)
        self.tokens_in = self.tokens_out = 0   # running totals, recorded in RunMeta
        self._last_call_ms = 0.0

    def predict(self, sentences):
        """Like NERModel.predict, but latency_ms is the successful API call only.

        Rate-limit waits and retries are excluded, so free-tier throttling does not
        inflate the latency comparison.
        """
        out = []
        for s in sentences:
            pred = super().predict([s])[0]
            pred.latency_ms = self._last_call_ms
            out.append(pred)
        return out

    def cost(self, n_in, n_out):
        """List-price cost in USD of one call."""
        if self.price_in is None or self.price_out is None:
            return 0.0
        return (n_in * self.price_in + n_out * self.price_out) / 1e6

    def _predict_one(self, tokens):
        """Prompt the model, ground its entity strings to token spans, return the NERModel tuple."""
        examples = self.selector.select(tokens) if self.selector else ()
        system, messages = build_prompt(tokens, self.variant, examples)

        def timed_call():
            start = time.perf_counter()
            result = self.backend.generate(system, messages)
            self._last_call_ms = (time.perf_counter() - start) * 1000
            return result

        raw, n_in, n_out = with_retries(timed_call, self.retries)
        self.tokens_in += n_in
        self.tokens_out += n_out
        entities = parse_llm_output(raw)
        spans = set()
        if entities is not None:   # invalid output -> no spans; raw_output keeps the evidence
            spans, _, _ = strings_to_spans(tokens, entities)
        return sorted(spans, key=lambda s: (s[1], s[2], s[0])), None, self.cost(n_in, n_out), raw
