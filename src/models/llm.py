"""Prompted LLMs for NER, behind the shared NERModel interface (src/models/base.py).

One LLMModel class handles every prompt variant; the backend decides where the model runs:

    ollama   open models on your own machine (free, no limits), e.g. "qwen2.5:7b"
    groq     hosted open models on Groq's free tier, e.g. "openai/gpt-oss-120b"
    gemini   Google's Gemini API free tier, e.g. "gemini-2.5-flash"

Client libraries are imported only when a backend is created, so the tests and the
CI job (which install only pytest) never need them.

Batching: with batch_size > 1, several sentences share one request (free tiers cap
requests per day). Each sentence still gets its own Prediction; cost and latency of
the request are split evenly across its sentences.

Cost: free tiers bill nothing, so cost_usd is the LIST-PRICE equivalent: what the same
tokens would cost on the provider's paid tier. Pass the prices you read on the
provider's pricing page; with no prices, cost is recorded as 0.0.
"""
import json
import os
import re
import time
from collections import deque

from .base import NERModel
from ..evaluate import FENCE, parse_llm_output, strings_to_spans
from ..prompts import build_batch_prompt, build_prompt
from ..schema import Prediction

_ENTITY = {"type": "object",
           "properties": {"text": {"type": "string"},
                          "type": {"type": "string", "enum": ["Chemical", "Disease"]}},
           "required": ["text", "type"], "additionalProperties": False}
# JSON schemas for the reply; backends that support structured output (Ollama) enforce them.
RESPONSE_SCHEMA = {"type": "object",
                   "properties": {"entities": {"type": "array", "items": _ENTITY}},
                   "required": ["entities"], "additionalProperties": False}
BATCH_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "entities": {"type": "array", "items": _ENTITY}},
        "required": ["id", "entities"], "additionalProperties": False}}},
    "required": ["results"], "additionalProperties": False,
}

# Prefix on a sentence's raw_output when its batch reply could not be used. It makes the
# text unparseable on purpose, so evaluate.parse_llm_output counts the sentence as invalid.
BATCH_INVALID = "BATCH_INVALID: "
BATCH_MISSING = "BATCH_MISSING: "

# Errors that would fail identically if retried. 401/403/404 (bad key, no access, bad model) stop
# the run; the others only fail that one request (see REQUEST_FAILED in scripts/run_llm.py).
NON_RETRYABLE_STATUS = {400, 401, 403, 404, 413, 422}
FATAL_STATUS = {401, 403, 404}
# Phrases in a 429 message that mean a DAILY cap (Groq: requests/tokens per day), not a per-minute one.
DAILY_CAP_PHRASES = ("per day", "(rpd)", "(tpd)", "daily")


class RequestCapReached(RuntimeError):
    """The provider's daily request cap is used up: stop now and resume the run tomorrow."""


def _retry_after_seconds(exc):
    """Seconds the server asked us to wait (Retry-After header), or None."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def status_of(exc):
    """HTTP status of a client-library error (Groq/Ollama use status_code, google-genai uses code)."""
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def with_retries(call, retries=8, base_delay=2.0, max_delay=120.0, sleep=time.sleep):
    """Run call(), retrying transient failures (rate limits, timeouts, 5xx, dropped connections).

    Backoff doubles from base_delay up to max_delay (about 6 minutes in total with the defaults,
    enough to ride out a short network drop or an Ollama restart). Client errors that would fail
    the same way again (bad request, bad key) are raised at once. A daily cap (a 429 that says so,
    or asks to wait longer than max_delay) raises RequestCapReached so the run stops cleanly.
    """
    for attempt in range(retries + 1):
        try:
            return call()
        except Exception as exc:   # client libraries raise different error classes
            status = status_of(exc)
            if status in NON_RETRYABLE_STATUS:
                raise
            if status == 429 and any(p in str(exc).lower() for p in DAILY_CAP_PHRASES):
                raise RequestCapReached(f"daily limit reached: {exc}") from exc
            wait = max(min(base_delay * 2 ** attempt, max_delay), _retry_after_seconds(exc) or 0)
            if status == 429 and wait > max_delay:
                raise RequestCapReached(f"rate limit needs a {wait:.0f}s wait: {exc}") from exc
            if attempt == retries:
                raise
            sleep(min(wait, max_delay))


class TokenPacer:
    """Keeps a run under a tokens-per-minute limit by waiting BEFORE a call would exceed it.

    Free tiers reject calls over the limit (HTTP 429); pacing avoids wasting requests,
    which count against the daily cap. tpm=None turns pacing off.
    """

    def __init__(self, tpm=None, window=60.0, clock=time.monotonic, sleep=time.sleep):
        """tpm: token budget per window (None = no limit); clock/sleep are injectable for tests."""
        self.tpm, self.window, self.clock, self.sleep = tpm, window, clock, sleep
        self.events = deque()   # (time, tokens)

    def _used(self, now):
        """Tokens used inside the sliding rate-limit window ending at `now` (older events are dropped)."""
        while self.events and now - self.events[0][0] >= self.window:
            self.events.popleft()
        return sum(n for _, n in self.events)

    def wait(self, estimate):
        """Block until `estimate` more tokens fit in the current one-minute window."""
        if not self.tpm:
            return
        estimate = min(estimate, self.tpm)   # a single call larger than the limit can only wait for an empty window
        while self._used(self.clock()) + estimate > self.tpm:
            oldest = self.events[0][0]
            self.sleep(max(oldest + self.window - self.clock(), 0.05))

    def record(self, tokens):
        """Count the tokens of a finished call."""
        if self.tpm:
            self.events.append((self.clock(), tokens))


# ---------- backends: generate(system, messages, schema) -> (text, input_tokens, output_tokens) ----------

class OllamaBackend:
    """Local open models served by Ollama (https://ollama.com). Start the app, then `ollama pull <model>`."""

    name, needs_api_key = "ollama", False

    def __init__(self, model, host=None, max_tokens=1024, timeout=300, keep_alive=-1, **_):
        """Connect to the local Ollama server; keep_alive=-1 keeps the model loaded between calls."""
        import ollama
        self.model, self.max_tokens = model, max_tokens
        # -1 keeps the model loaded for a whole run; the app passes a few minutes instead
        self.keep_alive = keep_alive
        # the library's default is no timeout at all, so a stalled server would hang the run forever
        self.client = ollama.Client(host=host or os.environ.get("OLLAMA_HOST"), timeout=timeout)

    def warm_up(self):
        """Load the model into memory before timing starts, so load time is not counted as latency."""
        self.client.chat(model=self.model, messages=[{"role": "user", "content": "hi"}],
                         options={"num_predict": 1}, keep_alive=self.keep_alive)

    def generate(self, system, messages, schema=RESPONSE_SCHEMA):
        """One chat call with temperature 0 and the reply constrained to the JSON schema."""
        resp = self.client.chat(model=self.model,
                                messages=[{"role": "system", "content": system}] + messages,
                                format=schema, keep_alive=self.keep_alive,
                                options={"temperature": 0, "num_predict": self.max_tokens})
        return resp.message.content, resp.prompt_eval_count or 0, resp.eval_count or 0


class GroqBackend:
    """Hosted open models on Groq (https://console.groq.com). Needs GROQ_API_KEY."""

    name, needs_api_key = "groq", True

    def __init__(self, model, max_tokens=4096, reasoning_effort=None, json_mode="schema", timeout=180, **_):
        """Create the Groq client (key from GROQ_API_KEY); json_mode picks strict schema or plain JSON."""
        import groq
        self.groq, self.model, self.max_tokens = groq, model, max_tokens
        self.reasoning_effort, self.json_mode = reasoning_effort, json_mode
        self.client = groq.Groq(max_retries=0, timeout=timeout)   # with_retries handles backoff

    def _response_format(self, schema):
        """Strict JSON-schema decoding (json_mode="schema") or plain JSON mode ("object")."""
        if self.json_mode == "schema" and schema is not None:
            return {"type": "json_schema",
                    "json_schema": {"name": "ner_result", "strict": True, "schema": schema}}
        return {"type": "json_object"}

    def generate(self, system, messages, schema=None):
        """One chat call with JSON output (the system prompt mentions JSON, which Groq requires).

        If the model writes invalid JSON, Groq answers HTTP 400 json_validate_failed instead
        of returning the text. That is a model output error, not an API failure, so the
        failed text is returned (and later scored as invalid) rather than crashing the run.
        Token usage is not reported for those calls, so they count 0 tokens.
        """
        extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        self.last_note = None
        try:
            resp = self.client.chat.completions.create(
                model=self.model, temperature=0, max_tokens=self.max_tokens,
                response_format=self._response_format(schema),
                messages=[{"role": "system", "content": system}] + messages, **extra)
        except self.groq.BadRequestError as exc:
            body = exc.body if isinstance(exc.body, dict) else {}
            err = body.get("error", body) if isinstance(body.get("error", body), dict) else {}
            failed = str(err.get("failed_generation") or "")
            if err.get("code") == "json_validate_failed" or "json_validate_failed" in str(exc):
                return "JSON_VALIDATE_FAILED: " + failed, 0, 0
            if err.get("code") == "tool_use_failed":
                recovered = recover_tool_call(failed)
                if recovered is not None:
                    # gpt-oss sometimes emits its answer as a call to a "tool" named after the
                    # response schema; Groq rejects the request but returns the generation. The
                    # answer itself is complete, so use it and flag the request. Usage is not
                    # reported for rejected requests: estimate tokens as characters / 4.
                    self.last_note = "recovered_tool_call"
                    chars_in = len(system) + sum(len(m["content"]) for m in messages)
                    return recovered, chars_in // 4, len(failed) // 4
            raise
        usage = resp.usage
        return (resp.choices[0].message.content or "",
                usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0)


class GeminiBackend:
    """Google's Gemini API (https://aistudio.google.com). Needs GEMINI_API_KEY."""

    name, needs_api_key = "gemini", True

    def __init__(self, model, max_tokens=4096, **_):
        """Create the Gemini client (key from GEMINI_API_KEY)."""
        from google import genai
        from google.genai import types
        self.model, self.types = model, types
        self.client = genai.Client()
        self.config = types.GenerateContentConfig(temperature=0, max_output_tokens=max_tokens,
                                                  response_mime_type="application/json")

    def generate(self, system, messages, schema=None):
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


def recover_tool_call(failed_generation):
    """The answer inside a rejected tool call '{"name": ..., "arguments": {...}}', as JSON text.

    Returns None unless the generation is exactly that wrapper around a JSON object.
    """
    try:
        obj = json.loads(failed_generation)
    except (ValueError, TypeError):
        return None
    if isinstance(obj, dict) and set(obj) == {"name", "arguments"} and isinstance(obj["arguments"], dict):
        return json.dumps(obj["arguments"])
    return None


BACKENDS = {"ollama": OllamaBackend, "groq": GroqBackend, "gemini": GeminiBackend}


def make_backend(name, model, **kwargs):
    """Create a backend by name ("ollama", "groq" or "gemini")."""
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; expected one of {sorted(BACKENDS)}")
    return BACKENDS[name](model, **kwargs)


# ---------- batch replies ----------

def split_batch_output(raw, n):
    """Split one batch reply into n per-sentence raw outputs, in the single-sentence JSON format.

    A sentence whose result is present and well-formed gets '{"entities": [...]}', which
    parse_llm_output reads normally. If the whole reply is unusable, every sentence gets
    BATCH_INVALID + reply; if only one id is missing or malformed, that sentence gets
    BATCH_MISSING + reply. Both prefixes make the sentence count as invalid output.
    Results are matched by "id" (1-based), never by position, so a skipped sentence
    cannot shift the others onto the wrong text; any id outside 1..n invalidates the batch.
    """
    text = re.sub(FENCE + r"(?:json)?", "", str(raw)).strip()
    try:
        obj = json.loads(text)
        results = obj["results"] if isinstance(obj, dict) else None
        if not isinstance(results, list):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return [BATCH_INVALID + str(raw)] * n

    by_id = {}
    for r in results:
        if not isinstance(r, dict):
            continue
        try:
            rid = int(r.get("id"))
        except (TypeError, ValueError, OverflowError):
            continue
        if not 1 <= rid <= n:
            # ids outside 1..n (e.g. numbered from 0) mean the mapping to sentences is unreliable
            return [BATCH_INVALID + str(raw)] * n
        if rid in by_id:      # the same id twice is ambiguous: treat it as missing
            by_id[rid] = None
        else:
            by_id[rid] = r
    out = []
    for i in range(1, n + 1):
        r = by_id.get(i)
        if r is None or "entities" not in r:
            out.append(BATCH_MISSING + str(raw))
        else:
            out.append(json.dumps({"entities": r["entities"]}))
    return out


def drop_nested(spans):
    """Remove spans lying strictly inside another predicted span.

    strings_to_spans labels every occurrence of an entity string, so a reply listing both
    "pulmonary hypertension" and "hypertension" would also tag the "hypertension" inside the
    longer mention, which is never a gold span. Standalone occurrences elsewhere are kept.
    """
    spans = set(spans)
    return {a for a in spans
            if not any(b[1] <= a[1] and a[2] <= b[2] and b[2] - b[1] > a[2] - a[1] for b in spans)}


# ---------- the NER model ----------

class LLMModel(NERModel):
    """Prompted LLM for Chemical/Disease NER.

    backend         object with generate(system, messages, schema) -> (text, input_tokens, output_tokens)
    variant         prompt variant from src/prompts.py: "zs", "guide", "fsrand" or "fsret"
    selector        few-shot example picker with select(tokens) (src/retrieval.py); None for zero-shot
    price_in/out    list price in USD per 1M input / output tokens (None -> cost 0.0)
    batch_size      sentences per request (1 = one request per sentence)
    pacer           TokenPacer for tokens-per-minute limits (None = no pacing)
    """

    def __init__(self, backend, model_id, variant="zs", selector=None, price_in=None, price_out=None,
                 retries=6, batch_size=1, pacer=None):
        """Wrap a backend as an NERModel: prompt variant, few-shot selector, prices, retries, batching."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.backend, self.model_id, self.variant = backend, model_id, variant
        self.selector, self.retries, self.batch_size = selector, retries, batch_size
        self.price_in, self.price_out = price_in, price_out
        self.pacer = pacer or TokenPacer(None)
        self.needs_api_key = getattr(backend, "needs_api_key", False)
        self.tokens_in = self.tokens_out = 0   # running totals, recorded in RunMeta
        self.n_requests = 0
        self._last_out = 0                     # output tokens of the previous call (pacing estimate)
        self._last_call_ms = 0.0

    def cost(self, n_in, n_out):
        """List-price cost in USD of one call."""
        if self.price_in is None or self.price_out is None:
            return 0.0
        return (n_in * self.price_in + n_out * self.price_out) / 1e6

    def _call(self, system, messages, schema):
        """One backend call with pacing, retries and timing. Returns (raw, n_in, n_out, call_ms)."""
        chars = len(system) + sum(len(m["content"]) for m in messages)
        self.pacer.wait(chars // 3 + self._last_out)   # rough token estimate, errs on the high side

        def timed_call():
            """Send the request to the backend and record how long it took in self._last_call_ms."""
            start = time.perf_counter()
            result = self.backend.generate(system, messages, schema)
            self._last_call_ms = (time.perf_counter() - start) * 1000
            return result

        raw, n_in, n_out = with_retries(timed_call, self.retries)
        self.last_request = {"raw": raw, "tokens_in": n_in, "tokens_out": n_out, "latency_ms": self._last_call_ms,
                             "note": getattr(self.backend, "last_note", None)}
        self.pacer.record(n_in + n_out)
        self.n_requests += 1
        self._last_out = n_out
        self.tokens_in += n_in
        self.tokens_out += n_out
        return raw, n_in, n_out, self._last_call_ms

    @staticmethod
    def _spans(tokens, raw):
        """Ground one sentence's raw output to sorted token spans (none if the output is invalid)."""
        entities = parse_llm_output(raw)
        if entities is None:
            return []
        spans, _, _ = strings_to_spans(tokens, entities)
        spans = drop_nested(spans)
        return [list(s) for s in sorted(spans, key=lambda s: (s[1], s[2], s[0]))]

    def _predict_one(self, tokens):
        """NERModel hook for one sentence (batch size 1)."""
        examples = self.selector.select(tokens) if self.selector else ()
        system, messages = build_prompt(tokens, self.variant, examples)
        raw, n_in, n_out, _ = self._call(system, messages, RESPONSE_SCHEMA)
        return self._spans(tokens, raw), None, self.cost(n_in, n_out), raw

    def predict_batch(self, sentences):
        """One request for all `sentences`; returns one Prediction per sentence, in order.

        latency_ms and cost_usd are the request's totals divided evenly by the batch size.
        Per-sentence token shares are kept on the model as last_batch_tokens for the run log.
        """
        examples = self.selector.select(None) if self.selector else ()
        system, messages = build_batch_prompt([s["tokens"] for s in sentences], self.variant, examples)
        raw, n_in, n_out, call_ms = self._call(system, messages, BATCH_RESPONSE_SCHEMA)
        n = len(sentences)
        self.last_batch_tokens = (n_in / n, n_out / n)
        share_cost = self.cost(n_in, n_out) / n
        return [Prediction(id=s["id"], spans=self._spans(s["tokens"], r), sentence_confidence=None,
                           latency_ms=call_ms / n, cost_usd=share_cost, raw_output=r)
                for s, r in zip(sentences, split_batch_output(raw, n))]

    def predict(self, sentences):
        """sentences -> [Prediction] in order.

        Batch size 1: one request per sentence; latency_ms is the successful API call only,
        so rate-limit waits and retries do not inflate the latency comparison.
        Batch size > 1: consecutive groups of batch_size sentences share a request.
        """
        if self.batch_size > 1:
            out = []
            for i in range(0, len(sentences), self.batch_size):
                out.extend(self.predict_batch(sentences[i:i + self.batch_size]))
            return out
        out = []
        for s in sentences:
            before_in, before_out = self.tokens_in, self.tokens_out
            pred = super().predict([s])[0]
            pred.latency_ms = self._last_call_ms
            self.last_batch_tokens = (self.tokens_in - before_in, self.tokens_out - before_out)
            out.append(pred)
        return out
