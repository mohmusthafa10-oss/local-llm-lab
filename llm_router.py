"""
llm_router.py - one interface for hosted models (Gemini, Grok, Anthropic, OpenAI).

Rule: vendor SDKs are imported ONLY inside the provider classes below.
Everything else (router, ledger, eval) sees only `LLMProvider` and `Completion`.

Setup:  pip install google-genai openai anthropic tiktoken
Env:    GEMINI_API_KEY, XAI_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY
        optional model overrides: GEMINI_CHEAP, GEMINI_CAPABLE, GROK_CHEAP, GROK_CAPABLE
"""
from __future__ import annotations

import abc
import csv
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("llm_router")


def _load_dotenv(path: str = ".env") -> None:
    """Tiny .env reader (no dependency). Real environment variables win over the file.
    Looks in the current directory AND next to this file, so running a script from another folder
    does not silently lose your API keys."""
    for p in (Path(path), Path(__file__).resolve().parent / ".env"):
        if p.exists():
            _read_env_file(p)


def _read_env_file(p: Path) -> None:
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


_load_dotenv()

# --------------------------------------------------------------------------
# Config (data, not if/else)
# --------------------------------------------------------------------------
TIER_BY_TASK = {
    "classify": "cheap",
    "extract": "cheap",
    "reason": "capable",
    "code": "capable",
}

MODEL_CONFIG = {
    "gemini": {
        "cheap": os.getenv("GEMINI_CHEAP", "gemini-3.8-flash"),
        "capable": os.getenv("GEMINI_CAPABLE", "gemini-4-carbon"),
    },
    "grok": {
        "cheap": os.getenv("GROK_CHEAP", "grok-4.7"),
        "capable": os.getenv("GROK_CAPABLE", "grok-4.7"),
    },
    "anthropic": {
        "cheap": os.getenv("ANTHROPIC_CHEAP", "claude-haiku-5-5"),
        "capable": os.getenv("ANTHROPIC_CAPABLE", "claude-sonnet-5-5"),
    },
    "openai": {
        "cheap": os.getenv("OPENAI_CHEAP", "gpt-5-mini"),
        "capable": os.getenv("OPENAI_CAPABLE", "gpt-5"),
    },
}

# USD per 1M tokens: (input, output).
# Anthropic rows verified 2026-11-30 against https://platform.claude.com/docs/en/about-claude/pricing
#   Haiku 5.5: $0.10 / $0.50 for prompts up to 100,000 tokens ($0.50 / $2.50 above that; not modelled
#              here, note-sized prompts never reach it).   Sonnet 5.5: $2 / $10.
# !! OpenAI rows are UNVERIFIED guesses (the model names are too). If you set HOSTED_PROVIDER=openai,
# !! look up the real model ids and prices first. Re-check all rows before quoting any cost number.
PRICES = {
    # Gemini Developer API paid standard tier, USD per million tokens. These are
    # the rates in effect on 2026-12-16; Gemini 3.8 Flash rates change 2027-01-01.
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-carbon": (4.00, 20.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
}


# --------------------------------------------------------------------------
# Normalised types
# --------------------------------------------------------------------------
class ProviderError(Exception):
    """Any provider failure, normalised so the router never sees vendor types."""

    def __init__(self, provider: str, message: str):
        super().__init__(f"[{provider}] {message}")
        self.provider = provider


class RateLimited(ProviderError):
    """HTTP 429 or equivalent."""


@dataclass
class Completion:
    text: str               # always a plain string, whatever the vendor returned
    input_tokens: int       # as reported by the provider's own usage accounting
    output_tokens: int      # for OpenAI reasoning models this includes hidden reasoning tokens
    stop_reason: str        # normalised: "end" | "max_tokens" | "refusal" | "tool" | "other"
    raw_stop_reason: str    # vendor's original value, kept for debugging
    provider: str
    model: str
    latency_s: float
    ttft_s: float | None = None     # time to first token (streaming providers only)
    extra: dict | None = None       # provider-specific stats (e.g. Ollama load time, tokens/s)


# --------------------------------------------------------------------------
# The interface
# --------------------------------------------------------------------------
class LLMProvider(abc.ABC):
    """A provider instance is bound to ONE model. Router holds one per (provider, tier)."""

    name: str
    model: str

    @abc.abstractmethod
    def complete(self, messages: list[dict], system: str, max_tokens: int) -> Completion:
        """messages: [{"role": "user"|"assistant", "content": str}, ...]
        The system prompt is a separate argument, never a message."""

    @abc.abstractmethod
    def count_tokens(self, text: str) -> int:
        """Token count of `text` using this provider's own tokenizer."""

    @staticmethod
    def _validate(messages: list[dict]) -> None:
        # Common denominator: only user/assistant roles. Anthropic rejects a
        # "system" role inside messages, so we refuse it for every provider.
        for m in messages:
            if m.get("role") not in ("user", "assistant") or not isinstance(m.get("content"), str):
                raise ValueError("messages must be {'role': 'user'|'assistant', 'content': str}")


# --------------------------------------------------------------------------
# Provider 1: Anthropic
# --------------------------------------------------------------------------
class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str, temperature: float | None = None):
        import anthropic  # the only place this SDK is imported

        self._sdk = anthropic
        self.model = model
        self.temperature = temperature  # None = vendor default (Day 9 behaviour)
        # max_retries=0: the router owns retry policy, so the SDK must not
        # silently burn time retrying before we fail over.
        self._client = anthropic.Anthropic(max_retries=0)

    def complete(self, messages, system, max_tokens):
        self._validate(messages)
        kwargs = dict(model=self.model, max_tokens=max_tokens, messages=messages)
        # DIFFERENCE 1 (system prompt): Anthropic takes it as a TOP-LEVEL `system`
        # parameter. It is not allowed in the messages list.
        # Also: max_tokens is REQUIRED here, optional elsewhere.
        if system:
            kwargs["system"] = system
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        t0 = time.perf_counter()
        try:
            resp = self._client.messages.create(**kwargs)
        # DIFFERENCE 4 (errors): failures are exceptions from anthropic.*.
        # RateLimitError (429) is a subclass of APIStatusError, which is a
        # subclass of APIError, so order matters: specific first. 529
        # "overloaded" arrives as a generic APIStatusError.
        except self._sdk.RateLimitError as e:
            raise RateLimited(self.name, str(e)) from e
        except self._sdk.APIError as e:
            raise ProviderError(self.name, f"{type(e).__name__}: {e}") from e
        latency = time.perf_counter() - t0

        # DIFFERENCE 2 (response shape): `content` is a LIST of typed blocks
        # (text, tool_use, thinking...). We join the text blocks ourselves.
        text = "".join(b.text for b in resp.content if b.type == "text")

        # DIFFERENCE 3 (stop reason): the field is `stop_reason`; values are
        # end_turn / max_tokens / stop_sequence / tool_use / refusal.
        raw = resp.stop_reason or "unknown"
        stop = {"end_turn": "end", "stop_sequence": "end", "max_tokens": "max_tokens",
                "tool_use": "tool", "refusal": "refusal"}.get(raw, "other")
        return Completion(text, resp.usage.input_tokens, resp.usage.output_tokens,
                          stop, raw, self.name, self.model, latency)

    def count_tokens(self, text: str) -> int:
        # Anthropic exposes a server-side counter endpoint (a network call).
        # It counts message framing too, so it runs slightly above the raw text.
        r = self._client.messages.count_tokens(
            model=self.model, messages=[{"role": "user", "content": text}])
        return r.input_tokens


# --------------------------------------------------------------------------
# Provider 2: OpenAI
# --------------------------------------------------------------------------
class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str, temperature: float | None = None):
        import openai  # the only place this SDK is imported

        self._sdk = openai
        self.model = model
        self.temperature = temperature  # None = vendor default. Reasoning models reject non-default values.
        self._client = openai.OpenAI(max_retries=0)  # same reason as above
        self._enc = None

    def complete(self, messages, system, max_tokens):
        self._validate(messages)
        # DIFFERENCE 1 (system prompt): OpenAI wants it as the FIRST ENTRY in
        # the messages list with role "system".
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        t0 = time.perf_counter()
        try:
            # `max_completion_tokens` replaced `max_tokens`. On reasoning models
            # it caps visible AND hidden reasoning tokens, so a low cap can
            # return an empty string with finish_reason "length".
            extra = {} if self.temperature is None else {"temperature": self.temperature}
            resp = self._client.chat.completions.create(
                model=self.model, messages=msgs, max_completion_tokens=max_tokens, **extra)
        # DIFFERENCE 4 (errors): same idea, different class names. Note OpenAI
        # also raises RateLimitError (429) for exhausted QUOTA, which will not
        # clear by waiting. Failing over is right for both.
        except self._sdk.RateLimitError as e:
            raise RateLimited(self.name, str(e)) from e
        except self._sdk.APIError as e:
            raise ProviderError(self.name, f"{type(e).__name__}: {e}") from e
        latency = time.perf_counter() - t0

        choice = resp.choices[0]
        # DIFFERENCE 2 (response shape): `message.content` is a plain STRING
        # (or None on refusals/tool calls), wrapped in a `choices` list.
        text = choice.message.content or ""

        # DIFFERENCE 3 (stop reason): the field is `finish_reason`; values are
        # stop / length / content_filter / tool_calls.
        raw = choice.finish_reason or "unknown"
        stop = {"stop": "end", "length": "max_tokens", "content_filter": "refusal",
                "tool_calls": "tool"}.get(raw, "other")
        # Usage fields are also named differently: prompt/completion_tokens.
        return Completion(text, resp.usage.prompt_tokens, resp.usage.completion_tokens,
                          stop, raw, self.name, self.model, latency)

    def count_tokens(self, text: str) -> int:
        # OpenAI has no counter endpoint; the tokenizer runs locally (tiktoken).
        if self._enc is None:
            import tiktoken
            try:
                self._enc = tiktoken.encoding_for_model(self.model)
            except KeyError:  # newer model name tiktoken does not know yet
                self._enc = tiktoken.get_encoding("o200k_base")
        return len(self._enc.encode(text))


class GeminiProvider(LLMProvider):
    """Google Gemini Developer API, normalised to the Day 9 provider contract."""
    name = "gemini"

    def __init__(self, model: str, temperature: float | None = None):
        from google import genai
        from google.genai import types

        self._sdk = genai
        self._types = types
        self.model = model
        self.temperature = temperature
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("set GEMINI_API_KEY (or GOOGLE_API_KEY) to use Gemini")
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=900_000),
        )

    def _stream(self, messages, system, max_tokens):
        self._validate(messages)
        contents = [{"role": "model" if m["role"] == "assistant" else "user",
                     "parts": [{"text": m["content"]}]} for m in messages]
        config = self._types.GenerateContentConfig(
            system_instruction=system or None,
            max_output_tokens=max_tokens,
            temperature=self.temperature,
        )
        return self._client.models.generate_content_stream(
            model=self.model, contents=contents, config=config)

    def stream(self, messages, system="", max_tokens=1024):
        """Yield generated text chunks as Gemini streams them."""
        try:
            for chunk in self._stream(messages, system, max_tokens):
                if chunk.text:
                    yield chunk.text
        except self._sdk.errors.APIError as e:
            code = getattr(e, "code", None)
            cls = RateLimited if code in (429, 503) else ProviderError
            raise cls(self.name, f"HTTP {code}: {e}") from e
        except Exception as e:
            raise ProviderError(self.name, f"{type(e).__name__}: {e}") from e

    def complete(self, messages, system, max_tokens):
        started = time.perf_counter()
        first = None
        chunks, usage, raw_stop = [], None, "unknown"
        try:
            for chunk in self._stream(messages, system, max_tokens):
                # The SDK may put usage only on the final chunk.
                usage = getattr(chunk, "usage_metadata", None) or usage
                candidates = getattr(chunk, "candidates", None) or []
                if candidates:
                    reason = getattr(candidates[0], "finish_reason", None)
                    if reason is not None:
                        raw_stop = getattr(reason, "name", str(reason)).lower().replace("finishreason.", "")
                piece = chunk.text or ""
                if piece:
                    if first is None:
                        first = time.perf_counter() - started
                    chunks.append(piece)
        except self._sdk.errors.APIError as e:
            code = getattr(e, "code", None)
            cls = RateLimited if code in (429, 503) else ProviderError
            raise cls(self.name, f"HTTP {code}: {e}") from e
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(self.name, f"{type(e).__name__}: {e}") from e

        if usage is None:
            # No usage metadata is unusual. Ask the same model's counter rather than
            # returning a misleading zero-cost hosted call.
            prompt_tokens = self.count_tokens("\n".join(m["content"] for m in messages) + "\n" + system)
            output_tokens = self.count_tokens("".join(chunks)) if chunks else 0
        else:
            prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
            output_tokens = (getattr(usage, "candidates_token_count", 0) or 0) + \
                            (getattr(usage, "thoughts_token_count", 0) or 0)

        text = "".join(chunks)
        latency = time.perf_counter() - started
        stop = {"stop": "end", "max_tokens": "max_tokens", "max_tokens_reached": "max_tokens",
                "safety": "refusal", "recitation": "refusal"}.get(raw_stop, "other")
        return Completion(text, prompt_tokens, output_tokens, stop, raw_stop, self.name,
                          self.model, latency, ttft_s=first,
                          extra={"thoughts_token_count": getattr(usage, "thoughts_token_count", 0) or 0
                                 if usage is not None else 0})

    def count_tokens(self, text: str) -> int:
        try:
            result = self._client.models.count_tokens(model=self.model, contents=text)
            return result.total_tokens or 0
        except self._sdk.errors.APIError as e:
            code = getattr(e, "code", None)
            cls = RateLimited if code in (429, 503) else ProviderError
            raise cls(self.name, f"HTTP {code}: {e}") from e
        except Exception as e:
            raise ProviderError(self.name, f"{type(e).__name__}: {e}") from e


class GrokProvider(OpenAIProvider):
    """xAI's OpenAI-compatible Chat Completions endpoint. Dummy key is safe for unused config."""
    name = "grok"

    def __init__(self, model: str, temperature: float | None = None):
        import openai

        self._sdk = openai
        self.model = model
        self.temperature = temperature
        self._client = openai.OpenAI(
            api_key=os.getenv("XAI_API_KEY", "dummy"),
            base_url=os.getenv("XAI_BASE_URL", "https://api.x.ai/v1"),
            max_retries=0,
        )
        self._enc = None


PROVIDER_CLASSES = {"anthropic": AnthropicProvider, "openai": OpenAIProvider,
                    "gemini": GeminiProvider, "grok": GrokProvider}


# --------------------------------------------------------------------------
# Cost ledger
# --------------------------------------------------------------------------
def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if model not in PRICES:
        log.warning("no price for model %s; cost left blank", model)
        return None
    pin, pout = PRICES[model]
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


class CostLedger:
    FIELDS = ["timestamp_utc", "task", "tier", "provider", "model", "input_tokens",
              "output_tokens", "cost_usd", "latency_s", "stop_reason", "fallback_used"]

    def __init__(self, path: str = "cost_ledger.csv"):
        self.path = Path(path)
        self._lock = threading.Lock()
        if not self.path.exists():
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(self.FIELDS)

    def record(self, task: str, tier: str, c: Completion, fallback_used: bool) -> float | None:
        # Token counts are the provider's own usage report (what you are billed
        # on). count_tokens() is for pre-flight estimates; calling it per
        # request would add a network round trip on Anthropic.
        cost = estimate_cost(c.model, c.input_tokens, c.output_tokens)
        row = [datetime.now(timezone.utc).isoformat(timespec="seconds"), task, tier,
               c.provider, c.model, c.input_tokens, c.output_tokens,
               "" if cost is None else f"{cost:.6f}", f"{c.latency_s:.3f}",
               c.stop_reason, fallback_used]
        with self._lock, self.path.open("a", newline="") as f:
            csv.writer(f).writerow(row)
        return cost


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------
class Router:
    def __init__(self, primary="anthropic", secondary="openai", ledger: CostLedger | None = None,
                 model_config=None, tier_by_task=None):
        self.primary, self.secondary = primary, secondary
        self.ledger = ledger or CostLedger()
        self.model_config = model_config or MODEL_CONFIG
        self.tier_by_task = tier_by_task or TIER_BY_TASK
        self._providers: dict[tuple[str, str], LLMProvider] = {}

    def register(self, name: str, tier: str, provider: LLMProvider) -> None:
        """Inject a provider instance (used by demo.py and tests)."""
        self._providers[(name, tier)] = provider

    def tier_for(self, task: str) -> str:
        try:
            return self.tier_by_task[task]
        except KeyError:
            raise ValueError(f"unknown task {task!r}; expected one of {sorted(self.tier_by_task)}")

    def _provider(self, name: str, tier: str) -> LLMProvider:
        key = (name, tier)
        if key not in self._providers:
            try:  # missing SDK or API key surfaces as a normal provider failure
                self._providers[key] = PROVIDER_CLASSES[name](self.model_config[name][tier])
            except Exception as e:
                raise ProviderError(name, f"could not initialise: {e}") from e
        return self._providers[key]

    def call(self, provider: str, tier: str, messages, system="", max_tokens=1024,
             task="direct", fallback_used=False) -> Completion:
        """Call one specific provider/tier. No fallback. The eval harness uses this."""
        c = self._provider(provider, tier).complete(messages, system, max_tokens)
        self.ledger.record(task, tier, c, fallback_used)
        log.info("served_by=%s model=%s task=%s tier=%s fallback=%s latency=%.2fs",
                 c.provider, c.model, task, tier, fallback_used, c.latency_s)
        return c

    def complete(self, task: str, messages, system="", max_tokens=1024) -> Completion:
        tier = self.tier_for(task)
        try:
            return self.call(self.primary, tier, messages, system, max_tokens, task)
        except ProviderError as e:  # includes RateLimited
            if self.secondary is None:
                raise  # no-fallback mode: e.g. patient data must never leave the building
            log.warning("primary failed (%s); retrying once on %s", e, self.secondary)
        # Exactly one retry, on the other provider. If this raises, the caller sees it.
        return self.call(self.secondary, tier, messages, system, max_tokens, task, fallback_used=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    r = Router()
    out = r.complete("classify", [{"role": "user", "content": "Sentiment of 'I love it'? One word."}],
                     system="Answer with one word.", max_tokens=50)
    print(out.provider, out.model, repr(out.text))
