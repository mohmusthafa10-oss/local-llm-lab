"""
local_client.py - Ollama (http://localhost:11434) behind the SAME LLMProvider interface as Day 9.

Standard library only (http.client), so there is no vendor SDK to import at all.
Importing this module registers provider "ollama" with llm_router, after which:

    import local_client
    router = Router(primary="ollama", secondary=None)   # calling code does not change

Env: OLLAMA_HOST (default http://localhost:11434), OLLAMA_TIMEOUT seconds (default 900),
     OLLAMA_SMALL (default llama3.2:3b) -> tier "cheap", OLLAMA_MEDIUM (default llama3.1:8b) -> tier "capable".
"""
from __future__ import annotations

import http.client
import json
import logging
import os
import time
from typing import Iterator
from urllib.parse import urlparse

import llm_router as L

log = logging.getLogger("local_client")
# Generous on purpose: a cold start loads GBs of weights before the first token, and an
# oversized model that spills to CPU can take minutes per response. This is a SOCKET
# timeout, so while tokens stream, every chunk resets it.
DEFAULT_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "900"))


def _endpoint() -> tuple[str, int]:
    h = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    if "://" not in h:
        h = "http://" + h
    u = urlparse(h)
    return u.hostname or "localhost", u.port or 11434


def _http_error(status: int, raw: str) -> L.ProviderError:
    # DIFFERENCE (errors) 1 of 3: a non-200 status with a JSON body {"error": "..."}.
    # 404 = model not pulled; 503 = server busy (closest thing Ollama has to a rate limit).
    try:
        msg = json.loads(raw).get("error", raw)
    except ValueError:
        msg = raw
    cls = L.RateLimited if status in (429, 503) else L.ProviderError
    return cls("ollama", f"HTTP {status}: {str(msg)[:300]}")


def _json_request(method: str, path: str, body: dict | None = None, timeout: float = DEFAULT_TIMEOUT) -> dict:
    host, port = _endpoint()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, json.dumps(body) if body is not None else None,
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        if resp.status != 200:
            raise _http_error(resp.status, raw)
        return json.loads(raw)
    except TimeoutError as e:
        raise L.ProviderError("ollama", f"no response from Ollama within {timeout:.0f}s ({path})") from e
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as e:
        # DIFFERENCE (errors) 2 of 3: with no server running there is no HTTP error at all, just
        # ConnectionRefusedError. Cloud SDKs never have this failure mode.
        raise L.ProviderError("ollama", f"cannot reach Ollama at {host}:{port} "
                              f"({type(e).__name__}: {e}). Is `ollama serve` running?") from e
    finally:
        conn.close()


# Helpers used by the Part A sizing probe (same data as `ollama list` / `ollama ps`)
def list_models() -> list[dict]:
    return _json_request("GET", "/api/tags").get("models", [])      # name, size (bytes on disk)


def running() -> list[dict]:
    return _json_request("GET", "/api/ps").get("models", [])        # name, size, size_vram (bytes)


def unload(model: str) -> None:
    _json_request("POST", "/api/generate", {"model": model, "keep_alive": 0, "stream": False})


class OllamaProvider(L.LLMProvider):
    name = "ollama"

    def __init__(self, model: str, options: dict | None = None, keep_alive: str = "10m",
                 timeout: float = DEFAULT_TIMEOUT):
        self.model = model
        # Fixed seed and temperature 0 so runs are comparable. (Not exposed in the shared
        # interface, same trade-off as Day 9; it is a constructor option here.)
        self.options = {"temperature": 0, "seed": 42, **(options or {})}
        # Ollama silently truncates input beyond its default context window (often 4096 tokens). Real
        # patient records can be longer, so allow raising it: OLLAMA_NUM_CTX=16384 (costs more memory).
        if os.getenv("OLLAMA_NUM_CTX"):
            self.options.setdefault("num_ctx", int(os.environ["OLLAMA_NUM_CTX"]))
        self.keep_alive = keep_alive
        self.timeout = timeout

    # ---- streaming core -------------------------------------------------------------
    def _events(self, messages, system, max_tokens) -> Iterator[dict]:
        self._validate(messages)
        # DIFFERENCE 1 (system prompt): like OpenAI, a role "system" message in the list
        # (/api/chat). There is also a top-level `system` on /api/generate, which we do not use.
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        body = {"model": self.model, "messages": msgs, "stream": True, "keep_alive": self.keep_alive,
                # max tokens lives INSIDE `options` and is called num_predict
                "options": {**self.options, "num_predict": max_tokens}}
        host, port = _endpoint()
        conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
        try:
            conn.request("POST", "/api/chat", json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise _http_error(resp.status, resp.read().decode("utf-8", "replace"))
            # DIFFERENCE 2 (response shape): NDJSON, one JSON object per line. Each carries a
            # `message.content` STRING fragment; the last has done=true plus the stats.
            for raw in resp:
                line = raw.strip()
                if not line:
                    continue
                ev = json.loads(line)
                # DIFFERENCE (errors) 3 of 3: a failure can arrive MID-STREAM as {"error": "..."}
                # after a 200 status has already been sent.
                if "error" in ev:
                    raise L.ProviderError(self.name, f"mid-stream error: {ev['error']}")
                yield ev
        except TimeoutError as e:  # socket.timeout is TimeoutError on 3.10+
            raise L.ProviderError(self.name, f"no data from Ollama for {self.timeout:.0f}s (model still "
                                  f"loading, or too big for this machine?). Raise OLLAMA_TIMEOUT if intended.") from e
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as e:
            raise L.ProviderError(self.name, f"cannot reach or read from Ollama at {host}:{port} "
                                  f"({type(e).__name__}: {e}). Is `ollama serve` running?") from e
        finally:
            conn.close()

    def stream(self, messages, system: str, max_tokens: int) -> Iterator[str]:
        """Public streaming API: yields text fragments as they arrive."""
        for ev in self._events(messages, system, max_tokens):
            piece = ev.get("message", {}).get("content", "")
            if piece:
                yield piece

    def complete(self, messages, system, max_tokens) -> L.Completion:
        t0 = time.perf_counter()
        ttft, parts, final = None, [], None
        for ev in self._events(messages, system, max_tokens):
            piece = ev.get("message", {}).get("content", "")
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                parts.append(piece)
            if ev.get("done"):
                final = ev
        if final is None:
            raise L.ProviderError(self.name, "stream ended without a final done=true message")
        latency = time.perf_counter() - t0
        # DIFFERENCE 3 (stop reason): the field is `done_reason` ("stop", "length", "load"...).
        raw = final.get("done_reason", "unknown")
        stop = {"stop": "end", "length": "max_tokens"}.get(raw, "other")
        # Usage fields: prompt_eval_count / eval_count. All durations are NANOSECONDS.
        # Reasoning models put chain-of-thought in message.thinking; we ignore it here.
        ev_n, ev_ns = final.get("eval_count", 0), final.get("eval_duration", 0)
        extra = {"load_s": final.get("load_duration", 0) / 1e9,
                 "prompt_eval_s": final.get("prompt_eval_duration", 0) / 1e9,
                 "eval_s": ev_ns / 1e9,
                 "tokens_per_s": (ev_n / (ev_ns / 1e9)) if ev_ns else None}
        return L.Completion("".join(parts), final.get("prompt_eval_count", 0), ev_n, stop, raw,
                            self.name, self.model, latency, ttft_s=ttft, extra=extra)

    def count_tokens(self, text: str) -> int:
        # Ollama has no tokenizer endpoint. Workaround: run a 1-token raw generation and read
        # prompt_eval_count, which is this model's own tokenizer. Costs one inference call and
        # loads the model. Quirk: if the prompt prefix is cached the count can come back low or
        # missing; then we fall back to a rough 4-chars-per-token estimate.
        r = _json_request("POST", "/api/generate", {"model": self.model, "prompt": text, "raw": True,
                          "stream": False, "keep_alive": self.keep_alive,
                          "options": {"num_predict": 1}}, timeout=self.timeout)
        n = r.get("prompt_eval_count")
        if n is None:
            log.warning("prompt_eval_count missing (cache hit?); estimating")
            return max(1, len(text) // 4)
        return n


def local_router(ledger=None) -> L.Router:
    """A Router that can ONLY use Ollama. secondary=None means a failed local call raises instead of
    falling back to a cloud provider, so patient data cannot leave the machine by accident.
    (Plain Router(primary="ollama") would still default to secondary="openai".)"""
    return L.Router(primary="ollama", secondary=None, ledger=ledger)


# ---- register with the Day 9 router: this is the whole "swap" ---------------------------
L.PROVIDER_CLASSES["ollama"] = OllamaProvider
L.MODEL_CONFIG["ollama"] = {"cheap": os.getenv("OLLAMA_SMALL", "llama3.2:3b"),
                            "capable": os.getenv("OLLAMA_MEDIUM", "llama3.1:8b")}
for _m in L.MODEL_CONFIG["ollama"].values():
    L.PRICES.setdefault(_m, (0.0, 0.0))  # local inference: no per-token charge (electricity not counted)
