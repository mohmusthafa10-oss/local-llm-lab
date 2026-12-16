"""Regression tests for the second review pass. No Ollama or API keys needed."""
import os, sys, types, tempfile, json
import mock_ollama
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
mock_ollama.start(11495); os.environ["OLLAMA_HOST"] = "127.0.0.1:11495"

# --- fake `anthropic` SDK so we can see what the provider sends ---------------------------------
calls = []
class APIError(Exception): pass
class RateLimitError(APIError): pass
class _Msgs:
    reject_temp = False
    def create(self, **kw):
        calls.append(kw)
        if self.reject_temp and "temperature" in kw: raise APIError("temperature is deprecated for this model")
        blk = types.SimpleNamespace(type="text", text="ok")
        return types.SimpleNamespace(content=[blk], stop_reason="end_turn", usage=types.SimpleNamespace(input_tokens=5, output_tokens=1))
msgs = _Msgs()
fake = types.ModuleType("anthropic"); fake.APIError, fake.RateLimitError = APIError, RateLimitError
fake.Anthropic = lambda **k: types.SimpleNamespace(messages=msgs)
sys.modules["anthropic"] = fake

import llm_router as L
import local_client as LC

# 1. temperature is opt-in: Day 9 behaviour (no temperature sent) is unchanged
L.AnthropicProvider("claude-haiku-5-5").complete([{"role": "user", "content": "x"}], "", 5)
assert "temperature" not in calls[-1]
L.AnthropicProvider("claude-haiku-5-5", temperature=0).complete([{"role": "user", "content": "x"}], "", 5)
assert calls[-1]["temperature"] == 0

# 2. local_router never falls back to a cloud provider
r = LC.local_router(ledger=L.CostLedger(tempfile.mkdtemp() + "/l.csv"))
assert r.primary == "ollama" and r.secondary is None

# 3. OLLAMA_NUM_CTX reaches the request options
os.environ["OLLAMA_NUM_CTX"] = "16384"
assert LC.OllamaProvider("llama3.2:3b").options["num_ctx"] == 16384
del os.environ["OLLAMA_NUM_CTX"]; assert "num_ctx" not in LC.OllamaProvider("llama3.2:3b").options

# 4. .env is found next to llm_router.py even from another working directory
d = tempfile.mkdtemp(); os.chdir(d)
env = os.path.join(HERE, ".env")
old_env = open(env, "rb").read() if os.path.exists(env) else None
with open(env, "a", encoding="utf-8") as f: f.write("\nREVIEW_TEST_KEY=abc123\n")
try:
    os.environ.pop("REVIEW_TEST_KEY", None); L._load_dotenv(); assert os.environ["REVIEW_TEST_KEY"] == "abc123"
finally:
    if old_env is None: os.remove(env)
    else: open(env, "wb").write(old_env)

# 5. Part C preflight: registers Gemini at temperature 0; falls back when temperature is rejected
class FakeGemini:
    reject_temp = False
    def __init__(self, model, temperature=None): self.model, self.temperature = model, temperature
    def complete(self, messages, system, max_tokens):
        if self.reject_temp and self.temperature is not None:
            raise L.ProviderError("gemini", "temperature is unsupported")
        return L.Completion("ok", 5, 1, "end", "stop", "gemini", self.model, 0.1)

L.PROVIDER_CLASSES["gemini"] = FakeGemini
import compare_local_vs_hosted as C
router = L.Router(ledger=L.CostLedger(d + "/c.csv")); C.preflight(router)
assert router._providers[("gemini", "cheap")].temperature == 0
FakeGemini.reject_temp = True
router = L.Router(ledger=L.CostLedger(d + "/c2.csv")); C.preflight(router)
assert router._providers[("gemini", "cheap")].temperature is None
FakeGemini.reject_temp = False

# 6. preflight stops early (before any spend) if a local model is not pulled
L.MODEL_CONFIG["ollama"]["cheap"] = "not-pulled:1b"
try: C.preflight(L.Router(ledger=L.CostLedger(d + "/c3.csv"))); raise AssertionError("should exit")
except SystemExit as e: assert "ollama pull not-pulled:1b" in str(e)
print("all review-fix tests passed")
