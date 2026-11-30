"""Offline tests: local_client against the mock server, plus the Day 9 router swap proof."""
import os, tempfile
import mock_ollama
srv = mock_ollama.start(11499)
os.environ["OLLAMA_HOST"] = "127.0.0.1:11499"
import llm_router as L
import local_client as LC          # importing this registers the "ollama" provider

msg = [{"role": "user", "content": "classify this ticket please"}]
p = LC.OllamaProvider("llama3.2:3b")
c = p.complete(msg, "be brief", 100)
assert c.text.startswith("mock-local:") and c.stop_reason == "end" and c.ttft_s is not None and c.output_tokens > 3
assert c.extra["tokens_per_s"] and abs(c.extra["tokens_per_s"] - 100) < 1       # mock: 10ms/token
chunks = list(p.stream(msg, "", 100)); assert len(chunks) > 3
assert p.complete(msg, "", 4).stop_reason == "max_tokens"
assert p.count_tokens("one two three") == 3
assert LC.list_models()[0]["size"] > 0 and LC.running()[0]["size_vram"] > 0
for model, exc in [("missing-x", L.ProviderError), ("busy", L.RateLimited), ("err-mid", L.ProviderError)]:
    try: LC.OllamaProvider(model).complete(msg, "", 100); raise SystemExit(f"{model}: expected error")
    except exc as e: assert type(e) is exc, (model, type(e)); print("ok:", model, "->", type(e).__name__)
os.environ["OLLAMA_HOST"] = "127.0.0.1:11498"   # nothing listens here
try: LC.OllamaProvider("llama3.2:3b").complete(msg, "", 10); raise SystemExit("expected conn error")
except L.ProviderError as e: print("ok: connection refused ->", str(e)[:60])
os.environ["OLLAMA_HOST"] = "127.0.0.1:11499"

# ---- the swap: identical calling code, two routers ---------------------------------------
def calling_code(router):                       # never changes
    c = router.complete("classify", msg, system="Reply briefly", max_tokens=50)
    return c.provider, c.model, c.text.strip()

class HostedFake(L.LLMProvider):
    name = "anthropic"
    def __init__(self): self.model, self.calls = "claude-haiku-5-5", 0
    def complete(self, m, s, n): self.calls += 1; return L.Completion("hosted reply", 9, 2, "end", "end_turn", self.name, self.model, 0.1)
    def count_tokens(self, t): return 1

d = tempfile.mkdtemp()
hosted = HostedFake()
r1 = L.Router(primary="anthropic", secondary=None, ledger=L.CostLedger(d + "/a.csv")); r1.register("anthropic", "cheap", hosted)
r2 = L.Router(primary="ollama", secondary=None, ledger=L.CostLedger(d + "/b.csv"))
print(calling_code(r1)); print(calling_code(r2))
assert calling_code(r2)[0] == "ollama" and "0.000000" in open(d + "/b.csv").read()   # zero cost for local

# no-cloud-fallback guarantee: local down + secondary=None => raises, hosted never called
os.environ["OLLAMA_HOST"] = "127.0.0.1:11498"
r3 = L.Router(primary="ollama", secondary=None, ledger=L.CostLedger(d + "/c.csv")); r3.register("anthropic", "cheap", hosted)
try: calling_code(r3); raise SystemExit("should have raised")
except L.ProviderError: assert hosted.calls == 1, "hosted must not be called"   # 1 = only from r1 above
print("all local_client tests passed")
