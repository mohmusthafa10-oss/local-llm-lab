import os, tempfile, logging
logging.basicConfig(level=logging.INFO)
import llm_router as L

class Fake(L.LLMProvider):
    def __init__(self, name, model, fail=None): self.name, self.model, self.fail = name, model, fail
    def complete(self, messages, system, max_tokens):
        if self.fail: raise self.fail(self.name, "boom")
        return L.Completion("negative", 20, 3, "end", "end_turn", self.name, self.model, 0.1)
    def count_tokens(self, text): return len(text.split())

d = tempfile.mkdtemp(); led = L.CostLedger(os.path.join(d, "l.csv"))
r = L.Router(ledger=led)
r._providers[("anthropic","cheap")] = Fake("anthropic","claude-haiku-5-5", fail=L.RateLimited)
r._providers[("openai","cheap")] = Fake("openai","gpt-5-mini")
r._providers[("anthropic","capable")] = Fake("anthropic","claude-sonnet-5-5")
c1 = r.complete("classify", [{"role":"user","content":"x"}])      # should fall back
c2 = r.complete("reason", [{"role":"user","content":"x"}])        # should stay on primary
assert c1.provider == "openai" and c2.provider == "anthropic"
try: r.complete("poetry", [{"role":"user","content":"x"}]); assert False
except ValueError as e: print("ok:", e)
try: L.LLMProvider._validate([{"role":"system","content":"x"}]); assert False
except ValueError: print("ok: system role rejected")
print(open(os.path.join(d,"l.csv")).read())
