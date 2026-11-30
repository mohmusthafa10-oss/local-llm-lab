"""Offline demo: no API keys, no network. Mock providers stand in for the real ones,
so you can watch tier routing, fallback and the ledger work. Not an evaluation."""
import logging
import llm_router as L

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

class Mock(L.LLMProvider):
    def __init__(self, name, model, fail=None):
        self.name, self.model, self.fail = name, model, fail
    def complete(self, messages, system, max_tokens):
        if self.fail:
            raise self.fail(self.name, "simulated outage")
        return L.Completion(f"[{self.name}/{self.model}] mock reply", 40, 12, "end", "end_turn",
                            self.name, self.model, 0.2)
    def count_tokens(self, text):
        return len(text.split())

r = L.Router(ledger=L.CostLedger("demo_ledger.csv"))
cfg = L.MODEL_CONFIG
for tier in ("cheap", "capable"):
    r.register("anthropic", tier, Mock("anthropic", cfg["anthropic"][tier]))
    r.register("openai", tier, Mock("openai", cfg["openai"][tier]))

msg = [{"role": "user", "content": "hello"}]
print("\n1) classify -> cheap tier, primary:");  print("  ", r.complete("classify", msg).text)
print("\n2) reason -> capable tier, primary:");  print("  ", r.complete("reason", msg).text)

print("\n3) primary rate-limited -> falls back to secondary:")
r.register("anthropic", "cheap", Mock("anthropic", cfg["anthropic"]["cheap"], fail=L.RateLimited))
print("  ", r.complete("extract", msg).text)

print("\nLedger written to demo_ledger.csv:"); print(open("demo_ledger.csv").read())
