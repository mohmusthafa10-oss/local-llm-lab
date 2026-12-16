"""Part C: 20 documents x 4 models on one extraction task. Needs Ollama running + hosted API keys.
Runs configs one after another (not in parallel) so local wall-clock is not distorted by contention.
Same system prompt and settings for all four; Ollama JSON mode is NOT used so the comparison is fair."""
import csv, json, os, re, time
import llm_router as L
import local_client  # registers "ollama"
from docs_dataset import DOCS, SYSTEM, FIELDS

HOSTED = os.getenv("HOSTED_PROVIDER", "gemini")
CONFIGS = [("ollama", "cheap", "local-3B"), ("ollama", "capable", "local-8B"),
           (HOSTED, "cheap", "hosted-cheap"), (HOSTED, "capable", "hosted-capable")]

MAX_TOKENS = int(os.getenv("CMP_MAX_TOKENS", "300"))   # same for all four; raise for OpenAI reasoning models
# Local runs use temperature 0 + seed 42 (local_client.py). Hosted calls used the VENDOR DEFAULT (about 1.0),
# so the "same settings" claim was false and hosted accuracy was being measured at a disadvantage/noise.
# Now hosted also uses temperature 0. Set CMP_HOSTED_TEMPERATURE=none if a model rejects the parameter.
_t = os.getenv("CMP_HOSTED_TEMPERATURE", "0").strip().lower()
HOSTED_TEMP = None if _t in ("none", "") else float(_t)

def _strip_fences(t):
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip())

def parse(text):
    """Returns (dict | None, strict). strict=True means the WHOLE reply was one JSON object (after
    removing code fences), i.e. it obeyed 'ONLY a JSON object'. Otherwise we still try to pull out the
    first JSON object so that a chatty preamble does not zero out a correct extraction: accuracy measures
    extraction, `valid_json` separately measures format obedience."""
    t = _strip_fences(text)
    try:
        d = json.loads(t)
        return (d, True) if isinstance(d, dict) else (None, False)
    except ValueError:
        pass
    i = t.find("{")
    if i >= 0:
        try:
            d, _ = json.JSONDecoder().raw_decode(t[i:])
            if isinstance(d, dict): return d, False
        except ValueError:
            pass
    return None, False

def _is_int(v, t):
    # exact integer match only: reject bool (True == 1 in Python) and non-integral floats (58.9 != 58)
    if isinstance(v, bool): return False
    if isinstance(v, str):
        try: v = float(v)
        except ValueError: return False
    return isinstance(v, (int, float)) and v == t

def score(text, truth):
    """-> (per-field hits, strict_json_ok)"""
    d, strict = parse(text)
    if d is None:
        return {f: False for f in FIELDS}, False
    def eq(f):
        v, t = d.get(f), truth[f]
        if t is None: return v is None
        if f == "discharge_date": return v == t
        return _is_int(v, t)
    return {f: eq(f) for f in FIELDS}, strict

def preflight(router):
    """Fail BEFORE spending time/money: Ollama reachable, both local models pulled, hosted keys valid.
    Registers hosted providers with the fixed temperature."""
    try:
        have = {m["name"] for m in local_client.list_models()}
    except L.ProviderError as e:
        raise SystemExit(f"Preflight failed: {e}")
    for tier in ("cheap", "capable"):
        name = L.MODEL_CONFIG["ollama"][tier]
        if name not in have and name + ":latest" not in have:
            raise SystemExit(f"Preflight failed: Ollama model {name!r} is not pulled. Run: ollama pull {name}\n"
                             f"(pulled models: {sorted(have)}; or set OLLAMA_SMALL / OLLAMA_MEDIUM)")
    ping = [{"role": "user", "content": "Reply with the single word: ok"}]
    for tier in ("cheap", "capable"):
        model = L.MODEL_CONFIG[HOSTED][tier]
        for temp in ([HOSTED_TEMP, None] if HOSTED_TEMP is not None else [None]):
            try:
                p = L.PROVIDER_CLASSES[HOSTED](model, temperature=temp)
                p.complete(ping, "", 20)
            except L.ProviderError as e:
                if temp is not None and "temperature" in str(e).lower():
                    print(f"  warning: {model} rejected temperature={temp}; using its default. "
                          "Hosted results are then not at temperature 0 - say so in the report.")
                    continue
                raise SystemExit(f"Preflight failed for hosted {model}: {e}\nCheck the API key (.env) and model name.")
            except Exception as e:  # e.g. SDK missing
                raise SystemExit(f"Preflight failed for hosted {model}: {type(e).__name__}: {e}")
            router.register(HOSTED, tier, p)
            break
        if (HOSTED, tier) not in router._providers:
            raise SystemExit(f"Preflight failed for hosted {model}")


def main():
    router = L.Router(ledger=L.CostLedger("compare_ledger.csv"))
    preflight(router)
    rows, summary = [], {}
    for prov, tier, label in CONFIGS:
        print("running", label, L.MODEL_CONFIG[prov][tier])
        if prov == "ollama":  # untimed warm-up so model load time is not charged to doc 1
            try: router.call(prov, tier, [{"role": "user", "content": "hi"}], max_tokens=5, task="warmup")
            except L.ProviderError: pass
        t_start, cost, errs = time.perf_counter(), 0.0, 0
        for i, doc in enumerate(DOCS, 1):
            row = dict(config=label, model=L.MODEL_CONFIG[prov][tier], doc=i, latency=None, cost=0.0, error="", valid_json=False, in_tok=0, out_tok=0, stop="", output="")
            row.update({f: False for f in FIELDS})
            try:
                c = router.call(prov, tier, [{"role": "user", "content": doc["text"]}], SYSTEM, MAX_TOKENS, task=f"cmp{i}")
                hits, valid = score(c.text, doc["truth"])
                row.update(hits); row.update(valid_json=valid, in_tok=c.input_tokens, out_tok=c.output_tokens, stop=c.stop_reason, latency=c.latency_s, output=c.text[:300].replace("\n", " "),
                           cost=L.estimate_cost(c.model, c.input_tokens, c.output_tokens) or 0.0)
                cost += row["cost"]
            except L.ProviderError as e:
                row["error"] = str(e)[:200]; errs += 1
            rows.append(row)
        wall = time.perf_counter() - t_start
        if errs:
            print(f"  !! {label}: {errs}/{len(DOCS)} calls FAILED (first: {next(r['error'] for r in rows if r['config']==label and r['error'])}). "
                  "Its accuracy/cost below are NOT valid. Fix keys/model names and re-run.")
        g = [r for r in rows if r["config"] == label]
        summary[label] = dict(
            model=L.MODEL_CONFIG[prov][tier], errors=errs,
            cost_basis=("Gemini API usage x published paid-tier USD/MTok rates (2026-12-16)"
                        if prov == "gemini" else "provider-reported usage x configured PRICES"),
            temperature=(0 if prov == "ollama" else getattr(router._providers.get((prov, tier)), "temperature", None)), wall_s=wall, cost_usd=cost, cost_per_doc_usd=cost / len(DOCS),
            mean_latency_s=sum(r["latency"] for r in g if r["latency"]) / max(1, len(g) - errs),
            field_acc=sum(r[f] for r in g for f in FIELDS) / (4 * len(g)),
            exact_acc=sum(all(r[f] for f in FIELDS) for r in g) / len(g),
            json_valid=sum(r["valid_json"] for r in g) / len(g),
            by_field={f: sum(r[f] for r in g) / len(g) for f in FIELDS})
    with open("compare_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(summary, open("compare_summary.json", "w"), indent=2)
    out = ["| Setup | Model | Field acc. | Exact-doc acc. | Strict JSON | Wall-clock (s) | Cost (USD) | Errors |", "|---|---|---|---|---|---|---|---|"]
    for k, s in summary.items():
        out.append(f"| {k} | {s['model']} | {s['field_acc']:.0%} | {s['exact_acc']:.0%} | {s['json_valid']:.0%} | {s['wall_s']:.0f} | {s['cost_usd']:.4f} | {s['errors']} |")
    open("compare_table.md", "w").write("\n".join(out)); print("\n".join(out))

if __name__ == "__main__":
    main()
