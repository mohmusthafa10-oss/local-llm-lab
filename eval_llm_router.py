"""Runs 10 fixed prompts against every provider x tier. Writes eval_results.csv + eval_table.md."""
import csv, json, logging, re, statistics as st
from llm_router import MODEL_CONFIG, ProviderError, Router

logging.basicConfig(level=logging.WARNING)

def _json(text):
    # Strip markdown fences if the model added them. Applied equally to every
    # model, so it does not bias the comparison, but it is lenient on purpose.
    return json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()))

def _num(x):
    try: return float(x)
    except (TypeError, ValueError): return None

def one_word(expected):
    return lambda t: t.strip().strip(".'\"").lower() == expected

def chk_invoice(t):
    d = _json(t)
    return set(d) == {"vendor", "date", "amount"} and d["date"] == "2026-03-14" and _num(d["amount"]) == 1250

def chk_emails(t):
    d = _json(t)
    return isinstance(d, list) and set(d) == {"priya@example.com", "arjun.k@mail.org", "ops@example.in"}

def chk_weather(t):
    d = _json(t)
    return set(d) == {"city", "temperature_c", "condition"} and d["city"] == "Kochi" and _num(d["temperature_c"]) == 31

def chk_summary(t):
    return len(t.split()) <= 30 and "monsoon" in t.lower()

def chk_bullets(t):
    lines = [l for l in t.strip().splitlines() if l.strip()]
    return len(lines) == 3 and all(l.lstrip().startswith(("-", "*", "•")) for l in lines)

def answer_is(n):
    def f(t):
        m = re.findall(r"ANSWER:\s*(-?\d+)", t)
        return bool(m) and int(m[-1]) == n
    return f

PARA = ("The southwest monsoon reaches Kerala in early June and drives most of the state's yearly rain. "
        "Farmers time their paddy sowing around it, hydropower reservoirs refill, and tourism slows while "
        "Ayurveda retreats see a rise in visitors. Delays or weak monsoons raise worries about drinking "
        "water and crop yields later in the year.")

PROMPTS = [
 dict(id=1, cat="classification", prop="exactly 'negative'", check=one_word("negative"),
      p="Classify the sentiment as exactly one word: positive, negative or neutral. Text: 'The battery died after two days and support never replied.'"),
 dict(id=2, cat="classification", prop="exactly 'billing'", check=one_word("billing"),
      p="Classify this ticket as exactly one word: billing, technical or account. Ticket: 'I was charged twice this month.'"),
 dict(id=3, cat="classification", prop="exactly 'high'", check=one_word("high"),
      p="Priority, exactly one word (low, medium or high): 'Our production site has been down for 40 minutes and customers cannot check out.'"),
 dict(id=4, cat="extraction", prop="valid JSON, 3 keys, amount=1250, date=2026-03-14", check=chk_invoice,
      p="Return ONLY JSON with keys vendor, date (YYYY-MM-DD), amount (number). Text: 'Invoice from Kovalam Traders dated 2026-03-14 for a total of 1250 INR.'"),
 dict(id=5, cat="extraction", prop="JSON list of exactly the 3 emails", check=chk_emails,
      p="Return ONLY a JSON array of every email address in this text: 'Contact priya@example.com or arjun.k@mail.org; cc ops@example.in.'"),
 dict(id=6, cat="extraction", prop="valid JSON, keys city/temperature_c/condition, 31, Kochi", check=chk_weather,
      p="Return ONLY JSON with keys city, temperature_c (number), condition. Text: 'It was 31 degrees Celsius and humid in Kochi this afternoon.'"),
 dict(id=7, cat="summarisation", prop="<=30 words and mentions monsoon", check=chk_summary,
      p=f"Summarise in at most 25 words:\n\n{PARA}"),
 dict(id=8, cat="summarisation", prop="exactly 3 bullet lines", check=chk_bullets,
      p=f"Summarise as exactly 3 bullet points, one per line, each starting with '- '. No other text.\n\n{PARA}"),
 dict(id=9, cat="reasoning", prop="ends 'ANSWER: 215'", check=answer_is(215),
      p="A train leaves at 14:10 and arrives at 17:45 the same day. How many minutes is the trip? Finish with 'ANSWER: <number>'."),
 dict(id=10, cat="reasoning", prop="ends 'ANSWER: 22'", check=answer_is(22),
      p="Ravi is 4 years older than twice Meera's age. Together they are 31. How old is Ravi? Finish with 'ANSWER: <number>'."),
]

def main():
    router = Router(); rows = []
    for prov in MODEL_CONFIG:
        for tier in ("cheap", "capable"):
            for t in PROMPTS:
                row = dict(provider=prov, tier=tier, model=MODEL_CONFIG[prov][tier], id=t["id"], cat=t["cat"],
                           passed=False, latency=None, cost=None, stop="", error="", output="")
                try:
                    c = router.call(prov, tier, [{"role": "user", "content": t["p"]}], max_tokens=1024, task=f"eval{t['id']}")
                    from llm_router import estimate_cost
                    row.update(latency=c.latency_s, cost=estimate_cost(c.model, c.input_tokens, c.output_tokens),
                               stop=c.stop_reason, output=c.text[:300].replace("\n", " "))
                    try: row["passed"] = bool(t["check"](c.text))
                    except Exception: row["passed"] = False  # unparsable output = fail
                except ProviderError as e:
                    row["error"] = str(e)[:200]
                rows.append(row)
    with open("eval_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def mean(xs): xs = [x for x in xs if x is not None]; return st.mean(xs) if xs else float("nan")
    out = ["| Provider | Tier | Model | Pass rate | Mean latency (s) | Mean cost/call (USD) | Errors |",
           "|---|---|---|---|---|---|---|"]
    for prov in MODEL_CONFIG:
        for tier in ("cheap", "capable"):
            g = [r for r in rows if r["provider"] == prov and r["tier"] == tier]
            out.append(f"| {prov} | {tier} | {g[0]['model']} | {sum(r['passed'] for r in g)}/{len(g)} | "
                       f"{mean([r['latency'] for r in g]):.2f} | {mean([r['cost'] for r in g]):.5f} | {sum(bool(r['error']) for r in g)} |")
    out += ["", "| Provider | Tier | Classification | Extraction | Summarisation | Reasoning |", "|---|---|---|---|---|---|"]
    for prov in MODEL_CONFIG:
        for tier in ("cheap", "capable"):
            cells = []
            for cat in ("classification", "extraction", "summarisation", "reasoning"):
                g = [r for r in rows if r["provider"] == prov and r["tier"] == tier and r["cat"] == cat]
                cells.append(f"{sum(r['passed'] for r in g)}/{len(g)}")
            out.append(f"| {prov} | {tier} | " + " | ".join(cells) + " |")
    open("eval_table.md", "w").write("\n".join(out)); print("\n".join(out))

if __name__ == "__main__":
    main()
