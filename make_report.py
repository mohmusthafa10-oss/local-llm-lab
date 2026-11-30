"""Reads eval_results.csv (from eval_llm_router.py) and writes report_draft.md:
per-task-type numbers plus a data-driven ship recommendation. Nothing here is hardcoded
from a run; with no CSV it refuses to produce numbers."""
import csv, statistics as st, sys
from pathlib import Path

PASS_THRESHOLD = 0.90
# Which eval categories stand in for each router task type.
TASK_CATS = {"classify": ["classification"], "extract": ["extraction", "summarisation"], "reason": ["reasoning"]}

def f(x):
    try: return float(x)
    except (TypeError, ValueError): return None

def main(path="eval_results.csv"):
    if not Path(path).exists():
        sys.exit(f"{path} not found. Run eval_llm_router.py with real API keys first.")
    rows = list(csv.DictReader(open(path)))
    configs = sorted({(r["provider"], r["tier"]) for r in rows})
    out = ["# Report draft (generated from eval_results.csv)", "",
           f"Ship rule: cheapest config with pass rate >= {PASS_THRESHOLD:.0%} for the task type; "
           "cheapest qualifying config on the OTHER provider is the fallback.", "",
           "| Task type | Provider | Tier | Pass rate | Mean latency (s) | Mean cost/call (USD) |", "|---|---|---|---|---|---|"]
    stats = {}
    for task, cats in TASK_CATS.items():
        for prov, tier in configs:
            g = [r for r in rows if r["provider"] == prov and r["tier"] == tier and r["cat"] in cats]
            ok = [r for r in g if not r["error"]]
            pr = sum(r["passed"] == "True" for r in g) / len(g)   # errors count as failures
            lat = st.mean([f(r["latency"]) for r in ok if f(r["latency"]) is not None] or [float("nan")])
            cost = st.mean([f(r["cost"]) for r in ok if f(r["cost"]) is not None] or [float("nan")])
            stats[(task, prov, tier)] = (pr, lat, cost, len(g))
            out.append(f"| {task} | {prov} | {tier} | {pr:.0%} ({len(g)} prompts) | {lat:.2f} | {cost:.5f} |")
    out += ["", "## Draft recommendation", ""]
    for task in TASK_CATS:
        cand = [(k, v) for k, v in stats.items() if k[0] == task]
        good = sorted([c for c in cand if c[1][0] >= PASS_THRESHOLD], key=lambda c: c[1][2])
        if not good:
            best = max(cand, key=lambda c: c[1][0])
            out.append(f"- **{task}**: no config reaches {PASS_THRESHOLD:.0%}. Best is {best[0][1]}/{best[0][2]} "
                       f"at {best[1][0]:.0%}. Do not ship unattended; add human review or improve the prompt.")
            continue
        (_, p1, t1), v1 = good[0]
        other = [c for c in good if c[0][1] != p1]
        fb = f"fallback {other[0][0][1]}/{other[0][0][2]}" if other else "NO qualifying fallback on the other provider"
        out.append(f"- **{task}**: ship {p1}/{t1} (pass {v1[0]:.0%}, ${v1[2]:.5f}/call); {fb}.")
    out += ["", "No prompts cover the `code` task type, so it has no evidence here. Add code prompts with "
            "executable tests before routing real traffic to it.", "",
            "Sample size is 10 prompts per config (2 to 3 per task type). A 10-point gap is one prompt. "
            "Treat close calls as ties and decide on cost and latency."]
    Path("report_draft.md").write_text("\n".join(out)); print("\n".join(out))

if __name__ == "__main__":
    main(*sys.argv[1:])
