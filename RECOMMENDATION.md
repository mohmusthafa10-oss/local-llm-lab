# Recommendation

Status: the evaluation has NOT been run in the environment that built this package (no network, no API keys).
Run `python eval_llm_router.py`, then `python make_report.py`. `report_draft.md` gives the per-task numbers and a
ship recommendation derived from them. Write the final ~400 word recommendation from those numbers.

## What to monitor for regressions when the model changes underneath you

Pin dated model versions where the provider offers them, and treat any alias that moves (a "latest" tag) as a
deploy you did not approve. Then watch these:

1. **Golden-set pass rate, daily.** Re-run the 10 prompts (grow it to 50+) on a schedule against the exact models
   in production. Alert on a drop of more than one prompt per task type, and page on any drop in extraction
   JSON validity, since downstream parsers break first.
2. **Stop-reason mix.** The ledger already records it. A rising `max_tokens` share means outputs got longer or,
   on OpenAI reasoning models, hidden reasoning ate the budget.
3. **Output length and token counts per task.** Mean output tokens drifting 20% is a behaviour change even when
   pass rate holds. It is also a cost change.
4. **Cost per call and cost per passing call.** A cheaper model that fails more can cost more per success.
5. **Latency p50 and p95** per provider and tier, not just the mean.
6. **Fallback rate.** If it climbs, the primary is degraded or you are being rate-limited. If it sits near zero
   for months, test the fallback path anyway, because untested failover is the one that fails.
7. **Format drift.** Fraction of responses wrapped in markdown fences, with preambles, or refusals. These are
   usually the first visible symptom of a silent model update.
8. **Shadow comparison.** Send a small sample of live traffic to the previous model version and diff outputs on
   the same inputs.
