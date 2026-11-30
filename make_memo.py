"""Part D helper: builds memo_draft.md from YOUR sizing_results.json + compare_summary.json.
Every number in the memo comes from those files. Edit the draft; do not ship it unread."""
import json, math
EXACT_TARGET, WINDOW_H, DAYS, DOCS_PER_MONTH = 0.85, 10, 22, 50_000
SUMMARY_TOKENS = 300   # ASSUMPTION: typical summary length. Replace with your own if you measure it.
sz, cmp_ = json.load(open("sizing_results.json")), json.load(open("compare_summary.json"))
models = {m["model"]: m for m in sz["models"]}
loc = {k: v for k, v in cmp_.items() if k.startswith("local")}
ok = [k for k in ("local-3B", "local-8B") if k in loc and loc[k]["exact_acc"] >= EXACT_TARGET]
pick = ok[0] if ok else max(loc, key=lambda k: loc[k]["exact_acc"])
meets = bool(ok); L_ = loc[pick]
hosted = {k: v for k, v in cmp_.items() if k.startswith("hosted")}
hbest = max(hosted, key=lambda k: hosted[k]["exact_acc"]); H = hosted[hbest]
mm = next((m for m in sz["models"] if not m["oversized"] and m["model"] == L_["model"]), None)
if mm is None or not mm.get("tokens_per_s"):
    raise SystemExit(f"sizing_results.json has no usable probe for {L_['model']!r}. Pass exactly that name to "
                     "sizing_probe.py (or set OLLAMA_SMALL/OLLAMA_MEDIUM to the names you probed).")
bad = [k for k, v in cmp_.items() if v.get("errors")]
if bad:
    raise SystemExit(f"compare_summary.json has failed calls for {bad}; those numbers are invalid. Re-run Part C first.")
big = next((m for m in sz["models"] if m["oversized"]), None)
used = mm["ram_gb"] + mm["vram_gb"]
need_gb = math.ceil(used * 1.3)
# The hospital task is SUMMARISATION. Extraction replies are ~40 tokens; summaries are far longer, so size
# capacity from measured tokens/s times an assumed summary length, not from the extraction latency.
sum_lat = mm["warm_ttft_s"] + SUMMARY_TOKENS / mm["tokens_per_s"]
hours = DOCS_PER_MONTH * sum_lat / 3600
servers = max(1, math.ceil(hours / (DAYS * WINDOW_H)))
weak = min(L_["by_field"], key=L_["by_field"].get)
n_wrong = round((1 - L_["exact_acc"]) * 20)
gap = (H["exact_acc"] - L_["exact_acc"]) * 100
monthly_h = H["cost_per_doc_usd"] * DOCS_PER_MONTH
gap_txt = (f"The gap is {gap:.0f} points." if gap > 0 else "The local model matched or beat it on this test.")
pct = lambda x: f"{x:.0%}"
oversize = (f" When I loaded {big['model']}, which does not fit this machine, generation fell to {big['tokens_per_s']:.1f} "
            f"tokens per second from {mm['tokens_per_s']:.1f}, so buy memory for the model with headroom."
            if big and big.get("tokens_per_s") else
            (f" When I tried {big['model']}, which does not fit this machine, it failed outright: {big['error'][:90]}." if big and big.get("error") else ""))
verdict = ("That clears the 85% bar I set for unattended use." if meets else
           f"That does NOT clear the {pct(EXACT_TARGET)} bar I set, so every output needs human review until it does.")
memo = f"""# Memo: on-premises LLM for patient-record processing

**To:** CTO. **Re:** 50,000 records per month, no third-party data transfer.

**Recommendation.** Run {L_['model']} on {servers} on-premises server{'s' if servers > 1 else ''}, with no route to the internet and no cloud fallback. On my 20-note extraction test it got {pct(L_['exact_acc'])} of notes fully right ({pct(L_['field_acc'])} of individual fields). The best hosted model I tried got {pct(H['exact_acc'])}. {gap_txt} {verdict} Start with a four-week shadow run in which clinicians review every output and I compare the model against their corrections before anything is trusted.

**Hardware.** On {sz['machine'].get('platform', 'my machine')} ({sz['machine'].get('gpu')}), {L_['model']} occupied {used:.1f} GB of memory and generated {mm['tokens_per_s']:.1f} tokens per second, with {mm['warm_ttft_s']:.2f}s to first token once loaded. Extraction took {L_['mean_latency_s']:.1f}s per note, but your task is summaries; assuming {SUMMARY_TOKENS} output tokens each, about {sum_lat:.0f}s per record, so 50,000 records need roughly {hours:.0f} generation hours a month. In a {WINDOW_H}-hour daily window over {DAYS} days that is {servers} server{'s' if servers > 1 else ''}. Buy at least {need_gb} GB of GPU or unified memory per server, ECC server RAM, NVMe storage and a UPS.{oversize}

**What you give up.** Frontier-level reasoning and long-document handling. Hosted models improve without any work from you; a local model stays frozen until you upgrade it. You also own patching, monitoring, uptime and model updates. Smaller models follow output-format instructions less reliably. There is no vendor support contract, and capacity is bought up front. For scale, the best hosted model would cost about ${monthly_h:,.0f} a month for 50,000 extraction calls, but it is not an option for you.

**Where the local model fails.** {n_wrong} of 20 notes had at least one wrong field, and the weakest field was {weak} ({pct(L_['by_field'][weak])} correct). My plan: validate every output (valid JSON, plausible ranges, dates inside the admission window). Send validation failures and a 5% random sample to clinician review. Re-run failures on a larger local model. Never write high-risk fields to the record without review. Re-measure error rates monthly on a ground-truth set.

**Deployment and safety.** Put the server in an isolated network segment with outbound traffic blocked at the firewall, so the privacy guarantee is enforced by the network and not by a setting someone can change. Pin the model by digest and change it only after re-running the test set, because a silent model change is a clinical risk. Log request metadata and validation outcomes, never note text. Run a second identical server as warm standby. If both are down, notes queue instead of leaving the building.

**Caveats.** I tested extraction on 20 synthetic notes, not summarisation of real records. Summarisation needs its own clinician-graded test before go-live. Twenty notes cannot separate close results, and local cost shown as zero ignores electricity, staff and hardware depreciation, and the summary length above is an assumption, not a measurement.
"""
open("memo_draft.md", "w").write(memo); print(memo); print("WORDS:", len(memo.split()))
