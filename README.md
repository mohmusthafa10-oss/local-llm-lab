# llm_router

One provider interface for Gemini, Grok, Anthropic, OpenAI, and Ollama, with task-based tier routing,
one-shot fallback, a CSV cost ledger, and evaluation harnesses.

## Files
- `demo.py`: offline demo with mock providers. `.env.example`: fake placeholder keys. There is no real key in this package.
- `llm_router.py`: interface (`LLMProvider`), four hosted providers, `Router`, `CostLedger`. Only the provider classes
  import vendor SDKs, and they do it lazily inside `__init__`.
- `eval_llm_router.py`: 10 fixed prompts x 2 providers x 2 tiers (40 calls). Writes `eval_results.csv`, `eval_table.md`.
- `make_report.py`: turns `eval_results.csv` into per-task numbers and a draft ship recommendation.
- `offline_test.py`: no-network test of routing, fallback, ledger and input validation using a fake provider.
- `RECOMMENDATION.md`: regression-monitoring plan, and instructions for the final recommendation.

## Run
    pip install -r requirements.txt
    python demo.py                  # no keys needed: mock providers show routing, fallback, ledger
    python offline_test.py          # no keys needed

    cp .env.example .env            # then paste your real keys (or export them as env vars)
    python llm_router.py            # one live call through the router
    python eval_llm_router.py       # 40 live calls
    python make_report.py

Config lives at the top of `llm_router.py`: `TIER_BY_TASK`, `MODEL_CONFIG`, `PRICES`.
Set `GEMINI_API_KEY` for the hosted benchmark. Grok uses `XAI_API_KEY=dummy` and is registered but not called.
Model names can be overridden with `GEMINI_CHEAP` / `GEMINI_CAPABLE` or other provider-specific variables.

## Before you trust the numbers
- Gemini paid-tier prices use the rates published for 2026-12-16; Gemini 3.8 Flash rates change on 2027-01-01.
- Anthropic prices were checked against its official pricing page on 2026-11-30. OpenAI rows remain unverified.
- OpenAI model names (`gpt-5-mini`, `gpt-5`) are guesses. Override them.
- Ledger tokens come from each provider's own usage report (what you are billed on). `count_tokens()` is
  Anthropic's server endpoint and OpenAI's local tiktoken; it is for pre-flight estimates, not the ledger.
- OpenAI reasoning models count hidden reasoning tokens in output tokens and in `max_completion_tokens`.

## Provider differences handled (commented in code)
| | Gemini | Grok | Anthropic | OpenAI |
|---|---|---|---|---|
| System prompt | `system_instruction` | first message, role `system` | top-level `system=` | first message, role `system` |
| Response | streamed response chunks | `choices[0].message.content` | `content` list of typed blocks | `choices[0].message.content` |
| Usage | response metadata, including thinking tokens | prompt/completion usage | input/output usage | prompt/completion usage |
| Token counter | Gemini API endpoint | local tiktoken | server endpoint | local tiktoken |

All are normalised to `Completion` and `ProviderError` / `RateLimited`.

## Prompt caching
Anthropic needs explicit `cache_control` markers on content blocks; OpenAI caches by prefix automatically.
`complete(messages, system, max_tokens)` takes plain strings, so it cannot express cache breakpoints without
leaking provider-shaped content blocks into callers. Consequence: Anthropic calls never use explicit caching,
and the ledger cannot price cache reads, so it overstates cost on workloads with long repeated prefixes.
If that matters, add an optional `cache_prefix: bool` that Anthropic honours and OpenAI ignores.

## Known limits
- Fallback triggers on any `ProviderError`, including non-retryable 400s, which will simply fail twice.
- The eval is 10 prompts per config. Differences of one prompt are noise.
- No prompts cover the `code` task type.


---
# Day 10: local models with Ollama

## Status
The saved sizing results are from this Windows laptop (measured 2026-12-10). The current live re-probe showed
an unusually slow first-token delay, so those prior measurements are retained and the slowdown is recorded
separately. The 14B model was too large for GPU memory but did fit in system RAM; the 32B over-total-memory
test is blocked because the isolated Ollama service launch was rejected by execution policy. The Gemini
comparison needs `GEMINI_API_KEY` in `.env`; it has not run yet. `mock_ollama.py` is only for testing the
local client protocol; its output is not a measurement.

## Install and pull
    # Linux:   curl -fsSL https://ollama.com/install.sh | sh
    # macOS/Windows: installer from https://ollama.com/download
    ollama pull llama3.2:3b
    ollama pull llama3.1:8b
Model names can be overridden with OLLAMA_SMALL / OLLAMA_MEDIUM. Check `ollama list` for names you actually have.

## Run order
    python test_local_client.py                  # no Ollama needed (mock server); proves Part B
    python test_scoring_and_probe.py             # regression tests for the review fixes below
    python test_review_fixes.py                  # regression tests for review pass 2 (no keys needed)
    python sizing_probe.py llama3.2:3b llama3.1:8b --oversized qwen2.5:14b # Part A -> sizing_table.md
    python compare_local_vs_hosted.py            # Part C -> compare_table.md (needs GEMINI_API_KEY)
    python make_memo.py                          # Part D draft -> memo_draft.md (edit before sending)

## Part B: the swap
    import local_client                               # registers provider "ollama"
    router = Router(primary="ollama", secondary=None) # same complete() call as the Day 9 router
    router.complete("classify", messages, system=..., max_tokens=...)   # calling code is unchanged
`secondary=None` is new: it disables fallback, so a failed local call raises instead of silently sending data
to a cloud provider. Use it for anything containing patient data. `Completion` gained two optional fields
(`ttft_s`, `extra`); existing code is unaffected.

## Ollama differences handled (commented in local_client.py)
System prompt = a `system` message (like OpenAI); response = NDJSON stream of string fragments; stop reason =
`done_reason`; errors = HTTP status + JSON `{"error"}`, OR an error line mid-stream, OR connection refused when
the server is not running; max tokens = `options.num_predict`; durations are nanoseconds; `count_tokens` has no
endpoint (1-token raw generation workaround, cache quirk noted in code).

## Measurement caveats
- Cold TTFT includes loading weights from disk; warm TTFT is the median of 3 runs after loading.
- Tokens/s is Ollama's own eval_count / eval_duration, generation only. Wall-clock in Part C includes prompt
  processing and HTTP overhead. Local models get one untimed warm-up call.
- JSON mode is deliberately NOT used so all four models face the same prompt.
- 20 documents is small; differences of 1 or 2 documents are noise. The documents are synthetic.
- Cost of local inference is shown as 0. Electricity, hardware and staff are not counted.
- The memo covers EXTRACTION accuracy. The hospital task is summarisation, which needs its own clinician-graded test.
- Gemini cost is computed from API-reported usage at published paid-tier token rates; check your billing tier for the invoiced total.


## Review fixes (what was wrong, and what changed)
1. **Stale hosted prices (`llm_router.py`).** Haiku 5.5 was $1.00/$5.00 and Sonnet 5.5 $3.00/$15.00 per MTok (old-generation
   rates). Official pricing page: Haiku 5.5 = $0.10/$0.50 (prompts up to 100k tokens), Sonnet 5.5 = $2/$10. Part C cost was
   10x too high for Haiku. OpenAI rows/names remain unverified; the comment says so.
2. **Scorer accepted wrong answers (`compare_local_vs_hosted.py`).** `int(float(v))` counted 58.9 as 58, and `True` as 1.
   Now exact-integer match, bools rejected.
3. **Format and accuracy were conflated.** One line of preamble zeroed all four fields. Now the first JSON object is
   extracted for accuracy, and `Strict JSON` reports separately whether the reply was ONLY JSON.
4. **Failed hosted calls looked like 0% accuracy.** Errors now print a loud warning, and `make_memo.py` refuses to run on them.
5. **`sizing_probe.py`:** models are unloaded after each probe (the 3B/8B stayed resident while the next one loaded);
   the oversized probe no longer crashes the script when Ollama refuses to load it (the refusal is recorded as the
   result); results JSON is written after each model; warm-TTFT runs use a unique prompt tag so Ollama's prompt cache
   does not flatter them.
6. **`local_client.py`:** a read timeout is no longer reported as "is `ollama serve` running?".
7. **`make_memo.py`:** the memo cited "monthly cost figures" it never stated; now projects hosted cost per month. Hardware is sized from
   measured tokens/s x an assumed 300-token summary (the hospital task is summarisation, not 40-token extraction).
   Clear errors instead of TypeError when model names do not match.
8. **`mock_ollama.py`** now uses HTTP/1.1 chunked streaming like real Ollama, so tests exercise the real read path.


## Review pass 2 (what was wrong, and what changed)
1. **"Same settings for all four" was false.** Local used temperature 0 + seed 42; hosted used the vendor default (~1.0).
   `AnthropicProvider` / `OpenAIProvider` now take an optional `temperature` (default None = unchanged Day 9 behaviour);
   Part C sets hosted to 0 (`CMP_HOSTED_TEMPERATURE=none` to opt out). If a model rejects the parameter, Part C falls back
   to its default and prints a warning, which you must then state in your report.
2. **Part C failed late and expensively.** New `preflight()`: Ollama reachable, both local models pulled, hosted keys and
   model names valid, all checked with a 20-token call before the 80 real calls start.
3. **`.env` was only read from the current folder**, so running from elsewhere silently lost the keys. Now also read from
   next to `llm_router.py`.
4. **Easy to leak patient data by accident:** `Router(primary="ollama")` still defaults to `secondary="openai"`.
   `local_client.local_router()` returns a router with no fallback.
5. **Silent input truncation:** Ollama cuts input at its default context window. `OLLAMA_NUM_CTX` now raises it.
6. **`sizing_probe.py`:** detects RAM on Windows; a model that is not pulled gives an `ollama pull` hint, not a traceback.
7. **`make_memo.py`:** guards a missing warm-TTFT; caveat now says input length (not just summary length) is assumed.
   Memo stays about 500 words.
Verified OK, no change needed: all 20 ground-truth rows (re-derived by hand), Anthropic prices (Haiku 5.5 $0.10/$0.50,
Sonnet 5.5 $2/$10, checked 2026-12-09).
