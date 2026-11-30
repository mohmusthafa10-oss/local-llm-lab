# llm_router

One interface, two providers (Anthropic and OpenAI), tier routing by task, one-shot fallback, CSV cost ledger, and an evaluation harness.

## Files
- `demo.py`: offline demo with mock providers. `.env.example`: fake placeholder keys. There is no real key in this package.
- `llm_router.py`: interface (`LLMProvider`), two providers, `Router`, `CostLedger`. Only the provider classes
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
Model names can be overridden with ANTHROPIC_CHEAP / ANTHROPIC_CAPABLE / OPENAI_CHEAP / OPENAI_CAPABLE.

## Before you trust the numbers
- Anthropic `PRICES` were corrected on 2026-11-30 against the official pricing page (see Review fixes). OpenAI rows are still unverified.
- OpenAI model names (`gpt-5-mini`, `gpt-5`) are guesses. Override them.
- Ledger tokens come from each provider's own usage report (what you are billed on). `count_tokens()` is
  Anthropic's server endpoint and OpenAI's local tiktoken; it is for pre-flight estimates, not the ledger.
- OpenAI reasoning models count hidden reasoning tokens in output tokens and in `max_completion_tokens`.

## Provider differences handled (commented in code)
| | Anthropic | OpenAI |
|---|---|---|
| System prompt | top-level `system=` | first message, role `system` |
| Response | `content` list of typed blocks | `choices[0].message.content` string |
| Stop reason | `stop_reason` (`end_turn`, `max_tokens`) | `finish_reason` (`stop`, `length`) |
| Errors | `anthropic.RateLimitError` / `APIError` | `openai.RateLimitError` / `APIError` |
| max tokens | `max_tokens`, required | `max_completion_tokens`, optional |
| Token counter | server endpoint | local tiktoken |

All are normalised to `Completion` and `ProviderError` / `RateLimited`.

## The one feature given up: prompt caching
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

## Status: what was run, and where
Built and tested here: `local_client.py`, the router swap, all scoring and memo logic, the 20-note dataset.
**NOT run here:** Parts A, C and D numbers. The build sandbox had no Ollama, no internet, 1 CPU, 4 GB RAM
and no GPU, so nothing was measured. `mock_ollama.py` is a fake server for testing the client protocol only;
its numbers mean nothing. Every number in your final memo must come from running the scripts below on your machine.

## Install and pull
    # Linux:   curl -fsSL https://ollama.com/install.sh | sh
    # macOS/Windows: installer from https://ollama.com/download
    ollama pull llama3.2:3b
    ollama pull llama3.1:8b
    ollama pull <a model bigger than your RAM>   # for the deliberate failure test, e.g. a 32B or 70B
Model names can be overridden with OLLAMA_SMALL / OLLAMA_MEDIUM. Check `ollama list` for names you actually have.

## Run order
    python test_local_client.py                  # no Ollama needed (mock server); proves Part B
    python test_scoring_and_probe.py             # regression tests for the review fixes below
    python sizing_probe.py llama3.2:3b llama3.1:8b --oversized <big-model>   # Part A -> sizing_table.md
    python compare_local_vs_hosted.py            # Part C -> compare_table.md (needs keys in .env)
    python make_memo.py                          # Part D draft -> memo_draft.md (edit before sending)

## Part B: the swap
    import local_client                               # registers provider "ollama"
    router = Router(primary="ollama", secondary=None) # was: Router(primary="anthropic", secondary="openai")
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
