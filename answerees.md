# Answers: Local versus hosted LLMs

Provider setup: Gemini is the hosted provider for the comparison. Grok is registered with `XAI_API_KEY=dummy` and was not called.

## Part A — Sizing reality check

Machine: Windows 11, 16.83 GB installed RAM, NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM. Ollama 0.40.22. The sizing prompt was held fixed: “Explain in detail, step by step, how a hospital pharmacy verifies a medication order before dispensing it. Cover dose checks, allergies, drug interactions and documentation.” The probe uses Ollama’s generation counts and duration for tokens/second, and its running-model report (`size` and `size_vram`) for memory allocation.

The full recorded run was measured on 2026-12-10. Disk sizes use decimal GB. RAM is the Ollama model allocation outside VRAM, not total system memory pressure.

| Model | Disk | RAM | VRAM | Cold TTFT | Warm TTFT | Generation rate | Warm runs |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama3.2:3b | 2.02 GB | 0.59 GB | 2.35 GB | 11.47 s | 2.27 s | 52.6 tokens/s | 3 |
| llama3.1:8b | 4.92 GB | 3.27 GB | 2.36 GB | 14.96 s | 2.69 s | 8.8 tokens/s | 3 |
| qwen2.5:14b | 8.99 GB | 7.68 GB | 2.30 GB | 49.63 s | 3.05 s | 4.2 tokens/s | 1 |

The 14B model exceeds the GPU’s 4 GB capacity and spills into system RAM. It still fits in combined RAM and VRAM, so this is a GPU-capacity stress case, not the requested beyond-total-memory test. The measured 14B rate was 4.2 tokens/s; the 3B rate was 52.6. These are different model families, so that comparison does not isolate model size as the only cause. A 32B Qwen model is listed at 20 GB on disk ([Ollama model page](https://ollama.com/library/qwen2.5:32b)), but I did not run it: launching a separate Ollama service for an isolated D: model store was rejected by execution policy (“blocked by policy”).

There is also a later 3B-only probe in `sizing_results.json`: 154.33 s cold TTFT, 2.30 s warm TTFT and 43.36 tokens/s. Two short diagnostics on the same date measured 65.5 tokens/s with 17.8 s cold TTFT, then 76.9 tokens/s and 3.3 s warm TTFT. The 2026-12-16 full refresh did not complete for all models, so the table above remains the only complete three-model run; repeatability and cold-start behavior need another full run.

## Part B — Local client and router swap

`local_client.py` connects to `http://localhost:11434`, defaults to a 900-second timeout and exposes streaming. Importing it registers `ollama` with the Day 9 `LLMProvider` interface. The calling shape remains `router.complete("classify", messages, system=..., max_tokens=...)`; using `local_client.local_router()` disables cloud fallback.

Proof: the same router call completed locally on `llama3.2:3b`, returned `Yes`, and recorded $0 per-token inference cost. `OllamaProvider.stream()` yielded the generated text. The offline streaming/router regression checks passed as well.

## Part C — Twenty-document comparison

The checkable task is extraction from 20 synthetic discharge notes: age, discharge date, number of medications at discharge, and follow-up interval. The hand-checked ground truth is in `docs_dataset.py`; scoring reports field accuracy, exact-document accuracy and strict JSON compliance.

| Setup | Model | Accuracy | Wall-clock | Benchmark cost |
|---|---|---:|---:|---:|
| Local 3B | llama3.2:3b | Not measured | Not measured | $0; batch not run |
| Local 8B | llama3.1:8b | Not measured | Not measured | $0; batch not run |
| Hosted cheap | Gemini 3.8 Flash | Not measured | Not measured | Not measured |
| Hosted capable | Gemini 4 Carbon | Not measured | Not measured | Not measured |

The Gemini 3.8 Flash preflight call passed, but the 20-document batch did not start because preflight rejected Gemini 4 Carbon with HTTP 429: the project’s free tier reports a quota limit of zero for that model. A later one-prompt check of Gemini 4 Hydrogen did not return within 80 seconds and was stopped. No `compare_results.csv` or `compare_summary.json` was produced. Therefore this assignment has no measured four-way accuracy, wall-clock or hosted token cost to report. Gemini’s [published pricing](https://ai.google.dev/gemini-api/docs/pricing) is tier-dependent; it cannot substitute for completed calls and usage data.

## Part D — Recommendation memo

**To:** Chief Technology Officer, Hospital  
**Subject:** Private processing of 50,000 patient-record summaries per month

I recommend an on-premises Ollama deployment for the first shadow phase, with no outbound route and no cloud fallback. Start with Llama 3.1 8B because it ran on the tested laptop and provides more capacity than the 3B option. I cannot recommend unattended clinical use yet: the 20-note extraction comparison did not run, so there is no measured accuracy for either local model or a hosted baseline. Have clinicians review every summary during the shadow phase, then make a production decision from a clinician-graded test on representative, de-identified records.

The 8B model occupied 5.63 GB across host RAM and VRAM in the saved probe: 3.27 GB outside GPU memory and 2.36 GB in the RTX 3050’s 4 GB VRAM. It generated 8.8 tokens per second with a 2.69-second warm time to first token. For a planning example, assume each summary is 300 output tokens. Generation plus warm first-token time is about 36.8 seconds per record. At 50,000 records, that is about 511 generation hours each month. A ten-hour daily window for 22 days provides 220 hours per server, so this estimate implies at least three workers. It excludes prompt processing, real record length, queueing, parallelism and service overhead; measure those before purchasing capacity.

The tested laptop had 16.83 GB RAM and 4 GB VRAM, which is a useful minimum reference, not a production bill of materials. I would provision each worker with at least 32 GB system RAM, an 8 GB or larger GPU, fast local NVMe storage and a standby node. This adds memory headroom and avoids relying on the CPU spill seen with the 8B model. Budget for power, cooling, backups and staff to patch and monitor the service.

Staying local means giving up access to hosted models’ larger reasoning capacity, managed scaling and vendor updates. The size test shows a practical speed tradeoff: 3B generated 52.6 tokens per second, while 8B generated 8.8. It does not establish an accuracy gap. Keep both models in the shadow evaluation and measure omissions, unsupported statements, format errors and performance on long records before selecting one.

For every output, validate the required schema, dates, medication counts and plausible ranges. Send malformed or uncertain results to a clinician; never write high-risk content directly into the record. Keep the source record alongside each draft and require a reviewer to verify every medication, allergy, date and follow-up detail. Define escalation criteria with clinical informatics, and track omissions and unsupported claims separately; a polished summary can still be dangerously incomplete. Re-run failures on a larger local model only, then retain human review if uncertainty remains. Keep an audit trail of model version and validation outcome without logging note text. If validation fails or service is unavailable, queue the work for review rather than sending records to a third party. The local per-token charge is zero, but electricity, hardware, maintenance and labor are not. Re-measure those costs and throughput during the shadow phase before approving production.
