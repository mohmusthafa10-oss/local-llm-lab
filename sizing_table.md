| Model | Disk GB | RAM GB | VRAM GB | % on GPU | Cold TTFT s | Warm TTFT s | Tokens/s |
|---|---|---|---|---|---|---|---|
| llama3.2:3b | 2.02 | 0.59 | 2.35 | 80 | 11.47 | 2.27 | 52.6 |
| llama3.1:8b | 4.92 | 3.27 | 2.36 | 42 | 14.96 | 2.69 | 8.8 |
| qwen2.5:14b (OVERSIZED) | 8.99 | 7.68 | 2.30 | 23 | 49.63 | 3.05 | 4.2 |

Measured 2026-12-10 with Ollama 0.40.22 on Windows 11, 16.83 GB RAM and an RTX 3050 Laptop GPU with 4 GB VRAM. RAM is the Ollama process allocation outside VRAM (`ollama ps` size minus `size_vram`); it is not total system memory pressure. Warm TTFT and tokens/s are medians of three runs for 3B/8B and one run for the 14B stress case. Disk is decimal GB.

The 14B model exceeds GPU memory and spills into system RAM; it still fits in the combined memory, so it is an oversized-for-GPU stress case rather than an out-of-memory test. Its observed generation rate was 4.2 tokens/s versus 52.6 for the 3B model. The model families differ, so this is an observed workload comparison, not a controlled same-family scaling test. A live probe on 2026-12-16 showed a short 3B diagnostic at 65.5 generated tokens/s but 17.8s TTFT on its first cold call; a second warm call measured 76.9 tokens/s and 3.3s TTFT. The full refresh stalled before producing results, so the dated table above remains the recorded sizing run.

I did not complete the required beyond-total-memory run. The [qwen2.5:32b model is listed at 20 GB on disk](https://ollama.com/library/qwen2.5:32b), but putting it in an isolated D: model store required starting a second Ollama service; automatic execution review rejected that service launch as blocked by policy. The existing 14B result must not be presented as a model-too-large-for-the-whole-machine test.
