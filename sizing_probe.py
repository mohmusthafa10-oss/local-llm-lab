"""Part A: sizing reality check. Run on YOUR machine with `ollama serve` running.

    ollama pull llama3.2:3b && ollama pull llama3.1:8b
    python sizing_probe.py llama3.2:3b llama3.1:8b --oversized <a model bigger than your RAM>

Per model: disk size (/api/tags), RAM vs VRAM in use (/api/ps, the same data as `ollama ps`),
cold and warm time-to-first-token, and generation tokens/s (eval_count / eval_duration, as Ollama
reports it). The oversized model is the deliberate failure case. WARNING: it can take many minutes
and may make the machine unresponsive. Close other apps first."""
import argparse, json, os, platform, statistics as st, subprocess, time, uuid
import llm_router as L
import local_client as LC

PROMPT = ("Explain in detail, step by step, how a hospital pharmacy verifies a medication order before "
          "dispensing it. Cover dose checks, allergies, drug interactions and documentation.")
MSG = [{"role": "user", "content": PROMPT}]

def fresh_msg():
    # Ollama reuses the cached prompt prefix between identical requests, which makes a repeated prompt's
    # time-to-first-token look far better than a real new request. A unique 1-line tag at the START
    # (the cache matches from token 0) forces full prompt processing every run. ~6 extra tokens.
    return [{"role": "user", "content": f"[request {uuid.uuid4().hex[:8]}] {PROMPT}"}]
GB = 1e9

def _windows_ram_gb():
    try:
        import ctypes
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / GB
    except Exception:
        return None


def sysinfo():
    info = {"platform": platform.platform(), "cpu_count": os.cpu_count()}
    try:
        kb = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        info.update(ram_total_gb=kb["MemTotal"] / 1e6, ram_available_gb=kb["MemAvailable"] / 1e6,
                    swap_used_gb=(kb["SwapTotal"] - kb["SwapFree"]) / 1e6)
    except OSError:
        try:
            info["ram_total_gb"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / GB  # macOS
        except Exception:
            info["ram_total_gb"] = _windows_ram_gb()  # Windows; None elsewhere (fill in by hand)
    try:
        info["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total",
                                               "--format=csv,noheader"], text=True).strip()
    except Exception:
        info["gpu"] = "none detected (on Apple Silicon memory is unified)"
    return info

def match(entries, model):
    full = model if ":" in model else model + ":latest"
    return next((m for m in entries if m.get("name") in (model, full) or m.get("model") in (model, full)), {})

def probe(model, runs, num_predict, oversized=False):
    p = LC.OllamaProvider(model, keep_alive="10m")
    disk = match(LC.list_models(), model).get("size")
    LC.unload(model); time.sleep(3)                       # force a cold start
    try:
        cold = p.complete(MSG, "", num_predict)           # includes weight loading
        ps = match(LC.running(), model)                   # snapshot while loaded
        size, vram = ps.get("size", 0), ps.get("size_vram", 0)
        warm = [p.complete(fresh_msg(), "", num_predict) for _ in range(runs)]
    finally:
        try: LC.unload(model)                             # free memory so the next probe starts clean
        except L.ProviderError: pass
    ttfts = [w.ttft_s for w in warm if w.ttft_s is not None]
    tps = [w.extra["tokens_per_s"] for w in warm if w.extra["tokens_per_s"]]
    return {"model": model, "oversized": oversized,
            "disk_gb": disk / GB if disk else None,
            "loaded_total_gb": size / GB, "vram_gb": vram / GB, "ram_gb": (size - vram) / GB,
            "pct_on_gpu": 100 * vram / size if size else None,
            "cold_ttft_s": cold.ttft_s, "cold_load_s": cold.extra["load_s"],
            "warm_ttft_s": st.median(ttfts) if ttfts else None,
            "tokens_per_s": st.median(tps) if tps else None,
            "prompt_eval_s": st.median(w.extra["prompt_eval_s"] for w in warm),
            "output_tokens": warm[0].output_tokens, "runs": runs}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+")
    ap.add_argument("--oversized"); ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    res = {"machine": sysinfo(), "models": []}
    for m in a.models:
        print("probing", m)
        try:
            res["models"].append(probe(m, a.runs, 200))
        except L.ProviderError as e:
            raise SystemExit(f"Cannot probe {m}: {e}\nIs it pulled? Run: ollama pull {m}")
        json.dump(res, open("sizing_results.json", "w"), indent=2)
    if a.oversized:
        print("probing OVERSIZED", a.oversized, "(may take a long time)")
        before = sysinfo()
        try:
            r = probe(a.oversized, 1, 64, oversized=True)
        except L.ProviderError as e:
            # Ollama often REFUSES a model that cannot fit ("requires more system memory than is
            # available"), or the call times out. That outcome is itself the answer; record it.
            print("oversized model failed:", e)
            r = {"model": a.oversized, "oversized": True, "error": str(e)[:300]}
        r["swap_used_gb_before"], r["swap_used_gb_after"] = before.get("swap_used_gb"), sysinfo().get("swap_used_gb")
        res["models"].append(r)
    json.dump(res, open("sizing_results.json", "w"), indent=2)
    f = lambda x, d=2: "n/a" if x is None else f"{x:.{d}f}"
    out = ["| Model | Disk GB | RAM GB | VRAM GB | % on GPU | Cold TTFT s | Warm TTFT s | Tokens/s |", "|---|---|---|---|---|---|---|---|"]
    for r in res["models"]:
        tag = " (OVERSIZED)" if r["oversized"] else ""
        if r.get("error"):
            out.append(f"| {r['model']}{tag} | n/a | n/a | n/a | n/a | n/a | n/a | FAILED: {r['error'][:80]} |")
            continue
        out.append(f"| {r['model']}{tag} | {f(r['disk_gb'])} | {f(r['ram_gb'])} | "
                   f"{f(r['vram_gb'])} | {f(r['pct_on_gpu'], 0)} | {f(r['cold_ttft_s'])} | {f(r['warm_ttft_s'])} | {f(r['tokens_per_s'], 1)} |")
    open("sizing_table.md", "w").write("\n".join(out)); print("\n".join(out)); print(res["machine"])

if __name__ == "__main__":
    main()
