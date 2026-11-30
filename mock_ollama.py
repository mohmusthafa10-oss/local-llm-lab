"""A MOCK of the Ollama HTTP API for testing local_client.py without Ollama. It is not Ollama and
its numbers mean nothing. Special model names trigger failures: 'busy' -> 503, 'missing*' -> 404,
'err-mid' -> error line mid-stream."""
import json, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer

TAGS = [{"name": "llama3.2:3b", "size": 2019393189}, {"name": "llama3.1:8b", "size": 4920753328}]
PS = [{"name": "llama3.2:3b", "size": 3_400_000_000, "size_vram": 3_400_000_000}]

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"   # like real Ollama: streams use chunked transfer encoding
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send(200, {"models": TAGS if self.path == "/api/tags" else PS})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        model = body.get("model", "")
        if model == "busy": return self._send(503, {"error": "server busy, please try again"})
        if model.startswith("missing"): return self._send(404, {"error": f"model '{model}' not found, try pulling it first"})
        if self.path == "/api/generate":
            return self._send(200, {"done": True, "prompt_eval_count": len(str(body.get("prompt", "")).split())})
        msgs = body["messages"]; last = [m for m in msgs if m["role"] == "user"][-1]["content"]
        words = ("mock-local: " + last).split() + ["tail"] * 5
        cap = body.get("options", {}).get("num_predict", 100)
        reason = "length" if len(words) > cap else "stop"; words = words[:cap]
        self.send_response(200); self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        def w(o):
            b = (json.dumps(o) + "\n").encode()
            self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n"); self.wfile.flush()
            if o.get("done") or "error" in o: self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        for i, t in enumerate(words):
            w({"model": model, "message": {"role": "assistant", "content": t + " "}, "done": False})
            if model == "err-mid" and i == 1:
                return w({"error": "llama runner crashed"})
            time.sleep(0.005)
        n_in = len(" ".join(m["content"] for m in msgs).split())
        w({"model": model, "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": reason,
           "total_duration": 5e7, "load_duration": 1e7, "prompt_eval_count": n_in, "prompt_eval_duration": 1e7,
           "eval_count": len(words), "eval_duration": len(words) * 1e7})

def start(port=11499):
    srv = HTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
