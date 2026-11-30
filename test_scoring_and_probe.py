"""Regression tests for the Day 10 bugs fixed in review. No Ollama or keys needed."""
import json, os, sys, runpy
import mock_ollama
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
mock_ollama.start(11496); os.environ["OLLAMA_HOST"] = "127.0.0.1:11496"
import compare_local_vs_hosted as C
from docs_dataset import DOCS

# --- dataset self-check: the ground truth itself scores 100% ---
assert all(all(C.score(json.dumps(d["truth"]), d["truth"])[0].values()) for d in DOCS)

t = DOCS[0]["truth"]   # age 58, 3 meds, 2 weeks
hits = lambda **kw: C.score(json.dumps({**t, **kw}), t)[0]
assert not hits(age=58.9)["age"], "58.9 must not be accepted as 58"
assert hits(age=58.0)["age"] and hits(num_medications="3")["num_medications"]
t1 = {**t, "num_medications": 1}
assert not C.score(json.dumps({**t1, "num_medications": True}), t1)[0]["num_medications"], "True must not equal 1"
none_truth = DOCS[2]["truth"]
assert not C.score(json.dumps({**none_truth, "follow_up_weeks": 0}), none_truth)[0]["follow_up_weeks"]
assert C.score(json.dumps(none_truth), none_truth)[0]["follow_up_weeks"]           # null == null

# chatty preamble: extraction still credited, but strict-format flag is False
h, strict = C.score("Here is the JSON:\n" + json.dumps(t), t)
assert all(h.values()) and strict is False
h, strict = C.score("```json\n" + json.dumps(t) + "\n```", t)
assert all(h.values()) and strict is True
assert not any(C.score("no json at all", t)[0].values())

# --- sizing probe survives an oversized model that Ollama refuses (404 in the mock) ---
sys.argv = ["sizing_probe.py", "llama3.2:3b", "--oversized", "missing-huge"]
import tempfile; os.chdir(tempfile.mkdtemp())
runpy.run_path(os.path.join(HERE, "sizing_probe.py"), run_name="__main__")
res = json.load(open("sizing_results.json"))
assert res["models"][0]["tokens_per_s"] and res["models"][1]["error"], res["models"][1]
assert "FAILED" in open("sizing_table.md").read()
print("all scoring/probe regression tests passed")
