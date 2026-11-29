"""pass@k (k = 1, 2, 4, ...) of the final checkpoints, as JSON for the curves page.

Uses the 256-sample evals (evals/<group>_n256/step_0120.json) where they exist, else the 16-sample ones.
usage: passk_json.py RUN_ROOT  ->  prints {"k": [...], "n": {...}, "pk": {policy: [seed0, seed1, seed2]}, "never": {...}}
"""
import json, math, os, sys

R = sys.argv[1]
RUNS = ["on_s0", "on_s1", "on_s2"]
POL = {"base": ("online", 0), "online": ("online", 120), "sft_all": ("sft_chrono", 120), "sft_succ": ("sftpos_chrono", 120)}


def load(run, pol):
    g, s = POL[pol]
    for p in ([f"{R}/{run}/evals/{pol}_n256/step_0120.json", f"{R}/on_s0/evals/base_n256/step_0120.json"] if pol == "base" else
              [f"{R}/{run}/evals/{pol if pol == 'online' else g}_n256/step_0120.json"]) + [f"{R}/{run}/evals/{g}/step_{s:04d}.json"]:
        if os.path.exists(p):
            return json.load(open(p))


def pk(n, c, k):
    return 1.0 if n - c < k else 1 - math.comb(n - c, k) / math.comb(n, k)


data = {p: [load(r, p) for r in RUNS] for p in POL}
nmin = min(d["n"] for v in data.values() for d in v)
K = [k for k in (1, 2, 4, 8, 16, 32, 64, 128, 256) if k <= nmin]
out = {"k": K, "n": {p: [d["n"] for d in v] for p, v in data.items()},
       "pk": {p: [[round(sum(pk(d["n"], x["correct"], k) for x in d["rows"]) / len(d["rows"]), 4) for k in K] for d in v] for p, v in data.items()},
       "never": {p: [sum(x["correct"] == 0 for x in d["rows"]) for d in v] for p, v in data.items()}}
print(json.dumps(out))
