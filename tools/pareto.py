#!/usr/bin/env python3
"""Replay saved prototype-01 traces to compare inspector rules (no model needed).
Usage: python pareto.py <results folder containing held-out-*.tsv>"""
import sys, zlib
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FLOOR = 0.99   # accuracy line: configurations below this are discarded

def load(folder, name):
    rows, case = [], None
    for line in open(Path(folder) / f"held-out-{name}.tsv"):
        f = line.rstrip("\n").split("\t")
        if f[0] == "case":
            case = f[1]
        elif f[0] == "op":
            rows.append(dict(case=case, name=name, token=f[1], point=(f[2], f[3]),
                res=float(f[7]), err=float(f[8]),
                insp=float(f[9]) + float(f[10]), a8=float(f[11]), fp=float(f[12])))
    return rows

def median(v):
    return sorted(v)[len(v) // 2]

def fit(pairs):  # least squares: error = a * residual + b
    n = len(pairs)
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    var = sum((x - mx) ** 2 for x, _ in pairs) or 1e-12
    a = sum((x - mx) * (y - my) for x, y in pairs) / var
    return a, my - a * mx

folder = sys.argv[1]
data = [r for n in ("clean", "spike", "mixed") for r in load(folder, n)]
# Split by prompt: fit on one half, test on the other half.
train = [r for r in data if zlib.crc32(r["case"].encode()) % 2 == 0]
test = [r for r in data if zlib.crc32(r["case"].encode()) % 2 == 1]

model, cost = {}, {}
for p in {r["point"] for r in train}:
    rows = [r for r in train if r["point"] == p]
    model[p] = fit([(r["res"], r["err"]) for r in rows])
    clean = [r for r in rows if r["name"] == "clean"]  # stress timings are inflated
    cost[p] = {k: median([r[k] for r in clean]) for k in ("a8", "fp", "insp")}

def evaluate(choose, inspects):
    time = base = err = 0.0
    used = 0
    for r in test:
        c, a8 = cost[r["point"]], choose(r)
        time += (c["a8"] if a8 else c["fp"]) + (c["insp"] if inspects else 0)
        base += c["fp"]
        err += r["err"] if a8 else 0.0
        used += a8
    return base / time, 1 - err / len(test), used / len(test)

def inspector(k):
    """Pick the option with the larger M = speed * accuracy**k."""
    def choose(r):
        c = cost[r["point"]]
        a, b = model[r["point"]]
        predicted = min(max(a * r["res"] + b, 0.0), 1.0)
        m_a8 = c["fp"] / (c["a8"] + c["insp"]) * (1 - predicted) ** k
        m_fp = c["fp"] / (c["fp"] + c["insp"])
        return m_a8 > m_fp
    return choose

points = {"always FP32": evaluate(lambda r: False, False),
          "always A8": evaluate(lambda r: True, False)}
for k in (1, 5, 10, 20, 40, 80, 160):
    points[f"inspector k={k}"] = evaluate(inspector(k), True)

def dominated(n):
    s, a, _ = points[n]
    return any(o[0] >= s and o[1] >= a and (o[0] > s or o[1] > a)
               for o in points.values())

print(f"{'configuration':18} speedup accuracy A8-use      M  pareto feasible")
for n, (s, a, u) in points.items():
    print(f"{n:18} {s:7.3f} {a:8.4f} {u:6.1%} {s*a:6.3f}  "
          f"{'no ' if dominated(n) else 'YES'}    {'YES' if a >= FLOOR else 'no'}")
    plt.scatter(a, s, marker="o" if not dominated(n) else "x")
    plt.annotate(n, (a, s), fontsize=7)
front = sorted((points[n][1], points[n][0]) for n in points if not dominated(n))
plt.plot(*zip(*front), "--", label="Pareto front")
plt.axvline(FLOOR, color="red", label="accuracy line")
plt.xlabel("accuracy (1 - mean relative error)")
plt.ylabel("speedup over FP32 (switching points only)")
plt.legend()
plt.savefig("pareto.png", dpi=160)
print("Saved pareto.png")
