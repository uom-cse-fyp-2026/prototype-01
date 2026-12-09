#!/usr/bin/env python3
"""Replay saved prototype-01 traces: new score-based inspector vs old guard.
Usage: python pareto.py <run folder with held-out-*.tsv and policy.json>
k is chosen on one half of the prompts and reported on the other half."""
import sys, json, zlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FLOOR = 0.99                                  # accuracy line (agree with supervisor)
KS = (1, 5, 10, 12, 14, 16, 18, 20, 25, 30, 40, 80, 160)
folder = Path(sys.argv[1])

def load(name):
    rows, case = [], None
    for line in open(folder / f"held-out-{name}.tsv"):
        f = line.rstrip("\n").split("\t")
        if f[0] == "case":
            case = f[1]
        elif f[0] == "op":
            rows.append(dict(case=case, name=name, point=(int(f[2]), int(f[3])),
                peak=float(f[6]), res=float(f[7]), err=float(f[8]),
                insp=float(f[9]) + float(f[10]), a8=float(f[11]), fp=float(f[12])))
    return rows

def median(v):
    return sorted(v)[len(v) // 2]

def fit(pairs):                               # error = a * residual + b
    n = len(pairs)
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    var = sum((x - mx) ** 2 for x, _ in pairs) or 1e-12
    a = sum((x - mx) * (y - my) for x, y in pairs) / var
    return a, my - a * mx

data = [r for n in ("clean", "spike", "mixed") for r in load(n)]
half = lambda r: zlib.crc32(r["case"].encode()) % 2
A, B = [r for r in data if half(r) == 0], [r for r in data if half(r) == 1]
old = {(p["layer"], p["projection"]): p
       for p in json.load(open(folder / "policy.json"))["rows"]}

model, cost = {}, {}
for p in {r["point"] for r in A}:
    rows = [r for r in A if r["point"] == p]
    model[p] = fit([(r["res"], r["err"]) for r in rows])
    clean = [r for r in rows if r["name"] == "clean"]   # stress timings are inflated
    cost[p] = {k: median([r[k] for r in clean]) for k in ("a8", "fp", "insp")}

def inspector(k):
    def choose(r):
        c, (a, b) = cost[r["point"]], model[r["point"]]
        e = min(max(a * r["res"] + b, 0.0), 1.0)
        return c["fp"] / (c["a8"] + c["insp"]) * (1 - e) ** k > c["fp"] / (c["fp"] + c["insp"])
    return choose

def old_guard(r):
    p = old[r["point"]]
    return bool(p["enabled"] and r["peak"] <= p["peak_limit"] and r["res"] <= p["residual_limit"])

def evaluate(rows, choose, inspects):
    t = base = err = used = 0.0
    for r in rows:
        c, a8 = cost[r["point"]], choose(r)
        t += (c["a8"] if a8 else c["fp"]) + (c["insp"] if inspects else 0)
        base += c["fp"]
        err += r["err"] if a8 else 0.0
        used += a8
    return base / t, 1 - err / len(rows), used / len(rows)

policies = {"always FP32": (lambda r: False, False), "always A8": (lambda r: True, False),
            "OLD guard (limits)": (old_guard, True)}
for k in KS:
    policies[f"new k={k}"] = (inspector(k), True)

on_a = {n: evaluate(A, *v) for n, v in policies.items()}   # used to choose k
on_b = {n: evaluate(B, *v) for n, v in policies.items()}   # used to report
ok = [n for n in on_a if n.startswith("new") and on_a[n][1] >= FLOOR]
best = max(ok, key=lambda n: on_a[n][0]) if ok else None
print(f"accuracy line = {FLOOR}; k chosen on half A: {best}\n")

def dominated(n, pts):
    s, a, _ = pts[n]
    return any(o[0] >= s and o[1] >= a and (o[0] > s or o[1] > a) for o in pts.values())

print("REPORT (half B, unseen prompts)")
print(f"{'configuration':20} speedup accuracy A8-use      M  pareto feasible")
for n, (s, a, u) in on_b.items():
    mark = "  <== chosen" if n == best else ""
    print(f"{n:20} {s:7.3f} {a:8.4f} {u:6.1%} {s*a:6.3f}  "
          f"{'no ' if dominated(n, on_b) else 'YES'}    {'YES' if a >= FLOOR else 'no '}{mark}")

# How good is the decision? "unsafe" = 8-bit error above the 3% budget.
import math
def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")

pred = [min(max(model[r["point"]][0] * r["res"] + model[r["point"]][1], 0.0), 1.0) for r in B]
print(f"\nERROR PREDICTION on unseen prompts: correlation r = {pearson(pred, [r['err'] for r in B]):.3f}, "
      f"mean absolute error = {sum(abs(p - r['err']) for p, r in zip(pred, B)) / len(B):.4f}")
decisions = {"OLD guard": old_guard}
if best:
    decisions[best] = inspector(int(best.split("=")[1]))
# the new k with at least the old guard's accuracy and the highest speed (same-accuracy comparison)
old_s, old_a, _ = on_b["OLD guard (limits)"]
same = [n for n in on_b if n.startswith("new") and on_b[n][1] >= old_a]
if same:
    matched = max(same, key=lambda n: on_b[n][0])
    if matched != best:
        decisions[matched] = inspector(int(matched.split("=")[1]))
    print(f"\nSAME-ACCURACY COMPARISON: {matched} has accuracy {on_b[matched][1]:.4f} (old guard {old_a:.4f}) "
          f"and speedup {on_b[matched][0]:.3f} (old guard {old_s:.3f}), "
          f"{on_b[matched][0] / old_s - 1:+.1%} faster")
print(f"{'decision':14} {'inputs':7} {'ops':>6} {'unsafe':>7} {'false-safe':>11} {'false-fallback':>15}")
for name, choose in decisions.items():
    if choose is None:
        continue
    for kind in ("clean", "spike", "mixed"):
        rows = [r for r in B if r["name"] == kind]
        unsafe = [r for r in rows if r["err"] > 0.03]
        fs = sum(1 for r in unsafe if choose(r))
        ff = sum(1 for r in rows if r["err"] <= 0.03 and not choose(r))
        print(f"{name:14} {kind:7} {len(rows):6d} {len(unsafe):7d} {fs:11d} {ff:15d}")
print("false-safe = used 8-bit although its error was above 3%; false-fallback = used FP32 although 8-bit was fine")

# random mix of FP32 and A8 for comparison: does the inspector beat luck?
s8, a8acc, _ = on_b["always A8"]
mix = [(1 - p * (1 - a8acc), 1 / (p / s8 + (1 - p))) for p in [i / 50 for i in range(51)]]
plt.plot(*zip(*mix), ":", color="gray", label="random mix of FP32/A8")
for n, (s, a, _) in on_b.items():
    style = dict(marker="s", s=70) if "OLD" in n else dict(marker="x" if dominated(n, on_b) else "o")
    plt.scatter(a, s, label="OLD guard" if "OLD" in n else None, **style)
    if "k=" in n and n.split("=")[1] in ("1", "12", "20", "40", "160") or "always" in n or n == best:
        plt.annotate(n, (a, s), fontsize=7)
front = sorted((on_b[n][1], on_b[n][0]) for n in on_b if not dominated(n, on_b))
plt.plot(*zip(*front), "--", label="Pareto front")
plt.axvline(FLOOR, color="red", label="accuracy line")
plt.xlabel("accuracy (1 - mean relative error)")
plt.ylabel("speedup over FP32 (switching points only)")
plt.legend(fontsize=7)
plt.savefig("pareto.png", dpi=160)
print("\nSaved pareto.png")
