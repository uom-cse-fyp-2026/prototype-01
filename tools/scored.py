#!/usr/bin/env python3
"""Score-based inspector for prototype-01.
  bash ./nm llm-scored calibrate --run results/llm/qwen3-4b/<run>   (learn error line + choose k)
  bash ./nm llm-scored quality   --run ...                          (perplexity: a8 / old / scored)
  bash ./nm llm-scored timing    --run ...                          (short idle speed test)
Uses the calibration traces of the run; held-out prompts are never used to choose k."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import tempfile

from llm_assets import BINARY, DEPS, MODELS, locked, log
from llm_experiment import corpus, paired_interval, prompts, read_traces, request

KS = (1, 5, 10, 12, 14, 16, 18, 20, 25, 30, 40, 80, 160)


def run_native(args, mode, requests, stress="clean", old=None, scored=None, keep=None):
    config = MODELS[args.model]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        inputs, out = root / "requests.tsv", root / "out.tsv"
        inputs.write_text("".join("\t".join(map(str, r)) + "\n" for r in requests), encoding="ascii")
        command = [BINARY, "--model", args.deployment, "--mode", mode, "--requests", inputs,
                   "--threads", args.threads, "--context", args.context, "--stress", stress,
                   "--arch", config["gguf_architecture"], "--width", config["hidden"],
                   "--depth", config["layers"], "--layers", ",".join(map(str, config["projections"]))]
        if old:
            keys = ("layer", "projection", "peak_limit", "residual_limit", "normal_ratio", "contended_ratio")
            (root / "policy.txt").write_text("".join(
                " ".join(str(e[k]) for k in keys) + f" {int(e['enabled'])}\n" for e in old))
            command += ["--policy", root / "policy.txt"]
        if scored:
            command += ["--scored-policy", scored]
        log(f"native {mode} stress={stress} ({len(requests)} requests)")
        with out.open("w") as stream:
            result = subprocess.run(list(map(str, command)), stdout=stream, stderr=subprocess.PIPE, text=True)
        if result.returncode:
            raise RuntimeError("Native run failed:\n" + result.stderr[-800:])
        if keep:
            shutil.copy(out, keep)
        return read_traces(out)


def group(rows):
    found = defaultdict(list)
    for r in rows:
        found[r["layer"], r["projection"]].append(r)
    return found


def speeds(rows):
    """(fast, slow): FP32 kernel time divided by the 8-bit / FP32 path time, inspection included."""
    a8 = statistics.median(r["a8_us"] for r in rows)
    fp = statistics.median(r["fp32_us"] for r in rows)
    insp = statistics.median(r["prepare_us"] + r["decision_us"] for r in rows)
    return fp / (a8 + insp), fp / (fp + insp)


def fit(pairs):
    n = len(pairs)
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    var = sum((x - mx) ** 2 for x, _ in pairs) or 1e-12
    slope = sum((x - mx) * (y - my) for x, y in pairs) / var
    return slope, my - slope * mx


def load_run(args):
    run = Path(args.run)
    manifest = json.loads((run / "manifest.json").read_text())
    args.model = manifest["identity"]["model"]
    args.policy_dir = Path(manifest["policy"])
    args.old = json.loads((run / "policy.json").read_text())["rows"]
    found = sorted((DEPS / "llm-assets" / args.model).glob("*/deployment-q4.gguf"),
                   key=lambda p: p.stat().st_mtime)
    if not found:
        raise FileNotFoundError("deployment-q4.gguf not found under .deps/llm-assets")
    args.deployment = found[-1]
    args.scored = run / "scored-policy.txt"
    args.wikitext = None
    return run


def calibrate(args, run):
    seed = [request(r["id"], r["text"]) for r in prompts()["calibration"]]
    sets = {"clean": read_traces(args.policy_dir / "calibrate-normal.tsv")[1]}
    for stress in ("spike", "mixed"):
        path = args.policy_dir / f"calibrate-{stress}.tsv"
        if not path.is_file():
            run_native(args, "probe", seed, stress, keep=path)
        sets[stress] = read_traces(path)[1]
    busy = group(read_traces(args.policy_dir / "calibrate-contended.tsv")[1])
    lines, details = fit_policies(sets, busy, args.floor)
    print(f"accuracy line = {args.floor}  (calibration prompts, clean + spike + mixed)")
    print(f"{'k':>5} {'speedup':>8} {'accuracy':>9}")
    best = details["k"]
    for k, (speed, accuracy) in details["table"].items():
        print(f"{k:>5} {speed:8.3f} {accuracy:9.4f}" + ("  <== chosen" if int(k) == best else ""))
    if details["table"][str(best)][1] < args.floor:
        print("WARNING: no k reaches the accuracy line; using the most careful k")
    args.scored.write_text(lines)
    (run / "scored-policy.json").write_text(json.dumps(details, indent=2))
    print(f"\nWrote {args.scored}")


def fit_policies(sets, busy, floor):
    """Fit legacy binary scored policies from disjoint training traces."""
    everything = [r for rows in sets.values() for r in rows]
    normal = group(sets["clean"])
    points = {}
    for point, rows in group(everything).items():
        points[point] = dict(line=fit([(r["a8_residual"], r["relative_error"]) for r in rows]),
                             normal=speeds(normal[point]), busy=speeds(busy[point]))

    def evaluate(k):
        time = err = 0.0
        for r in everything:
            p = points[r["layer"], r["projection"]]
            e = min(max(p["line"][0] * r["a8_residual"] + p["line"][1], 0.0), 1.0)
            fast, slow = p["normal"]
            if fast * (1 - e) ** k > slow:
                time += 1 / fast
                err += r["relative_error"]
            else:
                time += 1 / slow
        return len(everything) / time, 1 - err / len(everything)

    table = {k: evaluate(k) for k in KS}
    feasible = [k for k in KS if table[k][1] >= floor]
    best = max(feasible, key=lambda k: table[k][0]) if feasible else KS[-1]
    lines = []
    for (layer, proj), p in sorted(points.items()):
        values = [layer, proj, repr(p["line"][0]), repr(p["line"][1]), best,
                  repr(p["normal"][0]), repr(p["normal"][1]), repr(p["busy"][0]), repr(p["busy"][1])]
        lines.append(" ".join(map(str, values)))
    return "\n".join(lines) + "\n", {
        "floor": floor, "k": best, "table": {str(k): v for k, v in table.items()},
        "points": {f"{a}.{b}": p for (a, b), p in points.items()},
    }


def quality(args, run):
    text = corpus(args)
    req = [request("wikitext", text, "corpus", prefix=256, tokens=32)]
    print("mode      perplexity")
    for name in ("a8", "adaptive", "scored"):
        cases, _ = run_native(args, name, req, old=args.old if name == "adaptive" else None,
                              scored=args.scored if name == "scored" else None)
        tokens = sum(c["scored"] for c in cases)
        if tokens != 64 * 32:
            raise ValueError("Incomplete perplexity evaluation")
        print(f"{name:9} {math.exp(sum(c['nll'] for c in cases) / tokens):.4f}")


def timing(args, run):
    evaluation = prompts()["evaluation"]
    rng = random.Random(args.seed)
    samples = []
    for category in sorted({row["category"] for row in evaluation}):
        samples.append(rng.choice([row for row in evaluation if row["category"] == category]))
    samples += rng.sample([row for row in evaluation if row not in samples], 12 - len(samples))
    modes = ("a8", "adaptive", "scored")
    time_of = {m: {} for m in modes}
    steps, a8_use = defaultdict(int), defaultdict(list)
    for session in range(args.sessions):
        order = list(modes)
        rng.shuffle(order)
        requests = [request(r["id"], r["text"], "generation-timing", "idle", tokens=64) for r in samples]
        rng.shuffle(requests)
        for mode in order:
            cases, ops = run_native(args, mode, requests, old=args.old if mode == "adaptive" else None,
                                    scored=args.scored if mode == "scored" else None)
            for c in cases:
                time_of[mode][c["case"], session] = c["decode_us"]
                steps[mode] += c["decode_steps"]
            a8_use[mode] += [r["selected_a8"] for r in ops]
    print("mode      tokens/s   A8 use")
    for m in modes:
        print(f"{m:9} {steps[m] * 1e6 / sum(time_of[m].values()):8.3f}   {sum(a8_use[m]) / len(a8_use[m]):6.1%}")
    for other in ("a8", "adaptive"):
        ratio, (low, high) = paired_interval(time_of["scored"], time_of[other], args.seed)
        print(f"scored speed / {other} speed = {ratio:.3f}  (95% CI {low:.3f} to {high:.3f}; above 1 = scored faster)")


def main():
    top = argparse.ArgumentParser(description=__doc__)
    top.add_argument("command", choices=("calibrate", "quality", "timing"))
    top.add_argument("--run", required=True, type=Path)
    top.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
    top.add_argument("--context", type=int, default=2048)
    top.add_argument("--floor", type=float, default=0.99, help="accuracy line")
    top.add_argument("--sessions", type=int, default=3)
    top.add_argument("--seed", type=int, default=4533)
    args = top.parse_args()
    run = load_run(args)
    with locked(DEPS / "llm-run.lock"):
        if args.command != "calibrate" and not args.scored.is_file():
            raise FileNotFoundError("Run calibrate first (scored-policy.txt is missing)")
        {"calibrate": calibrate, "quality": quality, "timing": timing}[args.command](args, run)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        log(str(error))
        raise SystemExit(1)
