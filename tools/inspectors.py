#!/usr/bin/env python3
"""Compare five inspector structures that all use the same score-based decision.
  bash ./nm llm-inspectors bench --run results/llm/qwen3-0.6b/<run>
For each structure it measures: inspector time per call, whether it makes the same
decisions as 'unified', whole-model speed, and cache / early-rejection counts.
Two conditions: 'eligible' (normal) and 'ineligible' (8-bit forced unavailable,
which shows what early rejection saves)."""
import argparse
from collections import defaultdict
import os
import random
import statistics

from llm_assets import DEPS, locked, log
from llm_experiment import prompts, request
from scored import load_run, run_native

KINDS = ("unified", "eager", "selective", "optimized", "cached")


def parse_stats(text):
    for line in text.splitlines():
        if line.startswith("inspector_stats"):
            f = line.split("\t")
            return {"calls": int(f[2]), "skips": int(f[3]), "hits": int(f[4]), "misses": int(f[5])}
    return {"calls": 0, "skips": 0, "hits": 0, "misses": 0}


def one_run(args, kind, requests, ineligible):
    env = {"NM_INSPECTOR": kind}
    if ineligible:
        env["NM_FORCE_INELIGIBLE"] = "1"
    cases, ops = run_native(args, "scored", requests, scored=args.scored, env=env)
    per_call = defaultdict(float)             # both projections of one place share one inspection
    for r in ops:
        per_call[r["case"], r["token"], r["layer"]] += r["prepare_us"] + r["decision_us"]
    choice = {(r["case"], r["token"], r["layer"], r["projection"]): r["selected_a8"] for r in ops}
    steps = sum(c["decode_steps"] for c in cases)
    micros = sum(c["decode_us"] for c in cases)
    return {"calls": list(per_call.values()), "choice": choice, "tps": steps * 1e6 / micros,
            "a8": sum(choice.values()) / len(choice), "stats": parse_stats(run_native.stderr)}


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def bench(args):
    rng = random.Random(args.seed)
    chosen = rng.sample(prompts()["evaluation"], args.prompts)
    requests = [request(r["id"], r["text"]) for r in chosen]
    for ineligible in (False, True):
        pooled = defaultdict(list)
        medians = defaultdict(list)
        tps = defaultdict(list)
        a8 = defaultdict(list)
        same = defaultdict(list)
        totals = defaultdict(lambda: defaultdict(int))
        for session in range(args.sessions):
            order = list(KINDS)
            rng.shuffle(order)
            results = {}
            for kind in order:
                log(f"session {session + 1}/{args.sessions}  {'ineligible' if ineligible else 'eligible'}  {kind}")
                results[kind] = one_run(args, kind, requests, ineligible)
            base = results["unified"]["choice"]
            for kind, r in results.items():
                pooled[kind] += r["calls"]
                medians[kind].append(statistics.median(r["calls"]))
                tps[kind].append(r["tps"])
                a8[kind].append(r["a8"])
                keys = base.keys() & r["choice"].keys()
                same[kind].append(sum(base[k] == r["choice"][k] for k in keys) / len(keys))
                for name, value in r["stats"].items():
                    totals[kind][name] += value
        print(f"\n=== {'INELIGIBLE (8-bit unavailable)' if ineligible else 'ELIGIBLE (normal)'} ===")
        print(f"{'inspector':10} {'median us':>9} {'p95 us':>8} {'session medians':>16} {'tokens/s':>9} "
              f"{'8-bit use':>9} {'same as unified':>16} {'skipped':>8} {'hits/misses':>12}")
        for kind in KINDS:
            m = medians[kind]
            t = totals[kind]
            print(f"{kind:10} {statistics.median(pooled[kind]):9.3f} {percentile(pooled[kind], .95):8.3f} "
                  f"{min(m):7.3f}-{max(m):<7.3f} {statistics.mean(tps[kind]):9.2f} "
                  f"{statistics.mean(a8[kind]):9.1%} {statistics.mean(same[kind]):16.2%} "
                  f"{t['skips']:8d} {t['hits']:>6d}/{t['misses']:<5d}")
    print("\nmedian us = inspector time per place per word (microseconds). "
          "same as unified = share of 8-bit/32-bit choices identical to the unified design.")


def main():
    top = argparse.ArgumentParser(description=__doc__)
    top.add_argument("command", choices=("bench",))
    top.add_argument("--run", required=True)
    top.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
    top.add_argument("--context", type=int, default=2048)
    top.add_argument("--prompts", type=int, default=36)
    top.add_argument("--sessions", type=int, default=3)
    top.add_argument("--seed", type=int, default=4533)
    args = top.parse_args()
    load_run(args)
    with locked(DEPS / "llm-run.lock"):
        if not args.scored.is_file():
            raise FileNotFoundError("Run: bash ./nm llm-scored calibrate --run ... first")
        bench(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        log(str(error))
        raise SystemExit(1)
