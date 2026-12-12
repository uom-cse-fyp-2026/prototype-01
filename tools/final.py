#!/usr/bin/env python3
"""Final comparison on the chosen inspector structure (optimized): old rules vs new score,
against the original BF16 model, llama.cpp's own 4-bit path, 32-bit inputs and always 8-bit.
  bash ./nm llm-final run --run results/llm/qwen3-0.6b/<run> [--scored-policy FILE]
Measures perplexity (2,048 tokens) and decode speed (12 prompts x 64 tokens x sessions)."""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import random

from llm_assets import DEPS, locked, log
from llm_experiment import corpus, paired_interval, prompts, request
from scored import load_run, run_native

OPT = {"NM_INSPECTOR": "optimized"}
ROWS = [  # label, mode, environment, which weights
    ("original BF16", "stock", {}, "reference"),
    ("llama.cpp 4-bit (stock)", "stock", {}, "deployment"),
    ("32-bit inputs", "fp32", {}, "deployment"),
    ("always 8-bit", "a8", {}, "deployment"),
    ("old rules (optimized)", "scored", {**OPT, "NM_DECISION": "rules"}, "deployment"),
    ("new score (optimized)", "scored", {**OPT, "NM_DECISION": "score"}, "deployment"),
]


def run_row(args, row, requests):
    label, mode, env, weights = row
    deployment = args.deployment
    if weights == "reference":
        args.deployment = args.reference
    try:
        both = mode == "scored"
        return run_native(args, mode, requests, old=args.old if both else None,
                          scored=args.scored if both else None, env=env)
    finally:
        args.deployment = deployment


def main():
    top = argparse.ArgumentParser(description=__doc__)
    top.add_argument("command", choices=("run",))
    top.add_argument("--run", required=True)
    top.add_argument("--scored-policy", default=None)
    top.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
    top.add_argument("--context", type=int, default=2048)
    top.add_argument("--sessions", type=int, default=3)
    top.add_argument("--seed", type=int, default=4533)
    args = top.parse_args()
    run = load_run(args)
    if args.scored_policy:
        args.scored = Path(args.scored_policy)
    found = sorted((DEPS / "llm-assets" / args.model).glob("*/reference-bf16.gguf"), key=lambda p: p.stat().st_mtime)
    if not found or not args.scored.is_file():
        raise FileNotFoundError("Missing reference-bf16.gguf or the scored policy (run calibrate first)")
    args.reference = found[-1]
    with locked(DEPS / "llm-run.lock"):
        text = corpus(args)
        req = [request("wikitext", text, "corpus", prefix=256, tokens=32)]
        print("PERPLEXITY (lower is better; 2,048 tokens, no confidence interval)")
        for row in ROWS:
            cases, _ = run_row(args, row, req)
            tokens = sum(c["scored"] for c in cases)
            print(f"  {row[0]:26} {math.exp(sum(c['nll'] for c in cases) / tokens):.4f}")
        evaluation = prompts()["evaluation"]
        rng = random.Random(args.seed)
        samples = []
        for category in sorted({r["category"] for r in evaluation}):
            samples.append(rng.choice([r for r in evaluation if r["category"] == category]))
        samples += rng.sample([r for r in evaluation if r not in samples], 12 - len(samples))
        time_of = {row[0]: {} for row in ROWS}
        steps, a8 = defaultdict(int), defaultdict(list)
        for session in range(args.sessions):
            order = list(ROWS)
            rng.shuffle(order)
            requests = [request(r["id"], r["text"], "generation-timing", "idle", tokens=64) for r in samples]
            rng.shuffle(requests)
            for row in order:
                log(f"speed session {session + 1}/{args.sessions}: {row[0]}")
                cases, ops = run_row(args, row, requests)
                for c in cases:
                    time_of[row[0]][c["case"], session] = c["decode_us"]
                    steps[row[0]] += c["decode_steps"]
                a8[row[0]] += [o["selected_a8"] for o in ops]
        print("\nSPEED (idle CPU, 12 prompts x 64 tokens x %d sessions)" % args.sessions)
        print(f"  {'':26} {'tokens/s':>9} {'8-bit use':>10}")
        for row in ROWS:
            label = row[0]
            use = f"{sum(a8[label]) / len(a8[label]):.1%}" if a8[label] else "n/a"
            print(f"  {label:26} {steps[label] * 1e6 / sum(time_of[label].values()):9.2f} {use:>10}")
        print("\nSPEED RATIO (above 1 = first is faster; 95% CI)")
        for a, b in (("new score (optimized)", "old rules (optimized)"), ("new score (optimized)", "original BF16"),
                     ("old rules (optimized)", "original BF16"), ("new score (optimized)", "32-bit inputs"),
                     ("old rules (optimized)", "32-bit inputs"), ("new score (optimized)", "always 8-bit")):
            ratio, (low, high) = paired_interval(time_of[a], time_of[b], args.seed)
            print(f"  {a} / {b}: {ratio:.3f}  ({low:.3f} to {high:.3f})")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        log(str(error))
        raise SystemExit(1)
