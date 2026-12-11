#!/usr/bin/env python3
"""Run the shared native adaptive-LLM protocol on one catalog model."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from llm_assets import BINARY, DEPS, MODELS, ROOT, atomic_json, locked, log, prepare, sha_file

MODES = ("stock", "a8", "fp32", "activation", "adaptive")
CONDITIONS = ("idle", "contended", "transition")
OP_FIELDS = ("token", "layer", "projection", "selected_a8", "hardware", "peak_rms",
             "a8_residual", "relative_error", "prepare_us", "decision_us", "a8_us", "fp32_us")
MP_FIELDS = ("token", "layer", "projection", "precision", "hardware", "peak_rms", "weight_error",
             "activation_error", "joint_error", "prepare_us", "decision_us", "dispatch_us", "kernel_us",
             "switched", "resident_variant_bytes", "fallback", "predicted_error")
MP_DECISION_FIELDS = ("previous_precision", "feature_us", "fallback_reason", "loaded_mask", "calibrated_mask",
                      "eligible_mask", "unloaded_mask", "no_policy_mask", "out_of_range_mask", "error_budget_mask")
MP_FEATURE_FIELDS = ("a8_residual", "residual_us", "transition_penalty_us", "exclusive_dispatch_us",
                     "projection_wall_us", "residual_quant_us")
RESULT_FIELDS = ("prefill_us", "ttft_us", "decode_steps", "decode_us", "step_p50_us", "step_p95_us",
                 "peak_rss_bytes", "monitor_us", "scored", "nll")


class SingleModel(argparse.Action):
    def __call__(self, parser, namespace, value, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error("specify exactly one --model")
        setattr(namespace, self.dest, value)


def parser():
    top = argparse.ArgumentParser(description=__doc__)
    choices = top.add_subparsers(dest="command", required=True)
    for command in ("run", "generate"):
        sub = choices.add_parser(command)
        sub.add_argument("--model", choices=MODELS, required=True, action=SingleModel)
        sub.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
        sub.add_argument("--context", type=int, default=2048)
        if command == "generate":
            sub.add_argument("--prompt", required=True)
            sub.add_argument("--max-new-tokens", type=int, default=64)
        else:
            sub.add_argument("--results", type=Path)
            sub.add_argument("--wikitext", type=Path, help="override the default WikiText-2 raw test corpus")
            sub.add_argument("--memory-budget-mib", type=int, default=8192)
            sub.add_argument("--seed", type=int, default=4533)
    return top


def identity(args, assets):
    cpu_lines = (Path("/proc/cpuinfo").read_text(encoding="utf-8").split("\n\n")[0]).splitlines()
    cpu = {line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip()
           for line in cpu_lines if ":" in line and line.split(":", 1)[0].strip() in {"model name", "flags"}}
    return {"model": args.model, "configuration": MODELS[args.model], "assets": assets,
            "binary_sha256": sha_file(BINARY), "cpu": cpu, "machine": os.uname().machine,
            "affinity": sorted(os.sched_getaffinity(0))[:args.threads], "threads": args.threads,
            "context": args.context, "policy_schema": 1,
            "prompt_suite_sha256": sha_file(ROOT / "examples/prompt_suite.jsonl")}


def prompts():
    data = (ROOT / "examples/prompt_suite.jsonl").read_text(encoding="utf-8")
    return {key: [row for row in map(json.loads, data.splitlines()) if row["split"] == key]
            for key in ("calibration", "evaluation")}


def atomic_tsv(path, rows, fields):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as output:
        temp = Path(output.name)
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        writer.writerows(rows)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def request(case, text, task="trace", condition="idle", prefix=0, tokens=16):
    if not case or any(char in case for char in "\r\n\t") or not text.strip():
        raise ValueError("Request ID and text must be nonempty")
    return case, task, condition, prefix, tokens, text.encode("utf-8").hex()


def native(args, directory, label, model_path, mode, requests, *, layers=None, stress="clean", policy=None,
           scored_policy=None, extra=()):
    directory.mkdir(parents=True, exist_ok=True)
    config = MODELS[args.model]
    layers = config["projections"] if layers is None else layers
    output = directory / f"{label}.tsv"
    pending = directory / f"{label}.partial"
    manifest = directory / f"{label}.json"
    monitoring = getattr(args, "cpu_settings", None)
    activity_path = directory / f"{label}-cpu.json"
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        root = Path(temporary)
        inputs = root / "requests.tsv"
        with inputs.open("w", encoding="ascii") as stream:
            for row in requests:
                stream.write("\t".join(map(str, row)) + "\n")
        command = [BINARY, "--model", model_path, "--mode", mode, "--requests", inputs,
                   "--threads", args.threads, "--context", args.context, "--stress", stress,
                   "--arch", config["gguf_architecture"], "--width", config["hidden"],
                   "--depth", config["layers"], "--layers", ",".join(map(str, layers))]
        if config.get("all_layers") and layers == config["projections"]:
            command.extend(["--all-layers", 1])
        if policy is not None:
            numeric = root / "policy.txt"
            with numeric.open("w", encoding="ascii") as stream:
                for entry in policy:
                    keys = ("layer", "projection", "peak_limit", "residual_limit", "normal_ratio", "contended_ratio")
                    stream.write(" ".join(str(entry[key]) for key in keys) + f" {int(entry['enabled'])}\n")
            command.extend(["--policy", numeric])
        command.extend(extra)
        if scored_policy is not None:
            command.extend(["--scored-policy", scored_policy])
        payload = inputs.read_bytes() + json.dumps(policy, sort_keys=True).encode()
        if scored_policy is not None:
            payload += scored_policy.read_bytes()
        if extra:
            payload += json.dumps(list(map(str, extra))).encode()
            if "--multi-policy" in extra:
                payload += Path(extra[extra.index("--multi-policy") + 1]).read_bytes()
        signature = hashlib.sha256(payload).hexdigest()
        expected = {"requests_and_policy": signature, "mode": mode, "stress": stress,
                    "model": str(model_path), "layers": layers}
        if monitoring:
            expected.update(experiment=args.policy_key, cpus=args.cpus)
        if output.is_file() and manifest.is_file():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            trace_digest = saved.pop("trace_sha256", None)
            if saved == expected and (not monitoring or (
                    activity_path.is_file() and
                    json.loads(activity_path.read_text(encoding="utf-8"))["attempts"][-1]["accepted"] and
                    sha_file(output) == trace_digest)):
                return read_traces(output)
        log(f"{args.model} {label} ({len(requests)} requests)")
        with pending.open("w", encoding="utf-8") as stream, (directory / f"{label}.log").open("w") as errors:
            if monitoring:
                from experiment_cpu import monitored_run
                result = monitored_run(args, command, stream, errors, activity_path)
            else:
                result = subprocess.run(list(map(str, command)), stdout=stream, stderr=errors)
        if result.returncode:
            details = (directory / f"{label}.log").read_text(encoding="utf-8", errors="replace").splitlines()
            raise RuntimeError(f"Native run {label} failed ({result.returncode})\n" + "\n".join(details[-12:]))
        parsed = read_traces(pending)
        expected_results = sum(64 if item[1] == "corpus" else int(item[1][7:]) if item[1].startswith("corpus-")
                               else 1 for item in requests)
        if len(parsed[0]) != expected_results:
            raise RuntimeError(f"{label} returned {len(parsed[0])}/{expected_results} cases")
        pending.replace(output)
        if monitoring:
            expected["trace_sha256"] = sha_file(output)
        atomic_json(manifest, expected)
        return parsed


def read_traces(path):
    cases, operations = [], []
    current = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            kind, *row = line.rstrip("\r\n").split("\t")
            if kind == "case":
                current = {"case": row[0], "condition": row[1], "prefix": int(row[2])}
                steps, details = [], {}
            elif kind == "op" and current is not None and len(row) == len(OP_FIELDS):
                numbers = [int(value) for value in row[:5]] + [float(value) for value in row[5:]]
                operations.append({**current, **dict(zip(OP_FIELDS, numbers))})
            elif kind == "mp" and current is not None and len(row) in (
                    len(MP_FIELDS), len(MP_FIELDS + MP_DECISION_FIELDS),
                    len(MP_FIELDS + MP_DECISION_FIELDS + MP_FEATURE_FIELDS)):
                values = [int(value) for value in row[:3]] + [row[3], int(row[4])]
                values += [float(value) for value in row[5:13]]
                values += [int(value) for value in row[13:16]] + [float(row[16])]
                if len(row) > len(MP_FIELDS):
                    values += [row[17], float(row[18]), row[19]] + [int(value) for value in row[20:27]]
                    values += [float(value) for value in row[27:]]
                operations.append({**current, **dict(zip(MP_FIELDS + MP_DECISION_FIELDS + MP_FEATURE_FIELDS, values))})
            elif kind == "step" and current is not None and len(row) == 5:
                token, phase, busy = map(int, row[:3])
                if token != len(steps):
                    raise ValueError(f"Nonsequential decode steps in {path}")
                steps.append(dict(token=token, phase=phase, controlled_contended=bool(busy),
                                  monotonic_s=float(row[3]), decode_us=float(row[4])))
            elif kind == "case-detail" and current is not None and len(row) == 2:
                details = {"end_to_end_us": float(row[0]), "token_fingerprint": row[1]}
            elif kind == "result" and current is not None and len(row) == len(RESULT_FIELDS) + 2:
                if current["case"] != row[0]:
                    raise ValueError(f"Mismatched native case in {path}")
                numbers = list(map(float, row[1:-1]))
                if details and len(steps) != int(numbers[2]):
                    raise ValueError(f"Incomplete token latency trace in {path}")
                cases.append({**current, **dict(zip(RESULT_FIELDS, numbers)), "text_hex": row[-1],
                              **({"steps": steps, **details} if details else {})})
                current = None
            else:
                raise ValueError(f"Invalid native record in {path}")
    if current is not None or not cases:
        raise ValueError(f"Incomplete trace {path}")
    return cases, operations


def cost_ratio(rows):
    if not rows:
        return 0.0
    fp32 = statistics.median(row["fp32_us"] for row in rows)
    if fp32 <= 0:
        return 0.0
    return statistics.median(row["a8_us"] + row["prepare_us"] + row["decision_us"] for row in rows) / fp32


def fit_guard(rows, contended):
    quantiles = (0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .975, .99, 1)
    def candidates(key):
        values = sorted(row[key] for row in rows)
        return sorted({values[round((len(values)-1) * q)] for q in quantiles})
    best_count = 0
    peak_limit = residual_limit = 0.0
    for peak in candidates("peak_rms"):
        for residual in candidates("a8_residual"):
            accepted = [row for row in rows if row["peak_rms"] <= peak and row["a8_residual"] <= residual]
            if len(accepted) > best_count and all(row["relative_error"] <= .03 for row in accepted):
                best_count, peak_limit, residual_limit = len(accepted), peak, residual
    return {"enabled": best_count >= 32, "calibration_accepts": best_count,
            "peak_limit": peak_limit, "residual_limit": residual_limit,
            "normal_ratio": cost_ratio(rows), "contended_ratio": cost_ratio(contended)}


def group_ops(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["layer"], row["projection"]].append(row)
    return groups


def frozen_policy(args, settings, gguf, cache, calibration):
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:24]
    directory = cache / key
    with locked(directory / "policy.lock"):
        path = directory / "policy.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["identity"] != settings:
                raise ValueError("Frozen policy identity does not match this run")
            return data, directory
        seed = [request(row["id"], row["text"]) for row in calibration]
        binary = [BINARY, "--self-test"]
        subprocess.run(list(map(str, binary)), check=True)
        native(args, directory, "validate-block-0", gguf, "probe", seed[:1], layers=[0])
        cases, baseline = native(args, directory, "calibrate-normal", gguf, "probe", seed)
        _, busy = native(args, directory, "calibrate-contended", gguf, "probe",
                         [request(row["id"], row["text"], condition="contended") for row in calibration])
        parallel_cases, parallel = native(args, directory, "compare-parallel-inspection",
                                          gguf, "parallel-probe", seed[:12])
        compared = {r[0] for r in seed[:12]}
        single_us = statistics.median(row["prepare_us"] for row in baseline if row["case"] in compared)
        parallel_us = statistics.median(row["prepare_us"] for row in parallel)
        busy_groups = group_ops(busy)
        rows = [{"layer": layer, "projection": projection, **fit_guard(group, busy_groups[layer, projection])}
                for (layer, projection), group in sorted(group_ops(baseline).items())]
        expected = 2 * len(MODELS[args.model]["projections"])
        if len(rows) != expected or any(len(group) != 16 * len(calibration) for group in group_ops(baseline).values()):
            raise ValueError(f"Missing calibration projections or samples (expected {expected} projections)")
        data = {"identity": settings, "rows": rows, "relative_error_budget": .03,
                "inspection_comparison_us": {
                    "single_simd": single_us, "ggml_workers": parallel_us,
                    "single_simd_decode_step": statistics.median(
                        row["decode_us"] / row["decode_steps"] for row in cases if row["case"] in compared),
                    "ggml_workers_decode_step": statistics.median(
                        row["decode_us"] / row["decode_steps"] for row in parallel_cases)}}
        atomic_json(path, data)
        return data, directory


def guard_results(operations, policy):
    thresholds = {(row["layer"], row["projection"]): row for row in policy}
    count = defaultdict(int)
    for row in operations:
        entry = thresholds[row["layer"], row["projection"]]
        safe = row["relative_error"] <= .03
        accepts = (entry["enabled"] and row["peak_rms"] <= entry["peak_limit"] and
                   row["a8_residual"] <= entry["residual_limit"])
        count["observations"] += 1
        count["safe"] += int(safe)
        count["accepted"] += int(accepts)
        count["false_safe"] += int(accepts and not safe)
        count["false_fallback"] += int(safe and not accepts)
    all_cases = count["observations"]
    safe = count["safe"]
    return {**count, "coverage": count["accepted"] / all_cases,
            "false_safe_over_unsafe": count["false_safe"] / (all_cases-safe) if all_cases > safe else None,
            "false_fallback_over_safe": count["false_fallback"] / safe if safe else None}


def paired_stress(clean, stressed):
    def errors(rows):
        return {(row["case"], row["token"], row["layer"], row["projection"]): row["relative_error"]
                for row in rows}
    baseline, replay = errors(clean), errors(stressed)
    if baseline.keys() != replay.keys() or len(baseline) != len(clean) or len(replay) != len(stressed):
        raise ValueError("Held-out stress cases must pair one-to-one with clean projections")
    return {"safe_to_unsafe": sum(baseline[k] <= .03 < replay[k] for k in baseline),
            "unsafe_to_safe": sum(replay[k] <= .03 < baseline[k] for k in baseline),
            "median_error_change": statistics.median(replay[k] - baseline[k] for k in baseline)}


def corpus(args):
    if args.wikitext:
        return args.wikitext.read_text(encoding="utf-8")
    root = DEPS / "llm-datasets"
    destination = root / "wiki.test.raw"
    with locked(root / "wikitext.lock"):
        if not destination.is_file():
            with tempfile.TemporaryDirectory(dir=root) as directory:
                pending = Path(directory) / "wiki.zip"
                with urllib.request.urlopen(
                        "https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip",
                        timeout=60) as response, pending.open("wb") as output:
                    output.write(response.read())
                with zipfile.ZipFile(pending) as archive:
                    members = [name for name in archive.namelist() if name.split("/")[-1] == "wiki.test.raw"]
                    if len(members) != 1:
                        raise ValueError("Missing or ambiguous WikiText-2 test corpus")
                    output = Path(directory) / destination.name
                    output.write_bytes(archive.read(members[0]))
                    output.replace(destination)
    return destination.read_text(encoding="utf-8")


def evaluate_quality(args, directory, reference, deployment, policy):
    text = corpus(args)
    req = [request("wikitext", text, "corpus", prefix=256, tokens=32)]
    table = {}
    for mode in ("bf16", *MODES):
        selected = mode in {"activation", "adaptive"}
        target = reference if mode == "bf16" else deployment
        cases, _ = native(args, directory, f"quality-{mode}", target,
                          "stock" if mode == "bf16" else mode, req,
                          policy=policy if selected else None)
        tokens = sum(case["scored"] for case in cases)
        if tokens != 64 * 32:
            raise ValueError("Incomplete decode perplexity evaluation")
        table[mode] = {"tokens": int(tokens), "windows": len(cases),
                       "ppl": math.exp(sum(case["nll"] for case in cases) / tokens)}
    baseline = table["bf16"]["ppl"]
    for result in table.values():
        result["delta_ppl"] = result["ppl"] - baseline
    return table, hashlib.sha256(text.encode("utf-8")).hexdigest()


def timed_runs(args, directory, gguf, policy, evaluation):
    rng = random.Random(args.seed)
    samples = []
    for category in sorted({row["category"] for row in evaluation}):
        candidates = [row for row in evaluation if row["category"] == category]
        samples.append(rng.choice(candidates))
    remainder = [row for row in evaluation if row not in samples]
    samples += rng.sample(remainder, 12-len(samples))
    results = []
    for session in range(3):
        modes = list(MODES)
        rng.shuffle(modes)
        requests = [request(row["id"], row["text"], "generation-timing", condition, tokens=64)
                    for row in samples for condition in CONDITIONS]
        rng.shuffle(requests)
        for mode in modes:
            cases, operations = native(args, directory, f"timing-{session+1}-{mode}", gguf, mode, requests,
                                       policy=policy if mode in {"activation", "adaptive"} else None)
            costs = defaultdict(float)
            previous = {}
            switches = defaultdict(int)
            for row in operations:
                if mode in {"activation", "adaptive"}:
                    costs[row["case"], row["condition"]] += row["prepare_us"] + row["decision_us"]
                key = (row["case"], row["condition"], row["layer"], row["projection"])
                if key in previous and row["selected_a8"] != previous[key]:
                    switches[row["case"], row["condition"]] += 1
                previous[key] = row["selected_a8"]
            for case in cases:
                if case["decode_steps"] != 64:
                    raise ValueError("Incomplete timing record")
                key = (case["case"], case["condition"])
                results.append({"session": session+1, "mode": mode, **case,
                                "control_us": costs[key] + case["monitor_us"],
                                "switches": switches[key]})
    return results


def paired_interval(adaptive, baseline, seed):
    # Pair within prompt/session and resample whole prompts so VM repetitions remain grouped.
    if adaptive.keys() != baseline.keys():
        raise ValueError("Unpaired timing cases")
    groups = defaultdict(list)
    for key in adaptive:
        groups[key[0]].append((baseline[key], adaptive[key]))
    prompts = list(groups)
    if not prompts:
        raise ValueError("Empty timing comparison")
    def ratio(sample):
        pairs = [pair for key in sample for pair in groups[key]]
        return sum(pair[0] for pair in pairs) / sum(pair[1] for pair in pairs)
    rng = random.Random(seed)
    samples = sorted(ratio(rng.choices(prompts, k=len(prompts))) for _ in range(2000))
    return ratio(prompts), [samples[50], samples[1949]]


def summarize(args, destination, results, quality, guard, policy):
    raw = destination / "timing.csv"
    atomic_tsv(raw, results, list(results[0]))
    modes = {}
    for condition in CONDITIONS:
        groups = {mode: [r for r in results if r["condition"] == condition and r["mode"] == mode]
                  for mode in MODES}
        metrics = {}
        for mode, rows in groups.items():
            measurements = sum(r["decode_us"] for r in rows)
            metrics[mode] = {"tokens_per_second": sum(r["decode_steps"] for r in rows) * 1e6 / measurements,
                             "mean_prefill_us": statistics.mean(r["prefill_us"] for r in rows),
                             "mean_ttft_us": statistics.mean(r["ttft_us"] for r in rows),
                             "median_run_p50_us": statistics.median(r["step_p50_us"] for r in rows),
                             "median_run_p95_us": statistics.median(r["step_p95_us"] for r in rows),
                             "peak_rss_bytes": int(max(r["peak_rss_bytes"] for r in rows)),
                             "control_fraction": sum(r["control_us"] for r in rows) / measurements,
                             "switches": sum(r["switches"] for r in rows)}
        def eligible(mode):
            return (quality[mode]["delta_ppl"] <= .5 and
                    metrics[mode]["peak_rss_bytes"] <= args.memory_budget_mib * 1024 * 1024)
        static = [mode for mode in ("stock", "a8", "fp32") if eligible(mode)]
        if static:
            strongest = max(static, key=lambda mode: metrics[mode]["tokens_per_second"])
            pair = lambda mode: {(r["case"], r["session"]): r["decode_us"] for r in groups[mode]}
            estimate, interval = paired_interval(pair("adaptive"), pair(strongest), args.seed)
            metrics["comparison"] = {"static": strongest, "baseline_over_adaptive": estimate,
                                     "paired_95_ci": interval, "speedup_supported": interval[0] > 1 and eligible("adaptive")}
        modes[condition] = metrics
    report = {"model": args.model, "timed_generations": len(results), "quality": quality,
              "memory_budget_mib": args.memory_budget_mib, "guard": guard, "timing": modes,
              "inspection_comparison_us": policy["inspection_comparison_us"]}
    atomic_json(destination / "summary.json", report)
    lines = [f"# {args.model} adaptive inference", "", f"Timed generations: {len(results)}", "",
             "## Quality", "", "| Mode | PPL | Δ vs BF16 reference |", "| --- | ---: | ---: |"]
    lines.extend(f"| {mode} | {q['ppl']:.4f} | {q['delta_ppl']:+.4f} |" for mode, q in quality.items())
    lines.extend(["", "## Guard", "",
                  "| Replay | Coverage | False-safe | False-fallback |",
                  "| --- | ---: | ---: | ---: |"])
    for replay, g in guard.items():
        lines.append(f"| {replay} | {g['coverage']:.1%} | {g.get('false_safe', 0)} | {g.get('false_fallback', 0)} |")
    lines.extend(["", "## Decode", ""])
    for condition, metrics in modes.items():
        lines.append(f"### {condition}")
        for mode in MODES:
            data = metrics[mode]
            lines.append(f"- {mode} — {data['tokens_per_second']:.2f} tokens/s, "
                         f"{data['control_fraction']:.2%} control time, {data['switches']} switches")
        if "comparison" in metrics:
            comparison = metrics["comparison"]
            low, high = comparison["paired_95_ci"]
            supported = "meets the speedup criterion" if comparison["speedup_supported"] else "does not meet the speedup criterion"
            lines.append(f"- Adaptive versus {comparison['static']} {supported} "
                         f"(paired ratio {comparison['baseline_over_adaptive']:.3f}, 95% CI {low:.3f}–{high:.3f}).")
        lines.append("")
    (destination / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"Reports saved to {destination}")


def main(args):
    if not 1 <= args.threads <= min(64, len(os.sched_getaffinity(0))):
        raise ValueError("--threads must fit the available CPUs and the 64-thread limit")
    if args.context < 512:
        raise ValueError("--context must be at least 512 tokens")
    if args.command == "generate" and (not args.prompt.strip() or not 1 <= args.max_new_tokens < args.context - 1):
        raise ValueError("--prompt must be nonempty and --max-new-tokens must fit the context")
    if args.command == "run" and args.memory_budget_mib < 1:
        raise ValueError("--memory-budget-mib must be positive")
    datasets = prompts()
    if len(datasets["calibration"]) != 72 or len(datasets["evaluation"]) != 108:
        raise ValueError("Expected 72 calibration and 108 evaluation prompts")
    cache = DEPS / "llm-assets" / args.model
    with locked(DEPS / "llm-run.lock"):
        reference, deployment, assets = prepare(args.model)
        settings = identity(args, assets)
        policy, policy_directory = frozen_policy(args, settings, deployment, cache, datasets["calibration"])
        rows = policy["rows"]
        if args.command == "generate":
            with tempfile.TemporaryDirectory() as root:
                cases, _ = native(args, Path(root), "generate", deployment, "adaptive",
                                  [request("prompt", args.prompt, "generate", tokens=args.max_new_tokens)], policy=rows)
                sys.stdout.buffer.write(bytes.fromhex(cases[0]["text_hex"]) + b"\n")
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        destination = args.results or ROOT / "results" / "llm" / args.model / stamp
        destination.mkdir(parents=True, exist_ok=True)
        manifest = destination / "manifest.json"
        record = {"identity": settings, "policy": str(policy_directory), "seed": args.seed,
                  "memory_budget_mib": args.memory_budget_mib}
        if manifest.exists():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if any(saved.get(key) != value for key, value in record.items()):
                raise ValueError("Results directory belongs to a different model, run configuration, or policy")
        atomic_json(manifest, record)
        atomic_json(destination / "policy.json", policy)
        guard = {}
        requests = [request(row["id"], row["text"]) for row in datasets["evaluation"]]
        clean = None
        for stress in ("clean", "spike", "mixed"):
            _, operations = native(args, destination, f"held-out-{stress}", deployment, "probe", requests, stress=stress)
            guard[stress] = guard_results(operations, rows)
            if clean is None:
                clean = operations
            else:
                guard[stress]["paired_with_clean"] = paired_stress(clean, operations)
        quality, corpus_hash = evaluate_quality(args, destination, reference, deployment, rows)
        record["wikitext_sha256"] = corpus_hash
        atomic_json(manifest, record)
        results = timed_runs(args, destination, deployment, rows, datasets["evaluation"])
        summarize(args, destination, results, quality, guard, policy)


if __name__ == "__main__":
    try:
        main(parser().parse_args())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        log(str(error))
        sys.exit(1)
