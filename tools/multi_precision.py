#!/usr/bin/env python3
"""Prepare, calibrate and benchmark the multi-precision FFN executor."""

import argparse
from collections import Counter, defaultdict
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
import time

from llm_assets import BINARY, BUILD, DEPS, MODELS, ROOT, WEIGHT_VARIANTS, atomic_json, locked, log, prepare, prepare_variants, sha_file
from llm_experiment import atomic_tsv, fit_guard, group_ops, identity, native, prompts, request
from scored import fit, fit_policies

PROFILES = {
    "quick": {"calibration_prompts": 4, "stress_prompts": 1, "evaluation_prompts": 3, "calibration_tokens": 8,
              "decode_tokens": 8, "repetitions": 2, "conditions": ["idle", "contended"]},
    "full": {"calibration_prompts": 24, "stress_prompts": 24, "evaluation_prompts": 18, "calibration_tokens": 16,
             "decode_tokens": 32, "repetitions": 3, "conditions": ["idle", "contended", "transition"]},
}
MIN_SAMPLES = 16
REFERENCE = "wfp32-afp32"
ERRORS = ("weight_error", "activation_error", "joint_error")
LEGACY = {"stock": "stock", "legacy-guard": "adaptive", "legacy-scored": "scored"}
WARMUP = "discarded-warmup"
MIB = 1024 ** 2


class Progress:
    def __init__(self, label, total):
        self.label, self.total = label, total
        self.started = time.monotonic()
        self.done = self.measured = 0
        self.run_seconds = 0

    def run(self, args, directory, label, *parameters, **options):
        output = directory / f"{label}.tsv"
        before = output.stat().st_mtime_ns if output.is_file() else None
        start = time.monotonic()
        result = native(args, directory, label, *parameters, **options)
        self.done += 1
        if before != output.stat().st_mtime_ns:
            self.measured += 1
            self.run_seconds += time.monotonic() - start
        remaining = self.total - self.done
        eta = f", ETA {remaining * self.run_seconds / self.measured / 60:.1f} min" if remaining and self.measured else ""
        log(f"{self.label} {self.done}/{self.total}, elapsed {(time.monotonic() - self.started) / 60:.1f} min{eta}")
        return result


def weight_layouts():
    result = {}
    for line in subprocess.check_output([BINARY, "--weight-layouts"], text=True).splitlines():
        name, ggml_type, block_size, block_bytes = line.split("\t")
        result[name] = (ggml_type, int(block_size), int(block_bytes))
    if set(result) != {*WEIGHT_VARIANTS, "w4"}:
        raise ValueError("Invalid native weight layout registry")
    return result


def weight_memory(config, layouts):
    projections = 2 * len(config["projections"])
    weights = {}
    for name, (ggml_type, block_size, block_bytes) in layouts.items():
        if config["hidden"] % block_size:
            raise ValueError(f"Hidden size is incompatible with {ggml_type}")
        matrix_bytes = config["hidden"] // block_size * block_bytes * config["intermediate"]
        weights[name] = {"type": ggml_type, "matrix_bytes": matrix_bytes,
                         "payload_bytes": matrix_bytes * projections, "additional": name != "w4"}
    fp32 = weights["wfp32"]
    return {"projections": projections, "formats": weights,
            "additional_payload_bytes": sum(item["payload_bytes"] for item in weights.values() if item["additional"]),
            "packing_peak_tensor_payload_bytes": fp32["payload_bytes"] + fp32["matrix_bytes"],
            "export_peak_temporary_payload_bytes": 2 * fp32["payload_bytes"]}


def configurations():
    rows = subprocess.check_output([BINARY, "--list-precisions"], text=True).splitlines()
    fields = ("weight_format", "activation_representation", "arithmetic")
    result = {}
    for row in rows:
        name, *description = row.split("\t")
        if name in result or len(description) != len(fields):
            raise ValueError("Invalid native precision registry")
        result[name] = dict(zip(fields, description))
    if REFERENCE not in result:
        raise ValueError("Native precision registry has no FP32 reference")
    return result


def selected_prompts(split, count):
    by_category = defaultdict(list)
    for row in prompts()[split]:
        by_category[row["category"]].append(row)
    ordered = [group[i] for i in range(max(map(len, by_category.values())))
               for _, group in sorted(by_category.items()) if i < len(group)]
    return ordered[:count]


def batch(rows, tokens, condition, warmup=None, warmup_tokens=16):
    requests = [request(row["id"], row["text"], condition=condition, tokens=tokens) for row in rows]
    if warmup is not None:
        requests.insert(0, request(WARMUP, warmup["text"], task="generation-timing",
                                   condition=condition, tokens=warmup_tokens))
    return requests


def without_warmup(result):
    return tuple([row for row in rows if row["case"] != WARMUP] for rows in result)


def policy_point(errors, timing):
    distinct = {(row["case"], row["token"]) for row in errors}
    if len(distinct) < MIN_SAMPLES or not timing:
        return None
    for row in errors:
        if any(not math.isfinite(row[key]) or row[key] < 0 for key in ("peak_rms", *ERRORS)):
            raise ValueError("Invalid numerical calibration observation")
    models = {key: fit([(r["peak_rms"], r[key]) for r in errors]) for key in ERRORS}
    slope, intercept = models["joint_error"]
    margin = max(0.0, max(r["joint_error"] - max(0.0, slope * r["peak_rms"] + intercept) for r in errors))
    peaks = [row["peak_rms"] for row in errors]
    # Probes divide one preparation between identical siblings. Budget the full
    # preparation here in case the adaptive dispatcher selects two distinct formats.
    cost = statistics.median(r["kernel_us"] + r["dispatch_us"] + 2 * r["prepare_us"] for r in timing)
    if not math.isfinite(cost) or cost <= 0:
        raise ValueError("Invalid projection calibration timing")
    return {"samples": len(distinct), "low": min(peaks), "high": max(peaks), "models": models,
            "margin": margin, "cost_us": cost}


def policy_text(key, points):
    lines = [f"nm-multi-v1 {key}"]
    for point in points:
        values = [point[k] for k in ("layer", "projection", "precision", "hardware", "samples", "low", "high")]
        for error in ERRORS:
            values.extend(point["models"][error])
        values.extend([point["margin"], point["cost_us"]])
        lines.append(" ".join(map(str, values)))
    return "\n".join(lines) + "\n"


def verify_hardware():
    output = subprocess.check_output(["lscpu"], text=True, env={**os.environ, "LC_ALL": "C"})
    available = next((line.partition(":")[2].split() for line in output.splitlines()
                      if line.startswith("Flags:")), [])
    required = {"avx2", "fma", "f16c", "bmi2"}
    if required.difference(available):
        raise RuntimeError(f"CPU is missing: {', '.join(sorted(required.difference(available)))}")
    return output


def validate():
    verify_hardware()
    subprocess.run([sys.executable, ROOT / "tests/test_llm_native.py", BUILD], check=True)


def initialize(args):
    hardware = verify_hardware()
    config = MODELS[args.model]
    memory = weight_memory(config, weight_layouts())
    if (config.get("all_layers") and args.command in ("validate-model", "calibrate", "quick", "full", "benchmark") and
            memory["additional_payload_bytes"] > args.variant_memory_mib * MIB):
        needed = math.ceil(memory["additional_payload_bytes"] / MIB)
        raise ValueError(f"All-layer benchmarking needs a variant budget of at least {needed} MiB")
    _, args.deployment, deployment = prepare(args.model)
    args.variants, variants = prepare_variants(args.model, deployment)
    args.variant_id = variants["id"]
    args.configurations = configurations()
    memory["variant_file_bytes"] = sum(item["bytes"] for item in variants["assets"].values())
    memory["packing_peak_staging_payload_bytes"] = (memory["formats"]["wfp32"]["payload_bytes"] +
                                                  memory["variant_file_bytes"])
    for filename, item in variants["assets"].items():
        if item["bytes"] < memory["formats"][Path(filename).stem]["payload_bytes"]:
            raise ValueError(f"Packed variant {filename} is smaller than its calculated tensor payload")
    runtime = identity(args, {"deployment": deployment["assets"]["deployment-q4.gguf"]["sha256"],
                              "variants": {name: info["sha256"] for name, info in variants["assets"].items()}})
    workflow_sources = [Path(__file__), *(ROOT / "tools" / name for name in
                         ("llm_assets.py", "llm_experiment.py", "scored.py"))]
    runtime.update(host=os.uname().nodename, kernel=os.uname().release, variant_id=args.variant_id,
                   workflow_sha256={path.name: sha_file(path) for path in workflow_sources})
    args.manifest = {"identity": runtime, "profile": args.profile, "profile_settings": PROFILES[args.profile],
                     "combined_error_budget": args.combined_error_budget, "risk_k": args.risk_k,
                     "variant_memory_mib": args.variant_memory_mib, "peak_memory_mib": args.peak_memory_mib,
                     "seed": args.seed}
    args.policy_key = hashlib.sha256(json.dumps(args.manifest, sort_keys=True).encode()).hexdigest()
    if args.command == "prepare":
        print(args.variants)
        print(json.dumps(memory, indent=2))
        return
    args.results.mkdir(parents=True, exist_ok=True)
    manifest_path = args.results / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != args.manifest:
        raise ValueError("Results directory has a different experiment identity. Use a new --results directory.")
    if not manifest_path.exists() and any(args.results.iterdir()):
        raise ValueError("Results directory already contains files. Use a new --results directory.")
    atomic_json(manifest_path, args.manifest)
    (args.results / "lscpu.txt").write_text(hardware, encoding="utf-8")
    atomic_json(args.results / "variants.json", variants)
    atomic_json(args.results / "weight-memory.json", memory)


def native_options(args, precision=None):
    config = MODELS[args.model]
    options = ["--variant-dir", args.variants, "--variant-id", args.variant_id,
               "--ffn-width", config["intermediate"]]
    if precision:
        options += ["--precision", precision]
    return options


def verify_coverage(args, label, cases, operations, stock=False):
    projections = {(layer, projection) for layer in MODELS[args.model]["projections"] for projection in (0, 1)}
    expected = {(case["case"], token): set() for case in cases for token in range(int(case["decode_steps"]))}
    for row in operations:
        key = (row["case"], row["token"])
        projection = (row["layer"], row["projection"])
        if stock or key not in expected or projection not in projections or projection in expected[key]:
            raise ValueError(f"{label}: unexpected or duplicate projection {projection} at {key}")
        expected[key].add(projection)
    if stock:
        return
    for key, found in expected.items():
        if found != projections:
            raise ValueError(f"{label}: expected {len(projections)} projections at {key}, missing {sorted(projections - found)}")


def probe(args, phase, precision, label, rows, tokens, condition="idle", stress="clean", progress=None):
    run = progress.run if progress else native
    cases, operations = without_warmup(run(
        args, args.results / phase, label, args.deployment, "multi-probe",
        batch(rows, tokens, condition, warmup=rows[0] if phase == "calibration" else None, warmup_tokens=4),
        stress=stress, extra=native_options(args, precision)))
    expected = len(rows) * tokens * len(MODELS[args.model]["projections"]) * 2
    if len(operations) != expected or len(cases) != len(rows):
        raise ValueError(f"{label} produced {len(operations)}/{expected} projection observations")
    verify_coverage(args, label, cases, operations)
    for row in operations:
        if row["precision"] != precision or any(not math.isfinite(row[key]) or row[key] < 0 for key in ERRORS):
            raise ValueError(f"{label} returned an invalid numerical observation")
        if (precision.endswith("-afp32") and
                (row["activation_error"] != 0 or row["weight_error"] != row["joint_error"])):
            raise ValueError(f"{label} FP32 activation reference disagrees with joint output")
        if precision.startswith("wfp32-") and row["weight_error"] != 0:
            raise ValueError(f"{label} FP32 weight reference disagrees with weight-only output")
    return cases, operations


def validate_model(args):
    rows = selected_prompts("calibration", 1)
    progress = Progress("Checkpoint validation", len(args.configurations) + 1)
    for precision in args.configurations:
        probe(args, "correctness", precision, precision, rows, 1, progress=progress)
    cases, operations = progress.run(args, args.results / "correctness", "multi-scored-fallback", args.deployment,
        "multi-scored", batch(rows, 1, "idle"), extra=[*native_options(args), "--variant-memory-mib", args.variant_memory_mib])
    verify_coverage(args, "multi-scored fallback", cases, operations)
    expected = 2 * len(MODELS[args.model]["projections"])
    if len(operations) != expected or any(not row["fallback"] or row["precision"] != REFERENCE for row in operations):
        raise ValueError(f"Expected {expected} FP32 fallback projections in the checkpoint smoke test")
    log(f"Checkpoint validation verified {expected} distinct projections on each tested decode step")


def calibrate(args):
    profile = PROFILES[args.profile]
    rows = selected_prompts("calibration", profile["calibration_prompts"])
    tokens = profile["calibration_tokens"]
    reduced_stress = rows[:profile["stress_prompts"]]
    directory = args.results / "calibration"
    expected = 4 * len(args.configurations) * len(MODELS[args.model]["projections"])
    policy_path = args.results / "multi-policy.txt"
    policy_json = args.results / "multi-policy.json"
    if all(path.is_file() for path in (policy_path, policy_json, args.results / "legacy-guard.json",
                                       args.results / "legacy-scored.txt", args.results / "legacy-scored.json")):
        saved = json.loads(policy_json.read_text(encoding="utf-8"))
        if (saved.get("key") == args.policy_key and saved.get("expected") == expected and
                policy_path.read_text(encoding="ascii") == policy_text(args.policy_key, saved["rows"])):
            log(f"Reusing {len(saved['rows'])}/{expected} calibrated policies")
            return
    validate_model(args)
    progress = Progress("Calibration", 4 * len(args.configurations) + 4)
    points, missing = [], []
    for precision in args.configurations:
        idle = group_ops(probe(args, "calibration", precision, f"{precision}-idle", rows, tokens,
                               progress=progress)[1])
        busy = group_ops(probe(args, "calibration", precision, f"{precision}-busy", rows, tokens, "contended",
                               progress=progress)[1])
        stress = [group_ops(probe(args, "calibration", precision, f"{precision}-{name}", reduced_stress, tokens,
                                  stress=name, progress=progress)[1]) for name in ("spike", "mixed")]
        for layer, projection in sorted(idle):
            cell = (layer, projection)
            for hardware, timing in enumerate((idle[cell], busy[cell])):
                errors = [*timing, *stress[0][cell], *stress[1][cell]]
                point = policy_point(errors, timing)
                context = dict(layer=layer, projection=projection, precision=precision, hardware=hardware)
                if point is None:
                    missing.append(context)
                else:
                    points.append({**context, **point})
    if len(points) + len(missing) != expected:
        raise ValueError(f"Expected {expected} policy cells across all layers, projections and conditions")
    rejected = []
    for point in points:
        slope, intercept = point["models"]["joint_error"]
        lower = min(max(0.0, slope * point[bound] + intercept) for bound in ("low", "high")) + point["margin"]
        if lower > args.combined_error_budget:
            rejected.append({key: point[key] for key in ("layer", "projection", "precision", "hardware")})
    policy_path.write_text(policy_text(args.policy_key, points), encoding="ascii")
    atomic_json(policy_json, {"key": args.policy_key, "expected": expected, "rows": points,
                "uncalibrated": missing, "above_budget_across_calibrated_range": rejected,
                "combined_error_budget": args.combined_error_budget})

    def legacy_probe(label, condition="idle", stress="clean"):
        selected = rows if stress == "clean" else reduced_stress
        cases, ops = without_warmup(progress.run(args, directory, f"legacy-{label}", args.deployment, "probe",
            batch(selected, tokens, condition, warmup=rows[0], warmup_tokens=4), stress=stress))
        verify_coverage(args, f"legacy-{label}", cases, ops)
        return ops

    normal = legacy_probe("idle")
    busy = group_ops(legacy_probe("busy", "contended"))
    guard = [{"layer": layer, "projection": projection, **fit_guard(group, busy[layer, projection])}
             for (layer, projection), group in sorted(group_ops(normal).items())]
    atomic_json(args.results / "legacy-guard.json", guard)
    lines, scored = fit_policies(
        {"clean": normal, "spike": legacy_probe("spike", stress="spike"),
         "mixed": legacy_probe("mixed", stress="mixed")}, busy, floor=.99)
    (args.results / "legacy-scored.txt").write_text(lines, encoding="ascii")
    atomic_json(args.results / "legacy-scored.json", scored)
    print(f"Calibrated {len(points)}/{expected} layer/projection/precision/condition policies in {args.results}")
    if missing:
        log(f"{len(missing)} policies lack sufficient calibration samples. See multi-policy.json.")


def paired_error_metrics(operations, budget):
    if not operations:
        return {}
    metrics = {key: statistics.mean(row[key] for row in operations) for key in ERRORS}
    metrics["max_joint_error"] = max(row["joint_error"] for row in operations)
    metrics["error_budget_violations"] = sum(row["joint_error"] > budget for row in operations)
    metrics["error_samples"] = len(operations)
    return metrics


def projection_key(row):
    return tuple(row[field] for field in ("case", "token", "layer", "projection"))


def replay_legacy(projections, w4, guard, scored, condition, tokens, budget):
    """Compare the old decisions on the same held-out W4 trajectory as static paths."""
    thresholds = {(row["layer"], row["projection"]): row for row in guard}
    examples = {name: {projection_key(row): row for row in rows} for name, rows in w4.items()}
    decisions = {"legacy-guard": [], "legacy-scored": []}
    for row in projections:
        layer, projection = row["layer"], row["projection"]
        busy = condition == "contended" or (condition == "transition" and tokens // 4 <= row["token"] < tokens * 3 // 4)
        point = thresholds[layer, projection]
        ratio = point["contended_ratio"] if busy else point["normal_ratio"]
        accept = (point["enabled"] and 0 < ratio <= .95 and row["peak_rms"] <= point["peak_limit"] and
                  row["a8_residual"] <= point["residual_limit"])
        key = projection_key(row)
        decisions["legacy-guard"].append(examples["w4-a8" if accept else "w4-afp32"][key])
        point = scored["points"][f"{layer}.{projection}"]
        fast, slow = point["busy" if busy else "normal"]
        slope, intercept = point["line"]
        error = min(1, max(0, slope * row["a8_residual"] + intercept))
        accept = fast * (1 - error) ** scored["k"] > slow
        decisions["legacy-scored"].append(examples["w4-a8" if accept else "w4-afp32"][key])
    return {name: paired_error_metrics(rows, budget) for name, rows in decisions.items()}


def distribution(values):
    counts = Counter(values)
    total = sum(counts.values())
    return {"counts": dict(counts), "percentages": {key: 100 * count / total for key, count in counts.items()}}


def adaptation_metrics(ops, registry):
    # Native masks follow --list-precisions order.
    states = ("loaded", "calibrated", "eligible", "unloaded", "no_policy", "out_of_range", "error_budget")
    candidates = {state: Counter() for state in states}
    layer_projection, hardware = defaultdict(list), defaultdict(list)
    transitions = {dimension: Counter() for dimension in ("precision", "weight", "activation")}
    considered, eligible = Counter(), Counter()
    for row in ops:
        layer_projection[f"{row['layer']}.{('up', 'gate')[row['projection']]}"].append(row["precision"])
        hardware[str(row["hardware"])].append(row["precision"])
        masks = {state: row[f"{state}_mask"] for state in states}
        considered[sum(masks[state].bit_count() for state in states[2:])] += 1
        eligible[masks["eligible"].bit_count()] += 1
        for state, mask in masks.items():
            candidates[state].update(name for i, name in enumerate(registry) if mask & (1 << i))
        if row["switched"]:
            previous, current = row["previous_precision"], row["precision"]
            transitions["precision"][f"{previous} -> {current}"] += 1
            for index, dimension in enumerate(("weight", "activation")):
                old, new = previous.split("-")[index], current.split("-")[index]
                if old != new:
                    transitions[dimension][f"{old} -> {new}"] += 1
    frequencies = distribution(row["precision"] for row in ops)
    counts = {state: {name: candidates[state][name] for name in registry} for state in states}
    counts["selected"] = {name: frequencies["counts"].get(name, 0) for name in registry}
    fallbacks = Counter(row["fallback_reason"] for row in ops if row["fallback"])
    return {"projection_executions": len(ops), "registered": list(registry),
            "loaded_configurations": [name for name in registry if candidates["loaded"][name]],
            "calibrated_configurations_observed": [name for name in registry if candidates["calibrated"][name]],
            "eligible_configurations_observed": [name for name in registry if candidates["eligible"][name]],
            "selected_configurations": list(frequencies["counts"]),
            "candidate_decision_counts": counts,
            "candidates_considered_histogram": {str(count): observations for count, observations in sorted(considered.items())},
            "eligible_candidate_histogram": {str(count): observations for count, observations in sorted(eligible.items())},
            "candidate_rejections": {state: sum(candidates[state].values()) for state in states[3:]},
            "precision": frequencies,
            "weight": distribution(row["precision"].split("-")[0] for row in ops),
            "activation": distribution(row["precision"].split("-")[1] for row in ops),
            "by_layer_projection": {key: distribution(names) for key, names in layer_projection.items()},
            "by_observed_hardware": {key: distribution(names) for key, names in hardware.items()},
            "transitions": {key: dict(value) for key, value in transitions.items()},
            "transition_counts": {key: sum(value.values()) for key, value in transitions.items()},
            "fallback_reasons": dict(fallbacks), "fallback_percentage": 100 * sum(fallbacks.values()) / len(ops)}


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


def timing_metrics(args, cases, ops):
    steps = sum(row["decode_steps"] for row in cases)
    elapsed = sum(row["decode_us"] for row in cases)
    scored = sum(row["scored"] for row in cases)
    if not steps or not elapsed or not scored:
        raise ValueError("Incomplete timed or teacher-forced decode")
    result = {"decode_tokens": int(steps), "decode_tokens_per_s": steps * 1e6 / elapsed,
              "mean_decode_us": elapsed / steps, "total_decode_us": elapsed,
              "worst_request_token_p95_us": max(row["step_p95_us"] for row in cases),
              "median_prefill_us": statistics.median(row["prefill_us"] for row in cases),
              "p95_prefill_us": percentile([row["prefill_us"] for row in cases], .95),
              "median_ttft_us": statistics.median(row["ttft_us"] for row in cases),
              "peak_rss_bytes": int(max(row["peak_rss_bytes"] for row in cases)),
              "held_out_prompt_perplexity": math.exp(sum(row["nll"] for row in cases) / scored),
              "resident_variant_bytes": max((r.get("resident_variant_bytes", 0) for r in ops), default=0)}
    result["resident_variant_memory_ok"] = result["resident_variant_bytes"] <= args.variant_memory_mib * MIB
    if not ops:
        return result
    result["projection_executions"] = len(ops)
    result["median_prepare_us"] = statistics.median(r["prepare_us"] for r in ops)
    result["median_decision_us"] = statistics.median(r["decision_us"] for r in ops)
    if "precision" in ops[0]:
        projection_times = [sum(r[key] for key in ("prepare_us", "decision_us", "dispatch_us", "kernel_us"))
                            for r in ops]
        controller_us = sum(r["prepare_us"] + r["decision_us"] + r["dispatch_us"] for r in ops)
        result.update(median_kernel_us=statistics.median(r["kernel_us"] for r in ops),
                      median_dispatch_us=statistics.median(r["dispatch_us"] for r in ops),
                      median_feature_us=statistics.median(r["feature_us"] for r in ops),
                      median_projection_us=statistics.median(projection_times),
                      p95_projection_us=percentile(projection_times, .95),
                      controller_us=controller_us,
                      controller_pct_of_decode=100 * controller_us / elapsed,
                      transitions=sum(r["switched"] for r in ops),
                      median_transition_dispatch_us=(statistics.median(r["dispatch_us"] for r in ops if r["switched"])
                                                      if any(r["switched"] for r in ops) else None),
                      fallback_count=sum(r["fallback"] for r in ops))
        selected = Counter(r["precision"] for r in ops)
    else:
        result["median_kernel_us"] = statistics.median(r["a8_us"] + r["fp32_us"] for r in ops)
        result["median_projection_us"] = statistics.median(
            r["a8_us"] + r["fp32_us"] + r["prepare_us"] + r["decision_us"] for r in ops)
        result["p95_projection_us"] = percentile(
            [r["a8_us"] + r["fp32_us"] + r["prepare_us"] + r["decision_us"] for r in ops], .95)
        selected = Counter("w4-a8" if r["selected_a8"] else "w4-afp32" for r in ops)
    result["inspector_pct_of_decode"] = 100 * sum(r["decision_us"] for r in ops) / elapsed
    result["monitor_pct_of_decode"] = 100 * sum(r["monitor_us"] for r in cases) / elapsed
    result["selections"] = dict(selected)
    result["selection_frequency"] = {key: count / len(ops) for key, count in selected.items()}
    result["hardware_samples"] = dict(Counter(str(r["hardware"]) for r in ops))
    return result


def force(args):
    name = args.precision
    if name not in args.configurations:
        raise ValueError("Specify a precision listed by nm-llm --list-precisions")
    profile = PROFILES[args.profile]
    evaluation = selected_prompts("evaluation", profile["evaluation_prompts"])
    condition = args.condition
    tokens = profile["decode_tokens"]
    _, paired = probe(args, "held-out", name, f"{condition}-{name}", evaluation, tokens, condition)
    requests = batch(evaluation, tokens, condition, warmup=selected_prompts("calibration", 1)[0])
    cases, ops = [], []
    for trial in range(profile["repetitions"]):
        result = without_warmup(native(args, args.results / "timing", f"{condition}-{trial}-{name}",
            args.deployment, "multi-forced", requests,
            extra=[*native_options(args, name), "--variant-memory-mib", args.variant_memory_mib]))
        verify_coverage(args, name, *result)
        cases.extend(result[0])
        ops.extend(result[1])
    path = args.results / f"forced-{condition}-{name}.json"
    atomic_json(path, {"precision": name, "condition": condition, **args.configurations[name],
                       **timing_metrics(args, cases, ops), **paired_error_metrics(paired, args.combined_error_budget)})
    print(f"Wrote {path}")


def benchmark(args):
    if (args.results / "measurements.json").is_file():
        analyze(args.results)
        return
    profile = PROFILES[args.profile]
    evaluation = selected_prompts("evaluation", profile["evaluation_prompts"])
    warmup = selected_prompts("calibration", 1)[0]
    policy_path = args.results / "multi-policy.txt"
    header = policy_path.read_text(encoding="ascii").partition("\n")[0] if policy_path.is_file() else ""
    if header != f"nm-multi-v1 {args.policy_key}":
        raise ValueError("Calibrate this exact experiment configuration before benchmarking")
    guard = json.loads((args.results / "legacy-guard.json").read_text(encoding="utf-8"))
    scored_path = args.results / "legacy-scored.txt"
    scored = json.loads((args.results / "legacy-scored.json").read_text(encoding="utf-8"))
    tokens = profile["decode_tokens"]
    budget = args.combined_error_budget
    warmup_tokens = 8 if args.profile == "quick" else 16
    adaptive_options = [*native_options(args), "--multi-policy", policy_path, "--multi-policy-key", args.policy_key,
                        "--variant-memory-mib", args.variant_memory_mib,
                        "--combined-error-budget", args.combined_error_budget, "--risk-k", args.risk_k]
    modes = [*LEGACY, *args.configurations, "multi-scored"]
    rng = random.Random(args.seed)
    metrics = []

    # Each candidate's counterfactual error is measured on the same clean W4/AFP32 trajectory.
    paired, w4_outputs = {}, {}
    baseline = None
    held_out_count = len(args.configurations) * (3 if args.profile == "full" else 1) + 1
    held_out = Progress("Held-out projections", held_out_count)
    for name in args.configurations:
        cases, operations = probe(args, "held-out", name, name, evaluation, tokens, progress=held_out)
        fingerprint = [(r["case"], r["scored"], r["nll"]) for r in cases]
        if baseline is None:
            baseline = fingerprint
        elif baseline != fingerprint:
            raise ValueError(f"{name} did not forward the identical held-out reference trajectory")
        paired[name] = paired_error_metrics(operations, budget)
        if name in ("w4-afp32", "w4-a8"):
            w4_outputs[name] = operations
    legacy_cases, legacy_projections = held_out.run(args, args.results / "held-out", "legacy-probe",
                                                   args.deployment, "probe", batch(evaluation, tokens, "idle"))
    verify_coverage(args, "legacy-probe", legacy_cases, legacy_projections)
    if args.profile == "full":
        stress_metrics = {}
        for stress in ("spike", "mixed"):
            stress_metrics[stress] = {
                name: paired_error_metrics(probe(args, "held-out", name, f"{name}-{stress}", evaluation,
                                                 tokens, stress=stress, progress=held_out)[1], budget)
                for name in args.configurations}
        atomic_json(args.results / "held-out-stress.json", stress_metrics)

    for condition in profile["conditions"]:
        timing = {mode: ([], []) for mode in modes}
        progress = Progress(f"{condition.capitalize()} timing and audits", profile["repetitions"] * len(modes) + 2)
        for trial in range(profile["repetitions"]):
            order = list(modes)
            rng.shuffle(order)
            rows = list(evaluation)
            rng.shuffle(rows)
            requests = batch(rows, tokens, condition, warmup=warmup, warmup_tokens=warmup_tokens)
            for name in order:
                extra = adaptive_options if name == "multi-scored" else (
                    native_options(args, name) if name in args.configurations else ())
                mode = LEGACY.get(name, "multi-scored" if name == "multi-scored" else "multi-forced")
                label = f"{condition}-{trial}-{name}"
                result = without_warmup(progress.run(args, args.results / "timing", label,
                    args.deployment, mode, requests, extra=extra, policy=guard if name == "legacy-guard" else None,
                    scored_policy=scored_path if name == "legacy-scored" else None))
                verify_coverage(args, label, *result, stock=name == "stock")
                for aggregate, records in zip(timing[name], result):
                    aggregate.extend(records)
        # Measure comparability on the same W4 trajectory, then audit the real adaptive trajectory.
        audit_requests = batch(evaluation, tokens, condition, warmup=warmup, warmup_tokens=warmup_tokens)
        paired_cases, adaptive_paired = without_warmup(progress.run(
            args, args.results / "held-out", f"{condition}-adaptive-paired",
            args.deployment, "multi-scored", audit_requests,
            extra=[*adaptive_options, "--observe-error", 1, "--paired-audit", 1]))
        if [(r["case"], r["scored"], r["nll"]) for r in paired_cases] != baseline:
            raise ValueError("Paired adaptive audit did not forward the held-out W4 reference trajectory")
        verify_coverage(args, "adaptive paired audit", paired_cases, adaptive_paired)
        observed_cases, observed = without_warmup(progress.run(args, args.results / "held-out", f"{condition}-adaptive-audit",
            args.deployment, "multi-scored", audit_requests,
            extra=[*adaptive_options, "--observe-error", 1]))
        expected = len(evaluation) * tokens * len(MODELS[args.model]["projections"]) * 2
        if len(observed) != expected or len(adaptive_paired) != expected:
            raise ValueError(f"Incomplete adaptive error audit for {condition}")
        verify_coverage(args, "adaptive trajectory audit", observed_cases, observed)
        audited = paired_error_metrics(adaptive_paired, budget)
        audited["observed_adaptive_errors"] = paired_error_metrics(observed, budget)
        audited["observed_budget_violations"] = audited["observed_adaptive_errors"]["error_budget_violations"]
        audited["audit_selections"] = dict(Counter(r["precision"] for r in observed))
        legacy_paired = replay_legacy(legacy_projections, w4_outputs, guard, scored, condition, tokens, budget)
        for name in modes:
            counts = timing_metrics(args, *timing[name])
            accuracy = audited if name == "multi-scored" else paired.get(name, legacy_paired.get(name, {}))
            result = {"mode": name, "condition": condition, **counts, **accuracy}
            if name == "multi-scored":
                result["adaptation"] = adaptation_metrics(timing[name][1], args.configurations)
                result["adaptive_audit_adaptation"] = adaptation_metrics(observed, args.configurations)
            if accuracy:
                result["eligible"] = (accuracy["max_joint_error"] <= args.combined_error_budget and
                                      result["resident_variant_memory_ok"] and
                                      (args.peak_memory_mib is None or result["peak_rss_bytes"] <= args.peak_memory_mib * MIB))
            metrics.append(result)
    atomic_json(args.results / "measurements.json", {"configuration": args.configurations, "rows": metrics})
    analyze(args.results)


def analyze(directory):
    settings = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    data = json.loads((directory / "measurements.json").read_text(encoding="utf-8"))
    variants = json.loads((directory / "variants.json").read_text(encoding="utf-8"))
    memory_report = json.loads((directory / "weight-memory.json").read_text(encoding="utf-8"))
    policies = json.loads((directory / "multi-policy.json").read_text(encoding="utf-8"))
    calibration = {
        "expected": policies["expected"], "calibrated": len(policies["rows"]),
        "uncalibrated": len(policies["uncalibrated"]),
        "above_budget_across_calibrated_range": len(policies["above_budget_across_calibrated_range"]),
        "calibrated_by_precision": dict(Counter(row["precision"] for row in policies["rows"])),
        "calibrated_by_hardware": dict(Counter(str(row["hardware"]) for row in policies["rows"])),
    }
    formats = dict(data["configuration"])
    static_modes = set(formats)
    for name in ("legacy-guard", "legacy-scored"):
        formats[name] = {"weight_format": "q4_K", "activation_representation": "F32 or Q8_K",
                         "arithmetic": "MLIR FP32 dot or GGML integer dot"}
    formats["stock"] = {"weight_format": "q4_K", "activation_representation": "llama.cpp stock",
                        "arithmetic": "llama.cpp CPU backend"}
    formats["multi-scored"] = {"weight_format": "selected per projection", "activation_representation": "selected per projection",
                               "arithmetic": "MLIR FP32 dot or GGML integer dot"}
    rows = data["rows"]
    comparison = {}
    for condition in settings["profile_settings"]["conditions"]:
        adaptive = next(r for r in rows if r["condition"] == condition and r["mode"] == "multi-scored")
        static = [r for r in rows if r["condition"] == condition and r.get("eligible") and r["mode"] in static_modes]
        if static:
            best = max(static, key=lambda r: r["decode_tokens_per_s"])
            comparison[condition] = {"strongest_static": best["mode"], "adaptive_eligible": adaptive["eligible"],
                                     "adaptive_speed_ratio": adaptive["decode_tokens_per_s"] / best["decode_tokens_per_s"]}
        else:
            comparison[condition] = {"strongest_static": None, "adaptive_eligible": adaptive["eligible"]}
    cpu = settings["identity"]["cpu"].get("model name", "unknown")
    for row in rows:
        name = row["mode"]
        row.update(formats[name], cpu=cpu, hardware="x86-64 AVX2, FMA, F16C, BMI2")
        row["limitations"] = (
            "Sub-INT8 values use INT8 lanes." if "lanes" in row["activation_representation"] else
            "Projection errors unavailable for this native baseline." if "joint_error" not in row else
            "Paired and native-trajectory error audits use instrumented decode." if name == "multi-scored" else
            "Projection errors use a replay of legacy decisions on paired inputs." if name in ("legacy-guard", "legacy-scored") else
            "Relative errors use paired held-out projection inputs.")
    adaptive_rows = {row["condition"]: {"timing": row["adaptation"], "trajectory_audit": row["adaptive_audit_adaptation"],
                                      "trajectory_errors": row["observed_adaptive_errors"]}
                     for row in rows if row["mode"] == "multi-scored"}
    atomic_json(directory / "adaptation.json", adaptive_rows)
    atomic_json(directory / "summary.json", {"settings": settings, "variants": variants["assets"],
                "weight_memory": memory_report, "calibration": calibration, "comparison": comparison, "rows": rows})
    nested = {"adaptation", "adaptive_audit_adaptation"}
    csv_rows = [{key: value for key, value in row.items() if key not in nested} for row in rows]
    fieldnames = list(dict.fromkeys(key for row in csv_rows for key in row))
    atomic_tsv(directory / "summary.csv", [
        {key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value for key, value in row.items()}
        for row in csv_rows], fieldnames)
    combined = settings["combined_error_budget"]
    memory = settings["variant_memory_mib"]
    model = settings["identity"]["model"]
    lines = [f"# {model} multi-precision FFN results", "",
             f"{settings['profile']} profile on {cpu} with {settings['identity']['threads']} threads.",
             f"{memory_report['projections']} gate/up projections per eligible decode step.",
             f"Calibrated {calibration['calibrated']}/{calibration['expected']} policy cells. "
             f"{calibration['above_budget_across_calibrated_range']} calibrated cells predict an error above budget across their feature range.",
             f"Combined projection relative L2 budget {combined:.2%}. Resident variant budget {memory} MiB.",
             f"Total variant files on disk {memory_report['variant_file_bytes'] / MIB:.1f} MiB.",
             "", "Eligibility uses maximum paired joint error and memory limits. Native adaptive trajectory errors are in the JSON and CSV.",
             "", "| Condition | Mode | Weights | Activation | Arithmetic | Decode tok/s | Median projection µs | Max joint error | RSS MiB | Variant MiB |",
             "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        error = f"{r['max_joint_error']:.2%}" if "max_joint_error" in r else "—"
        projection = f"{r['median_projection_us']:.1f}" if "median_projection_us" in r else "—"
        lines.append(f"| {r['condition']} | {r['mode']} | {r['weight_format']} | {r['activation_representation']} | {r['arithmetic']} | "
                     f"{r['decode_tokens_per_s']:.2f} | {projection} | {error} | {r['peak_rss_bytes'] / MIB:.1f} | "
                     f"{r['resident_variant_bytes'] / MIB:.1f} |")
    lines += ["", "## Adaptive versus strongest eligible static", ""]
    for condition, result in comparison.items():
        if result["strongest_static"] is None:
            lines.append(f"- {condition} had no eligible static result.")
        else:
            lines.append(f"- {condition} compares against {result['strongest_static']} at "
                         f"{result['adaptive_speed_ratio']:.3f}× its decode throughput. "
                         f"Adaptive eligibility was {result['adaptive_eligible']}.")
    lines += ["", "## Observed adaptive execution", ""]
    for condition, details in adaptive_rows.items():
        run = details["timing"]
        names = run["selected_configurations"]
        switches = run["transition_counts"]
        top = ", ".join(f"{name} {percentage:.1f}%" for name, percentage in sorted(
            run["precision"]["percentages"].items(), key=lambda item: item[1], reverse=True))
        lines.append(f"- {condition} selected {len(names)} configuration(s) across {run['projection_executions']} projections. "
                     f"Selections were {top}. Precision, weight, and activation transitions were "
                     f"{switches['precision']}, {switches['weight']}, and {switches['activation']}. "
                     f"Fallback frequency was {run['fallback_percentage']:.1f}%. The adaptive trajectory exceeded the "
                     f"local budget on {details['trajectory_errors']['error_budget_violations']} of "
                     f"{details['trajectory_errors']['error_samples']} audits.")
        if len(names) <= 1:
            reasons = ", ".join(f"{key} {count}" for key, count in run["candidate_rejections"].items())
            lines.append(f"  The run observed {len(run['eligible_configurations_observed'])} distinct eligible configurations. "
                         f"Candidate rejections were {reasons}. Fallback reasons were {run['fallback_reasons']}.")
    lines += ["", "Held-out prompt perplexity is a model-level metric in summary.csv and summary.json. "
              "Projection eligibility uses local numerical error and memory."]
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {directory / 'summary.md'}, summary.csv and summary.json")


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("command", choices=("validate", "validate-model", "prepare", "force", "calibrate", "benchmark",
                                             "analyze", "quick", "full"))
    command.add_argument("--model", choices=MODELS, default="qwen3-0.6b")
    command.add_argument("--profile", choices=PROFILES, default="quick")
    command.add_argument("--results", type=Path)
    command.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
    command.add_argument("--context", type=int, default=2048)
    command.add_argument("--precision", help="candidate to run with the force command")
    command.add_argument("--condition", choices=("idle", "contended", "transition"), default="idle")
    command.add_argument("--combined-error-budget", type=float, default=.10)
    command.add_argument("--variant-memory-mib", type=int, default=1536)
    command.add_argument("--peak-memory-mib", type=int)
    command.add_argument("--risk-k", type=int, default=10)
    command.add_argument("--seed", type=int, default=4533)
    return command


def main():
    args = parser().parse_args()
    if args.command in PROFILES:
        args.profile = args.command
    if args.command == "analyze":
        if args.results is None:
            raise ValueError("analyze requires --results")
        analyze(args.results)
        return
    if args.command == "validate":
        validate()
        return
    if (not 1 <= args.threads <= min(64, len(os.sched_getaffinity(0))) or args.context < 256 or
            not 0 <= args.combined_error_budget <= 1 or not 0 <= args.risk_k <= 1024 or
            args.variant_memory_mib < 0 or (args.peak_memory_mib is not None and args.peak_memory_mib <= 0)):
        raise ValueError("Invalid thread, context, error, memory or scoring configuration")
    if args.results is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.results = ROOT / "results" / "llm-multi" / args.model / f"{args.profile}-{timestamp}"
    with locked(DEPS / "llm-run.lock"):
        if args.command in ("calibrate", "quick", "full"):
            validate()
        initialize(args)
        if args.command == "validate-model":
            validate_model(args)
        if args.command == "force":
            force(args)
        if args.command in ("calibrate", "quick", "full"):
            calibrate(args)
        if args.command in ("benchmark", "quick", "full"):
            benchmark(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        log(str(error))
        raise SystemExit(1)
