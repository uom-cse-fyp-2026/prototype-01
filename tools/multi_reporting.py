"""Aggregate measurements and render the all-layer experiment report."""

from collections import Counter, defaultdict
import csv
import json
import math
import statistics

from llm_assets import atomic_json, sha_file

MIB = 1024 ** 2


def load(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def phase_metrics(cases, operations, trial, mode, include_trace):
    groups = defaultdict(list)
    for row in operations:
        groups[row["case"], row["token"]].append(row)
    phases, trace = [], []
    for case in cases:
        name = case["case"]
        steps = case["steps"]
        start = steps[0]["monotonic_s"]
        previous = None
        for phase in range(4):
            segment = [step for step in steps if step["phase"] == phase]
            if not segment:
                continue
            phase_start = segment[0]["monotonic_s"]
            latencies = sorted(step["decode_us"] for step in segment)
            elapsed = sum(latencies)
            detected, changed = None, None
            selected, sensed, reversals = Counter(), Counter(), 0
            fallback, switches = 0, 0
            steady_dispatch, switched_dispatch = [], []
            last, prior = previous, None
            for step in segment:
                rows = groups.get((name, step["token"]), ())
                choices = {(r["layer"], r["projection"]): r["precision"] for r in rows}
                counts = Counter(choices.values())
                hardware = Counter(str(r["hardware"]) for r in rows)
                selected.update(counts)
                sensed.update(hardware)
                fallback += sum(r["fallback"] for r in rows)
                switches += sum(r["switched"] for r in rows)
                for row in rows:
                    (switched_dispatch if row["switched"] else steady_dispatch).append(row["dispatch_us"])
                target = str(int(step["controlled_contended"]))
                if hardware[target] > len(rows) / 2:
                    offset = 1000 * (step["monotonic_s"] - phase_start)
                    if detected is None:
                        detected = offset
                    if changed is None and previous is not None and choices != previous:
                        changed = offset
                if prior is not None:
                    reversals += sum(prior[key] == value and last[key] != value for key, value in choices.items())
                prior, last = last, choices
                if include_trace:
                    trace.append(dict(case=name, trial=trial, phase=phase, token=step["token"],
                                      seconds=step["monotonic_s"] - start, counts=dict(counts), hardware=dict(hardware)))
            previous = last
            phases.append(dict(case=name, trial=trial, mode=mode, phase=phase, controlled_contended=bool(phase % 2),
                               tokens=len(segment), decode_us=elapsed, tokens_per_s=len(segment) * 1e6 / elapsed,
                               mean_us=elapsed / len(segment), median_us=statistics.median(latencies),
                               p95_us=latencies[math.ceil(.95 * len(segment)) - 1],
                               wall_seconds=segment[-1]["monotonic_s"] + segment[-1]["decode_us"] / 1e6 - phase_start,
                               sensed=dict(sensed), selections=dict(selected), fallbacks=fallback, switches=switches,
                               median_switched_dispatch_us=statistics.median(switched_dispatch) if switched_dispatch else None,
                               median_steady_dispatch_us=statistics.median(steady_dispatch) if steady_dispatch else None,
                               two_step_reversals=reversals, detection_delay_ms=detected if phase else None,
                               first_changed_selection_after_detection_ms=changed if phase else None))
    return phases, trace


def merge_adaptation(trials):
    def summed(items):
        counts = Counter()
        for item in items:
            counts.update(item)
        return dict(counts)

    def distribution(items):
        counts = summed(row["counts"] for row in items)
        total = sum(counts.values())
        return {"counts": counts, "percentages": {key: 100 * count / total for key, count in counts.items()}}

    first = trials[0]
    result = {"registered": first["registered"]}
    for key in ("projection_executions", "joint_weight_activation_transitions",
                "weight_only_transitions", "activation_only_transitions"):
        result[key] = sum(row[key] for row in trials)
    for key in ("candidate_rejections", "candidates_considered_histogram", "eligible_candidate_histogram",
                "fallback_reasons", "transition_counts"):
        result[key] = summed(row[key] for row in trials)
    for key in ("precision", "weight", "activation"):
        result[key] = distribution(row[key] for row in trials)
    for key in ("by_layer_projection", "by_observed_hardware"):
        result[key] = {name: distribution(row[key][name] for row in trials if name in row[key])
                       for name in sorted({name for row in trials for name in row[key]})}
    for key in ("candidate_decision_counts", "transitions"):
        result[key] = {name: summed(row[key][name] for row in trials) for name in first[key]}
    for key, mask in (("loaded_configurations", "loaded"), ("calibrated_configurations_observed", "calibrated"),
                      ("eligible_configurations_observed", "eligible"), ("selected_configurations", "selected")):
        result[key] = [name for name, count in result["candidate_decision_counts"][mask].items() if count]
    result["fallback_percentage"] = 100 * sum(result["fallback_reasons"].values()) / result["projection_executions"]
    return result


def predictor_summary(diagnostics):
    summary = {}
    for feature, rows in diagnostics.items():
        precisions = defaultdict(list)
        for row in rows:
            precisions[row["precision"]].append(row)
        cells = {"all": rows, **precisions}
        summary[feature] = {}
        for name, observations in cells.items():
            count = sum(r["samples"] for r in observations)
            weighted = lambda f: sum(f(r) * r["samples"] for r in observations) / count
            correlations = [r["correlation"] for r in observations if r["correlation"] is not None]
            summary[feature][name] = dict(samples=count, mae=weighted(lambda r: r["mae"]),
                rmse=math.sqrt(weighted(lambda r: r["rmse"] ** 2)),
                median_cell_correlation=statistics.median(correlations) if correlations else None,
                underprediction_frequency=weighted(lambda r: r["underprediction_frequency"]),
                maximum_underprediction=max(r["maximum_underprediction"] for r in observations),
                false_safe=sum(r["false_safe"] for r in observations),
                false_rejection=sum(r["false_rejection"] for r in observations),
                feature_range_coverage=weighted(lambda r: r["feature_range_coverage"]),
                margin_coverage=weighted(lambda r: r["margin_coverage"]),
                median_cell_feature_us=statistics.median(r["median_feature_us"] for r in observations))
    return summary


def phase_summary(row):
    result = []
    for phase in range(4):
        entries = [entry for entry in row["phase_performance"] if entry["phase"] == phase]
        if not entries:
            continue
        delays = [entry["detection_delay_ms"] for entry in entries if entry["detection_delay_ms"] is not None]
        changes = [entry["first_changed_selection_after_detection_ms"] for entry in entries
                   if entry["first_changed_selection_after_detection_ms"] is not None]
        sensed, selections = Counter(), Counter()
        for entry in entries:
            sensed.update(entry["sensed"])
            selections.update(entry["selections"])
        result.append({"phase": phase, "requests": len(entries), "median_detection_delay_ms":
                       statistics.median(delays) if delays else None, "detections": len(delays),
                       "median_selection_response_ms": statistics.median(changes) if changes else None,
                       "selection_responses": len(changes), "sensed": dict(sensed), "selections": dict(selections),
                       "fallbacks": sum(entry["fallbacks"] for entry in entries),
                       "switches": sum(entry["switches"] for entry in entries),
                       "two_step_reversals": sum(entry["two_step_reversals"] for entry in entries),
                       "tokens_per_s": 1e6 * sum(entry["tokens"] for entry in entries) /
                       sum(entry["decode_us"] for entry in entries)})
    return result


def analyze_experiment(directory):
    manifest = load(directory, "manifest.json")
    allow_busy = manifest.get("cpu_settings", {}).get("allow_busy", False)
    timing_mode = "best_effort" if allow_busy else "low_contention"
    timing_note = ("Best-effort measurements can reflect other activity on the VM. The idle condition has no "
                   "deliberate competing workload from the experiment.")
    search = load(directory, "k-search.json")
    prediction = predictor_summary(load(directory, "prediction-validation.json"))
    atomic_json(directory / "prediction-summary.json", prediction)
    if not (directory / "measurements.json").is_file():
        (directory / "calibration-summary.md").write_text(
            f"# Calibration\n\nStatus is {search['status']}. {search['selection_reason']}\n"
            + (f"\n{timing_note}\n" if allow_busy else ""), encoding="utf-8")
        render_plots(directory, manifest, search, [], [], [])
        return
    experiment = load(directory, "measurements.json")
    policy = load(directory, "multi-policy.json")
    if (experiment["policy_sha256"] != sha_file(directory / "multi-policy.txt") or
            experiment["policy_sha256"] != policy["native_policy_sha256"] or
            policy["search_sha256"] != sha_file(directory / "k-search.json")):
        raise ValueError("Report inputs do not match the frozen policy and calibration search")
    memory = load(directory, "weight-memory.json")
    rows = experiment["rows"]
    quality = load(directory, "quality.json")
    adaptive = [r for r in rows if r["mode"] == "multi-scored"]
    dynamic = {r["mode"]: phase_summary(r) for r in rows if r["condition"] == "transition"}
    atomic_json(directory / "dynamic-phases.json", dynamic)
    atomic_json(directory / "adaptation.json", {r["condition"]: r["adaptation"] for r in adaptive})
    atomic_json(directory / "numerical.json", {"budget": manifest["combined_error_budget"], "rows": [
        {key: r[key] for key in ("condition", "mode", "paired", "trajectory")} for r in rows]})
    blocked = {(r["layer"], r["projection"], r["precision"], r["hardware"])
               for r in policy["above_budget_across_calibrated_range"]}
    viable_weights = sorted({r["precision"].split("-")[0] for r in policy["rows"]
                             if (r["layer"], r["projection"], r["precision"], r["hardware"]) not in blocked})
    atomic_json(directory / "memory.json", {"assets": memory, "inference": [
        {key: r[key] for key in ("condition", "mode", "resident_variant_bytes", "peak_rss_bytes")} for r in rows],
        "weights_with_a_cell_below_budget_in_calibrated_range": viable_weights,
        "required_safe_fallback": "wfp32", "adaptive_variants_pruned": False})
    atomic_json(directory / "timing-breakdown.json", [{"condition": r["condition"], "mode": r["mode"],
        "sessions": r["sessions"], "phase_performance": r["phase_performance"]} for r in rows])
    associations = {}
    for condition in manifest["profile_settings"]["conditions"]:
        group = [r for r in rows if r["condition"] == condition and r["trajectory"] and "perplexity" in r["quality"]]
        ppl = [r["quality"]["perplexity"] for r in group]
        associations[condition] = {"configurations": len(group)}
        for key in ("joint_error", "max_joint_error"):
            errors = [r["trajectory"][key] for r in group]
            associations[condition][f"pearson_{key}_vs_ppl"] = (
                statistics.correlation(errors, ppl) if len(set(errors)) > 1 and len(set(ppl)) > 1 else None)
    summary = {"manifest": manifest, "policy": {key: policy[key] for key in ("selected_k", "feature", "expected")},
               "calibration": search, "prediction": prediction, "memory": memory, "quality": quality,
               "local_error_quality_association": associations, "dynamic_phases": dynamic,
               "comparison": experiment["comparison"], "configuration": experiment["configuration"], "rows": rows}
    atomic_json(directory / "summary.json", summary)
    columns = ("condition", "mode", "decode_tokens_per_s", "median_decode_us", "p95_decode_us", "ppl",
               "ppl_relative_change", "max_paired_joint_error", "max_trajectory_joint_error", "violations",
               "rss_mib", "variant_mib", "eligible", "inspector_pct", "cpu_timing_mode")
    flat = []
    for row in rows:
        paired, trajectory = row["paired"] or {}, row["trajectory"] or {}
        flat.append({**{key: row[key] for key in columns[:5]}, "ppl": row["quality"].get("perplexity"),
                     "ppl_relative_change": row["quality"].get("relative_ppl_change"),
                     "max_paired_joint_error": paired.get("max_joint_error"),
                     "max_trajectory_joint_error": trajectory.get("max_joint_error"),
                     "violations": trajectory.get("error_budget_violations"), "rss_mib": row["peak_rss_bytes"] / MIB,
                     "variant_mib": row["resident_variant_bytes"] / MIB, "eligible": row["eligible"],
                     "inspector_pct": row.get("inspector_pct_of_decode"), "cpu_timing_mode": timing_mode})
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(flat)

    cpu_records = sorted(directory.glob("*/*-cpu.json"))
    accepted, flagged, rejected, minimum_memory = 0, 0, 0, None
    for path in cpu_records:
        for attempt in load(path.parent, path.name)["attempts"]:
            accepted += attempt["accepted"]
            rejected += not attempt["accepted"]
            samples = attempt.get("samples", [])
            flagged += attempt["accepted"] and (any(row["reasons"] for row in samples)
                                                or attempt.get("monitor_coverage") == "unavailable")
            memory_values = [row["memory_mib"] for row in (*attempt.get("preflight", []), *samples)
                             if row["memory_mib"] is not None]
            if memory_values:
                minimum_memory = min([*memory_values, minimum_memory] if minimum_memory is not None else memory_values)
    atomic_json(directory / "cpu-activity.json", {"cpu_timing_mode": timing_mode, "accepted_attempts": accepted,
                "accepted_attempts_with_resource_flags_or_missing_telemetry": flagged, "rejected_attempts": rejected,
                "minimum_available_memory_mib": minimum_memory,
                "records": [str(path.relative_to(directory)) for path in cpu_records]})
    cpus = ", ".join(map(str, manifest["identity"]["affinity"]))
    threshold = manifest["quality_relative_limit"]
    lines = [f"# {manifest['identity']['model']} adaptive FFN experiment", ""]
    if allow_busy:
        lines.extend((f"**Best-effort CPU timing.** {timing_note} CPU logs flagged resource activity or "
                      f"missing telemetry in {flagged} accepted attempts.", ""))
    lines += [f"The {manifest['profile']} profile used CPUs {cpus} with "
             f"{manifest['identity']['threads']} threads. CPU logs record {accepted} accepted and {rejected} failed "
             "or rejected attempts. The selected affinity mask is shared with other VM users.", "",
             f"Calibration selected **k={policy['selected_k']}** with **{policy['feature']}**. "
             f"{search['selection_reason']}. The local relative L2 budget was {manifest['combined_error_budget']:.1%}. "
             "The safety margin and replay errors are empirical projection measurements.", "",
             ("Eligibility uses paired and trajectory local errors and memory. Model-quality results are presented as "
              "trade-offs because an eligibility threshold was left unspecified." if threshold is None else
              f"Eligibility also requires WikiText perplexity within {threshold:.1%} of the BF16 reference."), "",
             "| Condition | Mode | Decode tok/s | Median token ms | P95 token ms | Perplexity | Max trajectory L2 | RSS MiB | Eligible |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in flat:
        ppl = "unavailable" if row["ppl"] is None else f"{row['ppl']:.3f}"
        error = "unavailable" if row["max_trajectory_joint_error"] is None else f"{row['max_trajectory_joint_error']:.2%}"
        eligible = "undetermined" if row["eligible"] is None else ("yes" if row["eligible"] else "no")
        lines.append(f"| {row['condition']} | {row['mode']} | {row['decode_tokens_per_s']:.2f} | "
                     f"{row['median_decode_us'] / 1000:.2f} | {row['p95_decode_us'] / 1000:.2f} | "
                     f"{ppl} | {error} | {row['rss_mib']:.1f} | {eligible} |")
    lines.extend(("", "## Adaptive versus static", ""))
    for condition, result in experiment["comparison"].items():
        primary, observed = result["validation_selected_static"], result["held_out_observed_static"]
        lines.append(f"- {condition} validation selection {primary or 'unavailable'}. "
                     f"Strongest observed eligible static {observed or 'unavailable'}.")
        for name, comparison in result["baselines"].items():
            low, high = comparison["paired_prompt_95_ci"]
            lines.append(f"  - {name} adaptive throughput ratio {comparison['adaptive_speedup']:.3f} "
                         f"(paired prompt bootstrap 95% CI {low:.3f} to {high:.3f}).")
    lines.extend(("", "## Adaptive safety and timing", ""))
    for row in adaptive:
        print_order = sorted(row["adaptation"]["precision"]["counts"], key=row["adaptation"]["precision"]["counts"].get,
                             reverse=True)
        lines.append(f"- {row['condition']} had {row['trajectory']['error_budget_violations']} of "
                     f"{row['trajectory']['error_samples']} audited local budget violations and "
                     f"{row['adaptation']['fallback_percentage']:.2f}% fallbacks. The inspector occupied "
                     f"{row['inspector_pct_of_decode']:.2f}% of decode time. Observed precisions were {', '.join(print_order)}.")
    lines.extend(("", "Native timing excludes reference recomputations and trace formatting from per-token decode "
                  "latency. End-to-end request time includes teacher-forcing loss and excludes trace formatting. "
                  "Background monitor CPU time is reported separately. Fixed-precision dynamic baselines use a single precision for all phases.",
                  "", "The FP32 projection reference widens original checkpoint values and runs inside the deployment "
                  "model. The BF16 WikiText reference runs the original model throughout.", ""))
    (directory / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    render_plots(directory, manifest, search, adaptive, rows, cpu_records)


def render_plots(directory, manifest, search, adaptive, rows, cpu_records):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Tables are ready. Install matplotlib in the experiment Python and rerun analyze to render plots.") from error
    output = directory / "plots"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True})

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(output / f"{filename}.png", dpi=180)
        plt.close(fig)

    candidates = search["candidates"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for feature in manifest["predictors"]:
        group = [r for r in candidates if r["feature"] == feature]
        ks = [r["k"] for r in group]
        axes[0].plot(ks, [r["estimated_projection_us"] / r["samples"] for r in group], "o-", label=feature)
        axes[1].plot(ks, [100 * r["max_measured_joint_error"] for r in group], "o-", label=feature)
    for ax in axes:
        if search["selected_k"] is not None:
            ax.axvline(search["selected_k"], color="black", linestyle=":", label="selected k")
        ax.set_xscale("log")
        ax.legend()
    axes[0].set_ylabel("Estimated projection µs")
    axes[1].set(ylabel="Max measured replay error (%)", xlabel="k")
    axes[1].axhline(100 * manifest["combined_error_budget"], color="crimson", linestyle="--")
    save(fig, "calibration-objective")

    fig, ax = plt.subplots(figsize=(8, 5))
    points = [(100 * r["max_measured_joint_error"], 1e6 * r["samples"] / r["estimated_projection_us"], r)
              for r in candidates]
    for feature in manifest["predictors"]:
        subset = [(error, speed) for error, speed, r in points if r["feature"] == feature]
        ax.scatter(*zip(*subset), label=feature)
    frontier = sorted({(error, speed) for error, speed, _ in points if not any(
        a <= error and b >= speed and (a < error or b > speed) for a, b, _ in points)})
    ax.plot(*zip(*frontier), color="0.3", linestyle="--", label="Pareto frontier")
    ax.axvline(100 * manifest["combined_error_budget"], color="crimson", linestyle=":", label="local budget")
    ax.set(xlabel="Max measured replay error (%)", ylabel="Estimated projections/s")
    ax.legend()
    save(fig, "calibration-pareto")
    if not rows:
        return

    for filename, xlabel, value in (
        ("throughput-error", "Max measured trajectory joint error (%)",
         lambda r: 100 * r["trajectory"]["max_joint_error"] if r["trajectory"] else None),
        ("throughput-perplexity", "WikiText-2 perplexity", lambda r: r["quality"].get("perplexity")),
        ("throughput-memory", "Peak RSS (MiB)", lambda r: r["peak_rss_bytes"] / MIB)):
        fig, axes = plt.subplots(1, len(adaptive), figsize=(5 * len(adaptive), 4.5), squeeze=False)
        for ax, condition in zip(axes[0], manifest["profile_settings"]["conditions"]):
            for name, marker in (("static", "o"), ("stock", "s"), ("multi-scored", "*")):
                subset = [(value(r), r["decode_tokens_per_s"]) for r in rows if r["condition"] == condition and
                          (r["mode"] == name or name == "static" and r["mode"] not in ("stock", "multi-scored"))
                          and value(r) is not None]
                if subset:
                    ax.scatter(*zip(*subset), label=name, marker=marker, alpha=.8)
            ax.set(title=condition, xlabel=xlabel, ylabel="Measured decode tok/s")
            ax.legend()
        save(fig, filename)

    for row in adaptive:
        fig, ax = plt.subplots(figsize=(12, 9))
        result = row["adaptation"]
        names = result["registered"]
        layers = sorted(result["by_layer_projection"], key=lambda key: (int(key.split(".")[0]), key.split(".")[1]))
        grid = [[result["by_layer_projection"][layer]["percentages"].get(name, 0) for name in names] for layer in layers]
        image = ax.imshow(grid, aspect="auto", cmap="viridis", vmin=0, vmax=100)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(layers)), layers, fontsize=6)
        ax.set(ylabel="Layer and projection", title=f"Adaptive selections under {row['condition']}")
        fig.colorbar(image, ax=ax, label="Selections (%)")
        save(fig, f"layer-selection-{row['condition']}")

    trace = load(directory, "dynamic-selections.json")
    if trace:
        by_token, phases = defaultdict(Counter), {}
        for entry in trace:
            by_token[entry["token"]].update(entry["counts"])
            phases[entry["token"]] = entry["phase"]
        tokens = sorted(by_token)
        names = [name for name in adaptive[0]["adaptation"]["registered"] if any(by_token[t][name] for t in tokens)]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.stackplot(tokens, *[[100 * by_token[t][name] / sum(by_token[t].values()) for t in tokens] for name in names],
                     labels=names)
        for token in tokens[1:]:
            if phases[token] != phases[token - 1]:
                ax.axvline(token, linestyle="--", color="black", linewidth=.9)
        ax.set(xlabel="Decode token within request", ylabel="Selections (%)", title="Idle → contended → idle → contended")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        save(fig, "dynamic-selection")

    fig, ax = plt.subplots(figsize=(8, 4))
    base = [0] * len(adaptive)
    for key in ("activation_prepare", "feature", "lookup_and_score", "exclusive_dispatch"):
        values = [100 * sum(s["overhead_breakdown_us"][key] for s in r["sessions"]) /
                  sum(s["total_decode_us"] for s in r["sessions"]) for r in adaptive]
        ax.bar([r["condition"] for r in adaptive], values, bottom=base, label=key.replace("_", " "))
        base = [a + b for a, b in zip(base, values)]
    ax.set_ylabel("Measured share of decode time (%)")
    ax.legend()
    save(fig, "adaptive-overhead")

    timed = [path for path in cpu_records if path.parent.name == "timing" and "multi-scored" in path.name]
    for condition in manifest["profile_settings"]["conditions"]:
        path = next((path for path in timed if path.name.startswith(f"{condition}-")), None)
        if path is None:
            continue
        samples = load(path.parent, path.name)["attempts"][-1]["samples"]
        if not samples:
            continue
        fig, ax = plt.subplots(figsize=(9, 4))
        times = [r["time"] - samples[0]["interval_start"] for r in samples]
        for key, label in (("external_busy_fraction", "External CPU estimate"), ("steal_fraction", "Steal"),
                           ("sibling_busy_fraction", "Busiest unselected SMT sibling")):
            ax.plot(times, [100 * r[key] for r in samples], label=label)
        ax.plot(times, [100 * statistics.mean(cpu["busy"] for cpu in row["selected"].values())
                        if row["selected"] else math.nan
                        for row in samples], label="Selected CPU activity")
        ax.set(xlabel="Elapsed seconds", ylabel="CPU activity (%)", title=path.stem)
        ax.legend()
        save(fig, f"cpu-activity-{condition}")
