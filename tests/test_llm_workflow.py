#!/usr/bin/env python3
"""Regression checks for the model-selection and frozen-guard contracts."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import llm_assets as assets
import llm_experiment as experiment
import multi_precision as multi
import experiment_cpu as cpu


class ModelSelection(unittest.TestCase):
    def test_build_publishes_prefetch_work_only_for_distinct_selected_models(self):
        for flags, expected in (
            ([], []),
            (["--model", "qwen3-4b"], ["qwen3-4b"]),
            (["--model", "qwen3-8b", "--model", "mistral-7b-v0.3", "--model", "qwen3-8b"],
             ["qwen3-8b", "mistral-7b-v0.3"]),
        ):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as directory:
                args = assets.parser().parse_args(["build", *flags])
                child = MagicMock()
                child.wait.return_value = 0
                with patch.object(assets, "DEPS", Path(directory)), \
                     patch.object(assets, "source_tree", return_value=Path(directory) / "llama"), \
                     patch.object(assets, "model_python", return_value=Path("/bin/python")), \
                     patch.object(assets.subprocess, "Popen", return_value=child) as launch, \
                     patch.object(assets, "run") as compiler:
                    assets.build(args)
                    self.assertEqual(compiler.call_count, 2)
                    if expected:
                        self.assertEqual(launch.call_args.args[0][3:], expected)
                    else:
                        launch.assert_not_called()

    def test_run_rejects_missing_unknown_or_repeated_model(self):
        for flags in ([], ["--model", "uncatalogued"], ["--model", "qwen3-4b", "--model", "qwen3-8b"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                experiment.parser().parse_args(["run", *flags])
        args = experiment.parser().parse_args(["generate", "--model", "mistral-7b-v0.3", "--prompt", "hello"])
        self.assertEqual(args.max_new_tokens, 64)

    def test_model_snapshot_validates_each_required_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            model = assets.MODELS["mistral-7b-v0.3"]
            (target / "config.json").write_text(json.dumps({"architectures": [model["architecture"]],
                "hidden_size": model["hidden"], "intermediate_size": model["intermediate"],
                "num_hidden_layers": model["layers"]}))
            for name in model["tokenizer"]:
                (target / name).write_bytes(b"fixture")
            (target / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                "first": "shard-a.safetensors", "second": "shard-b.safetensors"}}))
            (target / "shard-a.safetensors").write_bytes(b"fixture")
            with self.assertRaises(FileNotFoundError):
                assets.validate_snapshot(target, "mistral-7b-v0.3")
            (target / "shard-b.safetensors").write_bytes(b"fixture")
            assets.validate_snapshot(target, "mistral-7b-v0.3")


class QuantizationGuard(unittest.TestCase):
    def test_guard_maximizes_acceptable_coverage_without_false_safe(self):
        def row(risk, residual, error):
            return dict(peak_rms=risk, a8_residual=residual, relative_error=error, a8_us=35,
                        fp32_us=100, decision_us=4, prepare_us=5, layer=0, projection=0)
        safe, unsafe = row(3, .01, .02), row(6, .05, .15)
        rows = [safe] * 40 + [unsafe] * 40
        guard = experiment.fit_guard(rows, [])
        scores = experiment.guard_results(rows, [{"layer": 0, "projection": 0, **guard}])
        self.assertTrue(guard["enabled"])
        self.assertAlmostEqual(guard["normal_ratio"], .44)
        self.assertEqual(scores["accepted"], 40)
        self.assertEqual(scores["false_safe"], 0)
        self.assertEqual(scores["false_fallback"], 0)
        self.assertFalse(experiment.fit_guard([safe] * 31, [])["enabled"])


class MultiPrecisionPolicy(unittest.TestCase):
    def observations(self):
        return [dict(case=f"prompt-{i // 8}", token=i % 8, peak_rms=2 + i / 8,
                     weight_error=.02 + i / 1000, activation_error=.01, joint_error=.04 + (i % 3) / 100,
                     kernel_us=20, dispatch_us=2, prepare_us=3)
                for i in range(16)]

    def test_policy_requires_distinct_samples_and_prices_full_preparation(self):
        rows = self.observations()
        self.assertIsNone(multi.policy_point(rows[:8] * 4, rows))
        policy = multi.policy_point(rows, rows)
        self.assertEqual(policy["cost_us"], 28)
        slope, intercept = policy["models"]["joint_error"]
        for row in rows:
            upper = max(0, slope * row["peak_rms"] + intercept) + policy["margin"]
            self.assertGreaterEqual(upper + 1e-12, row["joint_error"])
        line, item = multi.policy_text("host-key", [
            dict(policy, layer=12, projection=1, hardware=0, precision="w3-a4")], 18, "peak_rms", .1).splitlines()
        self.assertEqual(line, "nm-multi-v2 host-key 18 peak_rms 0.1")
        self.assertEqual(item.split()[:5], ["12", "1", "w3-a4", "0", "16"])
        self.assertEqual(len(item.split()), 17)

    def test_selected_prompt_sets_are_disjoint(self):
        for profile in multi.PROFILES.values():
            groups = multi.prompt_splits(profile, 4533)
            self.assertEqual(groups, multi.prompt_splits(profile, 4533))
            self.assertEqual(len(groups["fit"]), profile["calibration_prompts"])
            self.assertEqual(len(groups["validation"]), profile["validation_prompts"])
            self.assertEqual(len(groups["evaluation"]), profile["evaluation_prompts"])
            ids = [{r["id"] for r in rows} for rows in groups.values()]
            self.assertEqual(sum(map(len, ids)), len(set.union(*ids)))

    def test_infeasibility_and_deterministic_ties(self):
        candidates = [
            dict(feature="peak_rms", k=5, estimated_projection_us=10, replay_feasible=True,
                 native_feasible=True, native_decode_us=20),
            dict(feature="peak_rms", k=1, estimated_projection_us=10, replay_feasible=True,
                 native_feasible=True, native_decode_us=20),
            dict(feature="a8_residual", k=1, estimated_projection_us=8, replay_feasible=False,
                 native_feasible=False, native_decode_us=12),
        ]
        self.assertEqual([r["k"] for r in multi.replay_rank(candidates)], [1, 5])
        self.assertEqual(multi.final_rank(candidates)["k"], 1)
        self.assertIsNone(multi.final_rank(candidates[2:]))
        self.assertEqual(multi.replay_rank(candidates[2:]), [])


class ExperimentCPU(unittest.TestCase):
    settings = dict(min_memory_mib=1024, max_idle_busy=.2, max_steal=.05, max_external=.1)
    topology = {i: dict(node=0, socket=0, core=i // 2, siblings=[i - i % 2, i - i % 2 + 1])
                for i in range(6)}

    def test_cpu_selection_respects_allowed_mask_and_busy_sibling(self):
        information = dict(topology=self.topology, allowed=[0, 2, 3, 4])
        activity = {i: dict(busy=.04, steal=0) for i in range(6)}
        activity[1]["busy"] = .75
        samples = [dict(activity=activity, memory_mib=2000)] * 3
        self.assertEqual(cpu.choose(information, samples, self.settings, 2), [2, 4])
        self.assertIsNone(cpu.choose(information, samples, self.settings, 2, [0, 2]))
        with self.assertRaisesRegex(ValueError, "allowed affinity"):
            cpu.choose(information, samples, self.settings, 2, [1, 2])

    def test_process_cpu_time_accounts_for_controlled_contention(self):
        before = dict(time=1, cpu={2: (0, 0, 0), 3: (0, 0, 0)})
        after = dict(time=2, cpu={2: (85, 15, 0), 3: (0, 100, 0)}, memory_mib=1500)
        with patch.object(cpu.os, "sysconf", return_value=100):
            own = cpu.interference(before, after, [2], 83, self.topology, self.settings)
            external = cpu.interference(before, after, [2], 60, self.topology, self.settings)
        self.assertEqual(own["reasons"], [])
        self.assertEqual(external["reasons"], ["external_cpu"])

    def test_best_effort_allocation_skips_preflight_and_respects_affinity(self):
        information = dict(topology=self.topology, allowed=[0, 2, 3, 4])
        settings = dict(self.settings, allow_busy=True)
        with patch.object(cpu, "observations") as observations:
            self.assertEqual(cpu.wait_for_allocation(information, settings, 3), ([0, 2, 4], []))
            self.assertEqual(cpu.wait_for_allocation(information, settings, 4), ([0, 2, 3, 4], []))
            self.assertEqual(cpu.wait_for_allocation(information, settings, 2, [2, 3]), ([2, 3], []))
            with self.assertRaisesRegex(ValueError, "allowed affinity"):
                cpu.wait_for_allocation(information, settings, 2, [1, 2])
        observations.assert_not_called()

    def test_best_effort_records_contention_and_still_enforces_worker_affinity(self):
        strict = dict(self.settings, bad_intervals=3)
        best_effort = dict(strict, allow_busy=True)
        noisy = [{"reasons": ["external_cpu", "external_smt_sibling", "steal"]}] * 3
        self.assertEqual(cpu.rejection_reason(noisy, False, strict), "resource_interference")
        self.assertIsNone(cpu.rejection_reason(noisy, False, best_effort))
        self.assertIsNone(cpu.rejection_reason([], True, best_effort))
        self.assertEqual(cpu.rejection_reason([{"reasons": ["worker_affinity"]}], False, best_effort),
                         "worker_affinity")
        self.assertTrue(multi.parser().parse_args(["quick", "--allow-busy-cpus"]).allow_busy_cpus)


class AllLayerModel(unittest.TestCase):
    model = assets.MODELS["qwen3-0.6b"]

    def test_catalog_and_variant_memory(self):
        self.assertEqual((self.model["layers"], self.model["hidden"], self.model["intermediate"]), (28, 1024, 3072))
        self.assertEqual(self.model["projections"], list(range(28)))
        self.assertTrue(self.model["all_layers"])
        self.assertEqual(len(list(assets.projection_names(self.model))), 56)
        self.assertEqual(multi.parser().parse_args(["quick"]).model, "qwen3-0.6b")
        layouts = {
            "wfp32": ("f32", 1, 4), "w8": ("q8_0", 32, 34), "w6": ("q6_K", 256, 210),
            "w4": ("q4_K", 256, 144), "w3": ("q3_K", 256, 110), "w2": ("q2_K", 256, 84),
        }
        memory = multi.weight_memory(self.model, layouts)
        self.assertEqual(memory["formats"]["wfp32"]["payload_bytes"], 672 * multi.MIB)
        self.assertEqual(memory["additional_payload_bytes"], 1169817600)
        self.assertLess(memory["additional_payload_bytes"], 1536 * multi.MIB)
        deployment = {"assets": {"deployment-q4.gguf": {"sha256": "test-deployment"}}}
        recipe = assets.variant_recipe("qwen3-0.6b", deployment)
        self.assertEqual(recipe["layers"], list(range(28)))
        self.assertEqual((recipe["hidden"], recipe["ffn"]), (1024, 3072))
        self.assertNotEqual(recipe, assets.variant_recipe("qwen3-4b", deployment))

    def test_snapshot_checks_checkpoint_metadata_and_every_projection(self):
        model = {**self.model, "hidden": 8, "intermediate": 4}
        with tempfile.TemporaryDirectory() as directory, patch.dict(assets.MODELS, {"test-all": model}):
            root = Path(directory)
            config = {**model["checkpoint"], "architectures": [model["architecture"]],
                      "hidden_size": 8, "intermediate_size": 4, "num_hidden_layers": 28}
            (root / "config.json").write_text(json.dumps(config))
            for filename in model["tokenizer"]:
                (root / filename).write_bytes(b"fixture")
            names = [name for name, _ in assets.projection_names(model)]

            def write_file(selected):
                data = {name: {"shape": [4, 8], "dtype": "BF16", "data_offsets": [i * 64, (i + 1) * 64]}
                        for i, name in enumerate(selected)}
                header = json.dumps(data).encode()
                (root / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") +
                                                         header + bytes(64 * len(selected)))

            write_file(names)
            assets.validate_snapshot(root, "test-all")
            write_file(names[:-1])
            with self.assertRaisesRegex(ValueError, r"layers\.27\.mlp\.gate_proj"):
                assets.validate_snapshot(root, "test-all")
            config["head_dim"] = 64
            (root / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "head_dim"):
                assets.validate_snapshot(root, "test-all")

    def test_coverage_rejects_duplicate_missing_and_prefill_records(self):
        args = SimpleNamespace(model="qwen3-0.6b")
        cases = [{"case": "probe", "decode_steps": 2}]
        ops = [{"case": "probe", "token": token, "layer": layer, "projection": projection}
               for token in (0, 1) for layer in range(28) for projection in (0, 1)]
        multi.verify_coverage(args, "probe", cases, ops)
        with self.assertRaisesRegex(ValueError, "expected 56"):
            multi.verify_coverage(args, "probe", cases, ops[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            multi.verify_coverage(args, "probe", cases, [*ops[:-1], ops[0]])
        with self.assertRaisesRegex(ValueError, "unexpected"):
            multi.verify_coverage(args, "probe", cases, [*ops, {**ops[0], "token": -1}])

    def test_adaptation_tracks_each_precision_axis_and_fallback(self):
        registry = ["wfp32-afp32", "w4-a8", "w4-a4"]
        row = {"layer": 27, "projection": 1, "hardware": 0, "precision": "w4-a8",
               "previous_precision": "-", "switched": 0, "fallback": 0, "fallback_reason": "none",
               "loaded_mask": 7, "calibrated_mask": 7, "eligible_mask": 3, "unloaded_mask": 0,
               "no_policy_mask": 0, "out_of_range_mask": 0, "error_budget_mask": 4}
        rows = [row, {**row, "previous_precision": "w4-a8", "precision": "w4-a4", "switched": 1,
                      "eligible_mask": 5, "error_budget_mask": 2},
                {**row, "previous_precision": "w4-a4", "precision": "wfp32-afp32", "switched": 1,
                 "fallback": 1, "fallback_reason": "hardware_unavailable", "hardware": -1,
                 "calibrated_mask": 0, "eligible_mask": 0, "error_budget_mask": 0}]
        result = multi.adaptation_metrics(rows, registry)
        self.assertEqual(result["transition_counts"], {"precision": 2, "weight": 1, "activation": 2})
        self.assertEqual(result["candidate_rejections"]["error_budget"], 2)
        self.assertEqual(result["candidates_considered_histogram"], {"0": 1, "3": 2})
        self.assertEqual(result["fallback_reasons"], {"hardware_unavailable": 1})
        self.assertEqual(result["by_layer_projection"]["27.gate"]["counts"]["w4-a4"], 1)


if __name__ == "__main__":
    unittest.main()
