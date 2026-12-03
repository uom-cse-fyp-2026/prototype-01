#!/usr/bin/env python3
"""Regression checks for the model-selection and frozen-guard contracts."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import llm_assets as assets
import llm_experiment as experiment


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


if __name__ == "__main__":
    unittest.main()
