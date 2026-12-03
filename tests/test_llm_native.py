#!/usr/bin/env python3
"""Exercise both complete decoder graphs with tiny generated GGUF fixtures."""

import argparse
from array import array
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import llm_experiment as experiment

WIDTH = 256
FFN = 512
TOKENS = ["<unk>", "<s>", "</s>", "▁"] + [f"<0x{i:02X}>" for i in range(256)]


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def value(kind, v):
    if kind == 8:
        return string(v)
    if kind == 9:
        subtype, data = v
        return struct.pack("<IQ", subtype, len(data)) + b"".join(value(subtype, item) for item in data)
    return struct.pack({4: "<I", 5: "<i", 6: "<f", 7: "<?"}[kind], v)


def metadata(arch):
    return [
        ("general.architecture", 8, arch),
        ("general.name", 8, f"NeuroMinds synthetic {arch} graph"),
        ("general.file_type", 4, 0),
        (f"{arch}.context_length", 4, 512),
        (f"{arch}.embedding_length", 4, WIDTH),
        (f"{arch}.block_count", 4, 1),
        (f"{arch}.feed_forward_length", 4, FFN),
        (f"{arch}.attention.head_count", 4, 4),
        (f"{arch}.attention.head_count_kv", 4, 4),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-5),
        (f"{arch}.rope.dimension_count", 4, 64),
        ("tokenizer.ggml.model", 8, "llama"),
        ("tokenizer.ggml.tokens", 9, (8, TOKENS)),
        ("tokenizer.ggml.scores", 9, (6, [0.0] * len(TOKENS))),
        ("tokenizer.ggml.token_type", 9, (5, [2, 3, 3, 1] + [6] * 256)),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.ggml.unknown_token_id", 4, 0),
        ("tokenizer.ggml.add_bos_token", 7, True),
    ]


def tensor_shapes(arch):
    dims = {
        "token_embd.weight": (WIDTH, len(TOKENS)),
        "output_norm.weight": (WIDTH,),
        "output.weight": (WIDTH, len(TOKENS)),
        "blk.0.attn_norm.weight": (WIDTH,),
        "blk.0.attn_q.weight": (WIDTH, WIDTH),
        "blk.0.attn_k.weight": (WIDTH, WIDTH),
        "blk.0.attn_v.weight": (WIDTH, WIDTH),
        "blk.0.attn_output.weight": (WIDTH, WIDTH),
        "blk.0.ffn_norm.weight": (WIDTH,),
        "blk.0.ffn_gate.weight": (WIDTH, FFN),
        "blk.0.ffn_up.weight": (WIDTH, FFN),
        "blk.0.ffn_down.weight": (FFN, WIDTH),
    }
    if arch == "qwen3":
        dims["blk.0.attn_q_norm.weight"] = (64,)
        dims["blk.0.attn_k_norm.weight"] = (64,)
    return dims


def write_fixture(path, arch):
    rng = random.Random(41)
    info, weights = {}, bytearray()
    for name, dims in tensor_shapes(arch).items():
        count = dims[0] * (dims[1] if len(dims) == 2 else 1)
        data = array("f", ((1.0 if len(dims) == 1 else rng.uniform(-.08, .08)) for _ in range(count)))
        info[name] = (dims, len(weights))
        weights += data.tobytes()
        weights += bytes(-len(weights) % 32)
    attrs = metadata(arch)
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(info), len(attrs)))
    for name, kind, item in attrs:
        header += string(name) + struct.pack("<I", kind) + value(kind, item)
    for name, (dims, offset) in info.items():
        header += string(name) + struct.pack("<I", len(dims))
        header += struct.pack(f"<{len(dims)}Q", *dims)
        header += struct.pack("<IQ", 0, offset)
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(bytes(-len(header) % 32))
        stream.write(weights)


def verify(binary, quantizer, arch):
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / f"{arch}.gguf"
        output = Path(folder) / f"{arch}.q4.gguf"
        request = Path(folder) / "requests.txt"
        policy = Path(folder) / "policy.txt"
        write_fixture(source, arch)
        subprocess.run([quantizer, "--tensor-type", r"^blk\.0\.ffn_(gate|up)\.weight$=q4_k",
                        str(source), str(output), "Q4_K_M", "1"], check=True, capture_output=True)
        text = "Small fixtures exercise the complete transformer graph."
        request.write_text("fixture\tgeneration-timing\tidle\t0\t3\t" + text.encode().hex() + "\n")
        policy.write_text("0 0 100 1 .5 0 1\n0 1 100 1 .5 0 0\n")
        for mode in ("stock", "fp32", "a8", "probe", "parallel-probe", "activation", "adaptive"):
            args = [binary, "--model", str(output), "--mode", mode, "--requests", str(request),
                    "--threads", str(min(2, len(os.sched_getaffinity(0)))), "--context", "512",
                    "--stress", "clean", "--arch", arch, "--width", str(WIDTH), "--depth", "1",
                    "--layers", "0"]
            if mode in ("activation", "adaptive"):
                args += ["--policy", str(policy)]
            result = subprocess.run(args, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"{arch}/{mode}: {result.stderr}")
            rows = [line.split("\t") for line in result.stdout.splitlines()]
            operations = [row for row in rows if row[0] == "op"]
            if len(operations) != (0 if mode == "stock" else 6):
                raise AssertionError(f"{arch}/{mode}: incorrect number of executed projections")
            if mode == "activation" and {int(row[4]) for row in operations} != {0, 1}:
                raise AssertionError(f"{arch}: adaptive siblings failed to select two different paths")
            if not any(row[0] == "result" and row[4] == "3" for row in rows):
                raise AssertionError(f"{arch}/{mode}: no completed decode")
        alias = "qwen3-4b" if arch == "qwen3" else "mistral-7b-v0.3"
        fixture = {**experiment.MODELS[alias], "hidden": WIDTH, "layers": 1, "projections": [0]}
        args = SimpleNamespace(model=alias, threads=1, context=512)
        with patch.object(experiment, "BINARY", Path(binary)), patch.dict(experiment.MODELS, {alias: fixture}):
            cases, projections = experiment.native(
                args, Path(folder), "driver", output, "probe",
                [experiment.request("wrapper", text, task="generation-timing", tokens=3)],
            )
        if len(cases) != 1 or cases[0]["decode_steps"] != 3 or len(projections) != 6:
            raise AssertionError(f"{arch}: Python/native experiment protocol mismatch")
    print(f"{arch}: seven native modes completed a full synthetic decode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    binary, quantizer = (str((args.build / "bin" / name).resolve()) for name in ("nm-llm", "llama-quantize"))
    subprocess.run([binary, "--self-test"], check=True)
    for arch in ("qwen3", "llama"):
        verify(binary, quantizer, arch)
