#!/usr/bin/env python3
"""Capture a one-token BF16 PyTorch reference at the selected FFN projections."""

import argparse
import json
import os
from pathlib import Path
import sys

from llm_assets import MODELS, atomic_json, model_python, request_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--snapshot", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.threads < 1 or not args.prompt.strip():
        parser.error("Supply a positive thread count and a nonempty prompt")
    if args.snapshot is None:
        snapshot = request_snapshot(args.model)
        python = model_python(convert=True)
        os.execv(python, [str(python), __file__, *sys.argv[1:], "--snapshot", str(snapshot)])

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    model = AutoModelForCausalLM.from_pretrained(
        args.snapshot, dtype=torch.bfloat16, local_files_only=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    prefix = tokenizer(args.prompt, return_tensors="pt")
    captured = {}

    def capture(name):
        def callback(_module, inputs, output):
            x = inputs[0].detach().float().contiguous()
            y = output.detach().float().contiguous()
            if x.shape[-2] != 1 or y.shape[-2] != 1:
                raise RuntimeError(f"{name} received a multi-token input")
            captured[name] = {"activation": x, "output": y}
        return callback

    with torch.inference_mode():
        prefill = model(**prefix, use_cache=True)
        token = prefill.logits[:, -1:].argmax(dim=-1)
        handles = []
        for layer in MODELS[args.model]["projections"]:
            ffn = model.model.layers[layer].mlp
            for name in ("gate_proj", "up_proj"):
                handles.append(getattr(ffn, name).register_forward_hook(capture(f"{layer}.{name}")))
        try:
            result = model(input_ids=token, past_key_values=prefill.past_key_values, use_cache=True)
        finally:
            for handle in handles:
                handle.remove()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(captured, args.output / "projections.pt")
    atomic_json(args.output / "reference.json", {"model": args.model,
        "revision": MODELS[args.model]["revision"], "format": "BF16 PyTorch", "threads": args.threads,
        "prefix_token_ids": prefix.input_ids[0].tolist(), "decode_token_id": token.item(),
        "next_token_id": result.logits[0, -1].argmax().item(),
        "shapes": {name: {key: list(value.shape) for key, value in tensors.items()}
                   for name, tensors in captured.items()}})
    print(json.dumps({"output": str(args.output), "captured": len(captured)}))


if __name__ == "__main__":
    main()
