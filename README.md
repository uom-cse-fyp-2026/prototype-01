# NeuroMinds Prototype 01

A CPU inference prototype that chooses weight and activation precision for the gate and up projections of every Qwen3-0.6B block during decoding.

```bash
just setup
just build --model qwen3-0.6b
bash ./nm llm-multi validate
bash ./nm llm-multi quick --threads 8 --results results/llm-multi/qwen3-0.6b-quick
```

See the [Ubuntu workflow and experiment design](docs/PROTOTYPE_01.md) for setup alternatives, job control, benchmarks, and tests.

See the [multi-precision experiment](docs/multi-precision.md) for the all-layer workflow, variant memory, Linux validation, and report fields.
