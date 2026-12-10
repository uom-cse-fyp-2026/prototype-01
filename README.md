# NeuroMinds Prototype 01

A CPU inference prototype that chooses activation precision for selected transformer projections during decoding. Build once and select Qwen3-4B, Qwen3-8B, or Mistral-7B-v0.3 for each experiment.

```bash
just setup
just build --model qwen3-4b --model qwen3-8b
just run --model mistral-7b-v0.3
just generate --model qwen3-8b --prompt 'Explain activation quantization.'
```

See the [Ubuntu workflow and experiment design](docs/PROTOTYPE_01.md) for setup alternatives, job control, benchmarks, and tests.

See the [multi-precision experiment](docs/multi-precision.md) for the Qwen3-4B precision matrix, Linux validation, and quick and full benchmark commands.
