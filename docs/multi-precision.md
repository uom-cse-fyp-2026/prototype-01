# Multi-precision FFN experiment

The executor changes the gate and up projections in Qwen3-4B blocks 0, 12, 24 and 35 during single-token CPU decode. The Q4_K_M deployment remains the base model. Prefill, all other matrices, and the F16 key and value cache follow the existing runner. Legacy stock, FP32, INT8, guard and binary scored modes retain their existing kernels and policy formats.

## Run on the Linux VM

Run from the repository root on `multi-precision-executor`, after fetching your changes. Confirm the VM model and flags with `lscpu`. The runner requires x86-64 with AVX2, FMA, F16C and BMI2. The build disables AVX-512, VNNI and AMX. Plan for the checkpoint, BF16 and deployment GGUFs, a toolchain and temporary conversion files. For Qwen3-4B, reserving at least 25 GiB of free disk before setup is a practical starting point. Use the same thread count for both phases of any comparison.

```bash
lscpu
df -h .
free -h
just setup
just build --model qwen3-4b
just test
bash ./nm llm-multi validate
```

`just setup` and `just build` run through tmux. Wait for each job to finish successfully before continuing. Use `just status` and `just logs` to inspect the job. The validation command builds no assets and runs the native self-test and tiny Qwen3 and Llama fixture tests.

Run the quick profile in one command after validation.

```bash
bash ./nm llm-multi quick --threads 8 --results results/llm-multi/qwen3-4b-quick
```

The same stages can run individually.

```bash
bash ./nm llm-multi prepare --model qwen3-4b
bash ./nm llm-multi calibrate --model qwen3-4b --threads 8 --results results/llm-multi/qwen3-4b-quick
bash ./nm llm-multi benchmark --model qwen3-4b --threads 8 --results results/llm-multi/qwen3-4b-quick
bash ./nm llm-multi analyze --results results/llm-multi/qwen3-4b-quick
```

Run the extended profile with the separate results directory below.

```bash
bash ./nm llm-multi full --threads 8 --results results/llm-multi/qwen3-4b-full
```

The quick profile runs synthetic checks and a one-token model smoke test per precision before calibration. Calibration uses four fixed prompts with eight teacher-forced tokens each. Timing uses three disjoint held-out prompts with 12 tokens each, two repetitions, and idle and contended workloads. The full profile increases calibration and evaluation samples and adds transition workloads and held-out stress measurements. Both profiles use a discarded warm-up for timed full-model runs. The first run downloads and prepares assets. Later runs can resume with the same settings and results directory.

The default combined projection error budget is `--combined-error-budget 0.10`, an exploratory 10% relative L2 limit against original checkpoint weights. The legacy guard retains its existing 3% activation-only criterion. To change the experimental budget, supply the same value in calibration and benchmarking or use `quick` with a new output directory. `--risk-k` defaults to 10. `--variant-memory-mib` defaults to 1536 MiB and limits additional resident tensor payload. `--peak-memory-mib`, if supplied, is a separate post-run eligibility condition on process peak RSS.

Qwen3-4B's eight original F32 projection matrices require 760 MiB of the resident variant budget for the adaptive fallback.

## Formats and arithmetic

| Weights | AFP32 | ABF16 | A8 | A4 | A6 |
|---|---|---|---|---|---|
| WFP32, F32 checkpoint reference | FP32 direct | FP32 direct | FP32 numerical reference using Q8_K | FP32 numerical reference using A4 values in Q8_K | Unsupported |
| W8, Q8_0 | FP32 dequantized | FP32 dequantized | GGML Q8_0 dot | GGML dot with A4 values in Q8_0 | Unsupported |
| W6, Q6_K | FP32 dequantized | FP32 dequantized | GGML Q8_K dot | Unsupported | Unsupported |
| W4, Q4_K | Existing FP32 dequantized | FP32 dequantized | Existing GGML Q8_K dot | GGML dot with A4 values in Q8_K | GGML dot with A6 values in Q8_K |
| W3, Q3_K | FP32 dequantized | FP32 dequantized | GGML Q8_K dot | GGML dot with A4 values in Q8_K | Unsupported |
| W2, Q2_K | Unsupported | Unsupported | GGML Q8_K dot | Unsupported | Unsupported |

The matrix implements 16 primary and 5 additional configurations. The native test enumerates and verifies every implemented combination. W5 is outside scope. `build/llm/bin/nm-llm --list-precisions` lists the forced configuration names and resolved layouts. Benchmark runs invoke `--mode multi-forced --precision <name>` for each configuration and `--mode multi-scored` for adaptive selection.

```bash
bash ./nm llm-multi force --precision w4-a6 --threads 8 --results results/llm-multi/forced-a6
```

Alternative variants are prepared from the original Safetensors projection weights, retaining their checkpoint values in the F32 reference and applying the pinned GGML reference quantizers to derive W8, W6, W3 and W2. W4 uses the existing deployment tensor. WFP32 widens BF16 checkpoint values and carries the precision of those original values. Variant files contain only the selected gate and up matrices. They are cached under `.deps/llm-assets` with model revision, tensor shape and deployment provenance. Runtime dispatch reuses the loaded buffers across tokens. Shape, type, stride, block alignment and finite quantization metadata are verified before use.

ABF16 rounds activations to BF16, then widens them for the existing MLIR FP32 dot. A4 uses signed lanes in `[-8, 7]` and A6 in `[-32, 31]`, with a block scale and Q8_K sums where the GGML kernel requires them. These activations occupy INT8 lanes. Their preparation time includes scaling and lane and metadata construction. WFP32/A8 and WFP32/A4 additionally expand the quantized activations to FP32 for the MLIR dot. The integer paths use the existing GGML AVX2 mechanisms and report their actual layout.

## Calibration and reports

Each projection probe forwards the clean W4/AFP32 output to keep the decoder trajectory identical across candidates. A separate graph node computes weight-only, activation-only and joint relative L2 errors against the original F32 path on the identical input. The denominator is floored at `1e-12`. Activation-only evaluation uses the exact layout selected for the candidate, including Q8_0 for W8. Clean, spike and mixed calibration observations fit distinct predictors indexed by layer, projection, precision and scheduler condition. The upper joint-error estimate adds the largest fitted underprediction seen during calibration. It is an empirical estimate with bounded feature coverage.

The runtime shares peak-to-RMS and any common activation preparation between the two projections. It scores eligible candidates using `(1 - predicted_error)^k / predicted_microseconds`. Cost estimates include the timed kernel, full activation preparation and dispatch, plus observed inspection and a switching estimate. Calibration needs at least 16 distinct prompt/token observations per policy. The runner selects WFP32/AFP32 for stale or unavailable hardware or calibration, out-of-range features or no eligible candidate. It reserves that reference within the memory cap before optional variants. A missing or over-budget reference fails setup. In binary legacy modes the existing W4/AFP32 fallback still applies.

The output directory contains raw native traces, policy JSON, `lscpu.txt`, and `summary.csv`, `summary.json` and `summary.md`. Summaries include decode throughput, held-out prompt perplexity, process RSS, extra weight storage, path selection frequency and timing breakdowns. Static and multi-precision adaptive eligibility use the same paired held-out trajectory. Legacy adaptive errors use a replay on those paired inputs. An additional audit measures errors and budget violations along the adaptive model's own trajectory. Both audits run separately from decode timing because the reference calculations affect throughput. Stock mode reports its model-level latency, memory and perplexity baseline. Each condition compares the adaptive result with the highest-throughput static configuration that passes the same error and memory limits.
