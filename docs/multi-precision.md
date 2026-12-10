# Qwen3-0.6B all-layer FFN experiment

The executor adapts the gate and up projections of all 28 transformer blocks during single-token CPU decode. The catalog expands the all-layer selection to blocks 0 through 27. The same list drives Q4_K_M conversion, variant packing, graph dispatch, calibration, and evaluation. The native runner checks that each decode step executes exactly 56 projections, with one gate and one up projection per block. Prefill, attention, FFN down projections, normalization, embeddings, the output head, and the F16 key and value cache follow the existing llama.cpp path.

The official checkpoint is Qwen/Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`. It has 1024 hidden dimensions, 3072 FFN intermediate dimensions, 16 attention heads, 8 key/value heads, 128 dimensions per head, and tied BF16 token embeddings. Asset preparation checks the catalog against the pinned metadata and validates the Safetensors projection shapes and payload boundaries. [Official checkpoint configuration](https://huggingface.co/Qwen/Qwen3-0.6B/raw/c1899de289a04d12100db370d81485cdf75e47ca/config.json)

## Run on the Linux VM

After these changes are committed and available on GitHub, switch to `All-layer-adaptation` from the Linux checkout. The runner requires x86-64 with AVX2, FMA, F16C and BMI2. The build disables AVX-512, VNNI and AMX. Plan for the checkpoint, BF16 and deployment GGUFs, a toolchain and temporary conversion files. Use the same thread count for calibration and evaluation.

```bash
cd ~/prototype-01
git fetch origin
git switch All-layer-adaptation
git pull --ff-only
lscpu
df -h .
free -h
just setup
just build --model qwen3-0.6b
just test
bash ./nm llm-multi validate
```

`just setup` and `just build` run through tmux. Wait for each job to finish successfully before continuing. Use `just status` and `just logs` to inspect the job. The `validate` command runs without model downloads. It checks all 21 kernels and exercises a synthetic Qwen3 decoder with 28 blocks, two projections per block, and explicit prefill and decode coverage checks.

Run the quick profile in one command after validation.

```bash
bash ./nm llm-multi quick --model qwen3-0.6b --threads 8 \
  --results results/llm-multi/qwen3-0.6b-quick
```

The same stages can run individually.

```bash
bash ./nm llm-multi prepare --model qwen3-0.6b
run=results/llm-multi/qwen3-0.6b-quick
bash ./nm llm-multi validate-model --model qwen3-0.6b --threads 8 --results "$run"
bash ./nm llm-multi calibrate --model qwen3-0.6b --threads 8 --results "$run"
bash ./nm llm-multi benchmark --model qwen3-0.6b --threads 8 --results "$run"
bash ./nm llm-multi analyze --results "$run"
```

Run the extended profile with the separate results directory below.

```bash
bash ./nm llm-multi full --model qwen3-0.6b --threads 8 \
  --results results/llm-multi/qwen3-0.6b-full
```

The quick profile runs the synthetic checks and one-token checkpoint smoke tests for each precision and the multi-scored fallback before calibration. Checkpoint validation requires each of those tokens to execute all 56 projections. Calibration uses four prompts with eight teacher-forced tokens each in both idle and contended conditions. The quick profile also uses one of those prompts for each stress distribution. This gives each precision, projection, and hardware condition 32 distinct clean calibration inputs, above the minimum of 16. The full policy grid contains 2352 cells.

Timing uses three disjoint held-out prompts with eight tokens each, two repetitions, and idle and contended workloads. The 25 timing modes cover stock, the original guard and binary scored inspectors, each of the 21 forced configurations, and multi-scored execution. The existing W4/AFP32 and W4/A8 paths appear once each among the forced results. The full profile uses larger samples, transition workloads, and held-out stress measurements. Both profiles discard a warm-up for each timing process. Progress prints completed batches, elapsed time, and a phase ETA based on newly measured batches. Resume with the same model, settings, binary, host, and results directory to reuse completed traces and published calibration policies.

The default combined projection error budget is `--combined-error-budget 0.10`, an exploratory 10% relative L2 limit against original checkpoint weights. The legacy guard retains its existing 3% activation-only criterion. To change the experimental budget, supply the same value in calibration and benchmarking or use `quick` with a new output directory. `--risk-k` defaults to 10. `--variant-memory-mib` defaults to 1536 MiB and limits additional resident tensor payload. `--peak-memory-mib`, if supplied, is a separate post-run eligibility condition on process peak RSS.

## Memory for all 56 matrices

Each matrix represents 3,145,728 original values. The payload sizes below follow the pinned GGML block layouts.

| Format | Bytes per matrix | Total MiB | Additional variant payload |
|---|---:|---:|---|
| F32 | 12,582,912 | 672.000 | Yes, includes the required fallback |
| Q8_0 | 3,342,336 | 178.500 | Yes |
| Q6_K | 2,580,480 | 137.813 | Yes |
| Q4_K | 1,769,472 | 94.500 | Reused from the deployment file |
| Q3_K | 1,351,680 | 72.188 | Yes |
| Q2_K | 1,032,192 | 55.125 | Yes |
| **Additional total** | | **1,115.625** | **1,169,817,600 bytes** |

The default **1536 MiB** additional residency budget covers all five sidecars. The all-layer adaptive run requires their complete tensor sets and fails on a missing or over-budget variant. The packing process holds at most 684 MiB of tensor payload at once, including one F32 input matrix. Export can stage about 1344 MiB of F32 payload on disk while the spool and reference GGUF coexist. Packing can stage about 1787.625 MiB across the reference GGUF and the five sidecars. These are payload estimates. The enclosing workspace also needs space for the checkpoint, conversion output, GGUF headers, and any cached assets. `weight-memory.json` records actual sidecar file sizes. Timed processes record peak RSS separately.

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

The runtime shares peak-to-RMS and compatible activation preparation between the two projections. It scores each projection's eligible candidates independently using `(1 - predicted_error)^k / predicted_microseconds`. The estimate includes the timed kernel, activation preparation, dispatch, inspection, and switching costs. WFP32/AFP32 is the fallback when the scheduler reading is unavailable, memory pressure is high, or no candidate qualifies. The original guard and binary scored inspectors retain their W4/AFP32 fallback.

| Output | Purpose |
|---|---|
| `summary.md` | Human-readable comparison against the fastest eligible static configuration in each condition, with observed adaptive selections and transitions |
| `summary.csv` and `summary.json` | Per-mode throughput, decode and projection latency, prefill, time to first token, controller overhead, numerical errors, RSS, and held-out prompt perplexity |
| `adaptation.json` | Selection counts and percentages by precision, weight, activation, layer, projection, and sensed hardware, plus transition counts, candidate availability, rejections, fallback reasons, and adaptive trajectory audits |
| `multi-policy.json` and `multi-policy.txt` | Policy grid coverage, missing calibration, policies above the quality budget across their feature range, and the native policy |
| `weight-memory.json` and `variants.json` | Tensor payloads, measured sidecar file storage, staging estimates, and preparation identity |
| `manifest.json`, `lscpu.txt`, and raw `.tsv` traces | Workload and hardware identity and per-decision observations |

Static and multi-precision adaptive eligibility use the same paired held-out trajectory. Legacy adaptive errors use a replay on the paired inputs. The adaptive trajectory audit separately measures observed error-budget violations when the model forwards its own adaptive outputs. Both audits run outside throughput measurement because reference calculations add work. Inspect `adaptation.json` for zero transitions, limited eligibility, or concentrated fallback reasons. A run can complete with one selected precision. Teacher-forced time to first token is time to the first available logits. Held-out prompt perplexity is a separate model-quality metric, measured over the supplied prompt continuations.
