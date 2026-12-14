# Qwen3-0.6B all-layer FFN experiment

The executor adapts the gate and up projections of all 28 transformer blocks during single-token CPU decode. The catalog expands the all-layer selection to blocks 0 through 27. The same list drives Q4_K_M conversion, variant packing, graph dispatch, calibration, and evaluation. The native runner checks that each decode step executes exactly 56 projections, with one gate and one up projection per block. Prefill, attention, FFN down projections, normalization, embeddings, the output head, and the F16 key and value cache follow the existing llama.cpp path.

The official checkpoint is Qwen/Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`. It has 1024 hidden dimensions, 3072 FFN intermediate dimensions, 16 attention heads, 8 key/value heads, 128 dimensions per head, and tied BF16 token embeddings. Asset preparation checks the catalog against the pinned metadata and validates the Safetensors projection shapes and payload boundaries. [Official checkpoint configuration](https://huggingface.co/Qwen/Qwen3-0.6B/raw/c1899de289a04d12100db370d81485cdf75e47ca/config.json)

## Run on the Linux VM

Run from the Linux checkout of `All-layer-adaptation` once it contains these changes. The CPU path requires AVX2, FMA, F16C, and BMI2. The report generator uses matplotlib in the same Python environment as `nm`.

```bash
cd ~/prototype-01
git switch All-layer-adaptation
just setup
just build --model qwen3-0.6b
```

Setup and build run through tmux. Wait for both jobs to finish successfully using `just status` and `just logs`. Then run the VM tests and plan the quick experiment.

```bash
source ./env.sh
"$NM_PYTHON" -m pip --version >/dev/null 2>&1 || "$NM_PYTHON" -m ensurepip
"$NM_PYTHON" -m pip install matplotlib
just test
just test-llm
bash ./nm llm-multi plan --profile quick --threads 8
quick_run="results/llm-multi/qwen3-0.6b-quick-$(date -u +%Y%m%dT%H%M%SZ)"
bash ./nm llm-multi quick --threads 8 --results "$quick_run"
```

Run the research profile in a separate results directory. The planning command estimates decode hours from the assumed token rate and the configured workload. Audits, CPU waiting, prefill, and retries add wall time. Set `--estimated-decode-tps` using the VM quick measurements.

```bash
bash ./nm llm-multi plan --profile full --threads 8 --estimated-decode-tps 10
full_run="results/llm-multi/qwen3-0.6b-full-$(date -u +%Y%m%dT%H%M%SZ)"
bash ./nm llm-multi calibrate --profile full --threads 8 --results "$full_run"
bash ./nm llm-multi benchmark --profile full --threads 8 --results "$full_run"
bash ./nm llm-multi analyze --results "$full_run"
```

Use the same flags and results directory to resume. A successful run is identified by the model revision, model and variant hashes, native binary and source hashes, Git commit, prompt split, candidate grid, hardware allocation, monitoring thresholds, and profile. Its stages reuse validated native traces and reject a mismatched experiment identity. Use a new directory when changing an experiment setting or transferring the run to a different CPU allocation. If matplotlib is unavailable, the benchmark still writes measured data and tables. Install it and rerun `analyze` for the plots.

With GNU time installed, `bash ./nm llm-multi prepare --measure-preparation` records missing export and packing RSS for an existing variant cache using temporary files.

The quick profile has four fitting prompts, four calibration-validation prompts, and three held-out timing prompts. The full profile has 36 fitting prompts, 27 calibration-validation prompts, and 45 held-out timing prompts, with five randomized timing sessions in each hardware condition. Clean, spike, and mixed versions of a prompt stay in its assigned split. The quick profile also checks all 21 configurations and the fallback against the actual model before calibrating. The standalone native VM tests check all 56 projections per decode step on a synthetic all-layer decoder.

Agree on a model-quality threshold and any peak RSS limit before calibration if those limits are part of the research comparison. Pass `--max-relative-perplexity-increase` as a fraction above the BF16 reference, and `--peak-memory-mib` in MiB on both commands. With no agreed quality threshold, the report presents perplexity as a trade-off and uses local error and memory to assess eligibility. `--variant-memory-mib` caps additional resident tensor payload and defaults to 1536 MiB.

## Calibration methodology

The earlier Pareto inspector fits a residual-based line for its binary FP32/A8 decision and ranks k by speed subject to a floor on one minus mean projection error. This experiment searches the same grid of 13 values. It fits a separate weight-only, activation-only, and joint error predictor for each layer, projection, precision, and hardware condition. Peak-to-RMS and Q8_K residual are compared on the independent calibration-validation prompts. The residual is shared between gate and up and its Q8_K representation is reused when selected. The workflow records prediction error, coverage, false-safe and false-rejection counts, and measured feature time before choosing a predictor.

Replay calls the same native selector used for inference. Every decision considers the full registry, candidate availability, calibration coverage, feature range, and the estimated joint error with its empirical safety margin. It scores eligible candidates using `(1 - estimated_joint_error)^k / estimated_microseconds`. Estimated cost includes kernel, dispatch, activation preparation, and measured feature-extraction and inspection costs. Sequential replay retains the previous precision and estimates switching penalties using the dispatch history update used by runtime. Replay uses paired per-candidate dispatch durations as inputs to that estimate. Actual transition costs can differ on the adaptive trajectory. Compatible gate and up preparations share work.

Replay feasibility requires every selected projection to meet the configured measured local budget, which defaults to 10% relative L2. A mean-error accuracy proxy is reported through the mean error and plays no role in feasibility. The workflow ranks feasible replay policies by estimated projection time, then measures the leading finalists on clean calibration-validation requests. It chooses the fastest native-validated finalist whose actual trajectory meets the local limit and configured memory and quality constraints. If the initial finalists fail, it continues through the replay-feasible list. If no policy qualifies, `k-search.json` records infeasibility and benchmarking cannot start. Runtime loads the global k, feature, and budget from the keyed, frozen policy.

The error margin reflects the largest fitting-set underprediction per cell. Coverage on new inputs is measured empirically. The projection reference uses original checkpoint weights widened to FP32 with the matching unquantized activation. Paired probes forward the common clean W4/AFP32 trajectory and compare candidate outputs on identical inputs. Separate adaptive and static audits forward their own selected outputs and compare their local projections on those trajectories. The 10% limit describes a local numerical measurement. Full-model quality is assessed separately.

## CPU allocation and workloads

The selection stage samples per-CPU activity across several intervals and records `lscpu -e`, allowed affinity, cpuset information, SMT siblings, NUMA topology, steal, pressure, and available memory. It prefers quiet physical cores on one NUMA node. Use `--cpu-list` to specify a permitted list with exactly `--threads` CPU IDs. Timing, calibration, and evaluation all inherit the selected mask. Before a native run the same cores must again pass the preflight. Affinity limits where these processes can run and the VM may still schedule other users on those CPUs.

The default preflight uses four 0.5-second intervals, at most 20% busy time per selected CPU or SMT sibling, and at most 5% steal. During execution the monitor estimates external CPU usage by subtracting the native process's CPU ticks, including intentional contention threads, from selected-core activity. It records worker masks and scheduler wait. The default contamination rule requires three consecutive over-threshold intervals at a 10% external busy limit, or any observed worker affinity violation. Memory, steal, and busy unselected siblings can also invalidate a run. Rejection and up to two retries are recorded. All observation thresholds and waiting limits are CLI flags. CPU activity and thread accounting have interval and kernel tick granularity.

On a shared VM, use `--allow-busy-cpus` for a best-effort run. The harness pins workers to a fixed set of permitted CPUs, prefers separate physical cores, and starts immediately. CPU load and memory telemetry remain available, and worker affinity still applies. The report labels timings as best-effort because concurrent VM activity can affect throughput and latency. The idle workload has no contention injected by the harness. Use a new results directory when changing this setting, and supply the same flag when resuming or benchmarking a best-effort calibration.

```bash
run="results/llm-multi/qwen3-0.6b-quick-best-effort-$(date -u +%Y%m%dT%H%M%SZ)"
bash ./nm llm-multi quick --threads 8 --allow-busy-cpus --results "$run"
```

The full profile runs idle, controlled contention, and four equal-token phases of idle, contention, idle, and contention. Controlled workers run only on selected CPUs. Short prompts are repeated as needed to provide identical teacher-forced continuations across modes. The trace records phase start times, the observed hardware state, changes in precision, and latency. Set `--transition-tokens` and `--quality-tokens` high enough for the fastest mode to meet `--min-phase-seconds`. The default minimum is 0.75 seconds and the native hardware monitor samples approximately every 250 ms. Phase response estimates depend on the scheduler counters exposed by the VM. The harness records missing detections.

## Baselines and quality

Stock llama.cpp and the 21 static precisions share workload, context, warm-up, thread count, affinity, and deployment assets with adaptive execution. Local errors are unavailable for stock. Static baselines are ranked on calibration-validation prompts before held-out runs. The held-out report also shows the strongest observed eligible static mode as a descriptive comparison. Each transition comparison keeps one static precision throughout the complete workload.

WikiText-2 raw test is independent of the prompt suite. Each selected non-overlapping token window has a configurable unscored prefix, single-token teacher-forced decoding, and one scored next-token target per decode position. The native runner checks projection coverage at each step and the workflow compares token-window fingerprints across modes and hardware conditions. The report includes NLL and perplexity for BF16, stock, all 21 static modes, and the frozen adaptive policy. With the full defaults, 32 windows each contribute 128 scored tokens per mode and condition. BF16 execution failures are recorded as unavailable. The BF16 full-model reference and the FP32 local projection reference have different roles.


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

Alternative variants are prepared from the original Safetensors projection weights, retaining their checkpoint values in the F32 reference and applying the pinned GGML reference quantizers to derive W8, W6, W3 and W2. W4 uses the existing deployment tensor. WFP32 widens BF16 checkpoint values and carries the precision of those original values. Variant files contain only the selected gate and up matrices. They are cached under `.deps/llm-assets` with model revision, tensor shape and deployment provenance. Runtime dispatch reuses the loaded buffers across tokens. Shape, type, stride, block alignment and finite quantization metadata are verified before use. Full runs retain every supported variant. Calibration reports which weights have any cell that can meet the budget across its fitted range, for future pruning research.

ABF16 rounds activations to BF16, then widens them for the existing MLIR FP32 dot. A4 uses signed lanes in `[-8, 7]` and A6 in `[-32, 31]`, with a block scale and Q8_K sums where the GGML kernel requires them. These activations occupy INT8 lanes. Their preparation time includes scaling and lane and metadata construction. WFP32/A8 and WFP32/A4 additionally expand the quantized activations to FP32 for the MLIR dot. The integer paths use the existing GGML AVX2 mechanisms and report their actual layout.

## Experiment artifacts

| File | Contents |
|---|---|
| `manifest.json`, `splits.json`, `cpu-selection.json` | Model, code, run configuration, frozen CPU allocation, prompt groups, topology and preflight samples |
| `k-search.json`, `multi-policy.json`, `multi-policy.txt` | All grid results for both predictors, native validation results, the selected policy and its identity |
| `prediction-validation.json`, `prediction-summary.json` | Calibration-validation diagnostics by cell, stress condition and precision |
| `static-validation.json`, `summary.csv`, `summary.json`, `summary.md` | Preselected static baselines and final held-out comparisons |
| `quality.json`, `numerical.json`, `held-out-stress.json` | WikiText-2 scores, paired and actual trajectory numerical errors, and full-profile stress probes |
| `memory.json`, `weight-memory.json`, `variants.json` | Native peak RSS, variant payload and file sizes, model sizes and preparation estimates. New offline export and pack runs also record peak RSS when GNU time is installed. Cached preparations made without those readings are reported as unavailable. |
| `adaptation.json`, `dynamic-selections.json`, `dynamic-phases.json` | Selection distributions, rejections, fallbacks, switches, phase response and two-step reversals |
| `timing-breakdown.json`, `cpu-activity.json`, per-run TSV and CPU logs | Latency and overhead components, raw observations, worker affinity, scheduler wait and rejected attempts |
| `plots/` | Calibration objective and Pareto frontier, performance trade-offs, layer heatmaps, phase selection, overhead and CPU activity |

Controller overhead adds shared activation preparation, feature extraction, the remaining inspection work, and dispatch before the earliest projection kernel starts. Lookup and scoring shares a timer with inspection bookkeeping. The background monitor reports its CPU time separately. Transition dispatch is measured separately on switched projections and the scoring penalty is reported as a modeled cost. The report tests the 5% target against measured inspector time and records session variability and a paired prompt-bootstrap throughput interval.
