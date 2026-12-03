# NeuroMinds Prototype 01

This prototype runs complete decoder-only LLM inference on an x86-64 Linux CPU. One build supports Qwen3-4B, Qwen3-8B, and Mistral-7B-v0.3. Use the model alias at runtime.

## Ubuntu workflow

Install the project-local Python and LLVM toolchain with `just setup`. This uses tmux, curl, tar, bzip2, and flock on the VM and installs prebuilt packages under `.deps/`. Use `just status` to check completion. With an existing toolchain, supply matching `mlir-opt`, `mlir-translate`, and `llc` using `just build --llvm-bin /path/to/llvm/bin`. The build also needs CMake, Ninja, a C++ compiler, and Python 3.11 or newer with venv support. CPU kernels require AVX2, FMA, F16C, and BMI2. Check available disk for the checkpoints and both GGUF artifacts, and available RAM for the BF16 reference run.

~~~bash
just build
just build --model qwen3-4b --model qwen3-8b
just run --model mistral-7b-v0.3
just status
just logs
just generate --model qwen3-8b --prompt 'Explain activation quantization.' --max-new-tokens 64
just test-llm
~~~

The first experiment or generation for a model can download its checkpoint, convert it to BF16 GGUF, quantize its Q4 deployment, and calibrate a frozen policy. Build prefetches checkpoint files only. The model catalog pins the checkpoint revisions and the llama.cpp source. Model assets live under `.deps/`. They are managed independently from the compiled runner and stored outside Git. Large conversions are published atomically after validation.

`just build` and `just run` start tmux jobs and attach from an interactive SSH terminal. Inside an existing tmux session or without an interactive terminal, the new job starts detached. Press Ctrl+B then D to leave the pane while the job continues. Use `just attach`, `just status`, and `just logs` to follow it. With `--model`, build starts checkpoint prefetch alongside compilation once the download tooling is ready. Multiple checkpoints are fetched in order, with parallel shard downloads within each checkpoint. Check for a successful build before starting the experiment.

Results go to `results/llm/<model>/<UTC timestamp>/`. Use `--results <existing directory>` to resume an interrupted campaign with the same model, CPU configuration, seed, and corpus. Use `--threads` and `--context` to choose a runtime profile. A full default campaign includes calibration, held-out activation replays, BF16-relative perplexity, and 540 timed generations. It is a long CPU job.

## Adaptive path

Stock llama.cpp handles loading, prefill, KV cache, and the decoder. During single-token decode the FFN gate and up projections in four blocks share a prepared activation and make individual precision decisions. The two paths use identical Q4_K weights. The fast path passes a ggml Q8_K activation to the optimized CPU dot product. The conservative path unpacks one weight row into reusable FP32 scratch and calls the MLIR/LLVM-generated vector dot. The activation and quantization inspectors compute the peak-to-RMS and Q8_K residual from one shared activation. The hardware inspector samples Linux scheduler wait and available memory in the background. Unavailable or stale readings select the conservative path.

The scalar guard is compiled with MLIR and uses per-projection thresholds frozen from disjoint calibration prompts. The 3% budget measures only the activation error on the same packed weights. Final perplexity separately captures the effects of the full deployed model. Stress replays perturb a shadow activation while the clean forward pass supplies the next projection's input. On single-row decode the mixed-scale replay scales disjoint groups of channels. The benchmark keeps an unmodified stock-kernel mode, forced INT8 and FP32 modes, and an activation-only ablation.

Reports include Q4 versus BF16 perplexity, per-condition latency and memory, paired confidence intervals, guard outcomes, hardware state, switching, and serial versus worker-parallel inspection timing. Power and thermal counters are outside this CPU scheduling-pressure experiment.

To capture independent BF16 PyTorch tensors for one decode step, use `just reference --model qwen3-4b --prompt 'Explain activation quantization.' --output results/reference-qwen3-4b`. Close the native inference process first so the PyTorch model has the available memory.
