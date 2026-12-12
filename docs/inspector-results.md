# Five inspector structures with the score-based decision
Qwen3-0.6B, 28 layers adaptive (56 places), 36 prompts x 16 words, 3 sessions, idle VM.
Time = inspector time per layer call (microseconds).

Normal (8-bit available), unified/eager/selective/optimized/cached:
time 2.511 / 2.920 / 2.896 / 2.520 / 3.293
tokens/s 21.08 / 20.91 / 21.04 / 21.03 / 21.08
same choices as unified: 100 / 96.5 / 97.1 / 96.6 / 96.8 %
(differences come from the hardware reading being unknown in about 3% of calls)

8-bit forced unavailable:
time 2.522 / 2.833 / 1.500 / 0.924 / 1.786
tokens/s 17.85 / 17.62 / 17.83 / 17.98 / 17.86
selective, optimized and cached skipped the input measurement on all 387,072 calls.

Conclusion: structure matters little (about 0.03% of the time per word).
Optimized (flat, early rejection) is best: equal to unified when eligible,
63% cheaper when 8-bit is unavailable. Hierarchy adds cost, the cache is slowest.

## After the worker fix (thread 0 measures the whole input), Qwen3-0.6B, 28 layers
Time = inspector time per layer per word. 36 prompts x 16 words, 3 sessions.
Normal: unified 5.80, eager 5.99, selective 6.04, optimized 5.84, cached 6.00 us
tokens/s 19.16-19.30 (all within 0.7%); same choices as unified 97.6-97.9% (hardware state unknown early in runs)
8-bit unavailable: unified 5.79, eager 5.95, selective 0.43, optimized 0.26, cached 0.64 us
Cache: 98.9% hits, no saving. Optimized is the best choice.
Whole model, k=12 (accuracy line 0.99): perplexity a8 24.60, old 24.58, scored 24.61.
Speed: a8 23.10, old 21.70, scored 20.67 tokens/s; scored/old = 0.953 (CI 0.944-0.963).

## Full model, Qwen3-0.6B, 28 layers adaptive (56 places), after the worker fix
mode, perplexity, tokens/s, 8-bit use:
fp32 24.615, 19.23, 0%; a8 24.598, 23.08, 100%; old rules 24.580, 21.79, 77%; scored k=12 24.616, 20.49, 49%
scored/fp32 = 1.065 (CI 1.046-1.088); scored/a8 = 0.888; scored/old = 0.940 (CI 0.929-0.951)
Perplexity differences (<0.04 on 2,048 tokens) are not meaningful.

## Full model, Qwen3-0.6B, 28 layers adaptive (56 places), after the worker fix
mode, perplexity, tokens/s, 8-bit use:
fp32 24.615, 19.23, 0%; a8 24.598, 23.08, 100%; old rules 24.580, 21.79, 77%; scored k=12 24.616, 20.49, 49%
scored/fp32 = 1.065 (CI 1.046-1.088); scored/a8 = 0.888; scored/old = 0.940 (CI 0.929-0.951)
Perplexity differences (<0.04 on 2,048 tokens) are not meaningful.
