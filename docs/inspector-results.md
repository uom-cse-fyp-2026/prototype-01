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
