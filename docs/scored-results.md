# Score-based inspector, qwen3-4b, 4 adaptive layers (8 switching points)
k = 18 chosen on calibration prompts (accuracy line 0.99).

Perplexity: a8 15.9458, old adaptive 15.9693, scored 15.9984.

Speed (idle, 12 prompts x 3 sessions): a8 4.102 tok/s, old 4.051, scored 4.079.
scored/a8 = 0.994 (95% CI 0.993-0.996); scored/old = 1.007 (1.005-1.010).
8-bit use: old 67.3%, scored 78.7%.
