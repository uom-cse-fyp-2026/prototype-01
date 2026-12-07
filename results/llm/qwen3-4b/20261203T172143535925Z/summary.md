# qwen3-4b adaptive inference

Timed generations: 540

## Quality

| Mode | PPL | Δ vs BF16 reference |
| --- | ---: | ---: |
| bf16 | 15.5208 | +0.0000 |
| stock | 16.0779 | +0.5571 |
| a8 | 15.9458 | +0.4249 |
| fp32 | 15.9932 | +0.4724 |
| activation | 15.9455 | +0.4247 |
| adaptive | 15.9453 | +0.4245 |

## Guard

| Replay | Coverage | False-safe | False-fallback |
| --- | ---: | ---: | ---: |
| clean | 99.8% | 0 | 30 |
| spike | 12.3% | 1 | 4291 |
| mixed | 29.2% | 4 | 8481 |

## Decode

### idle
- stock — 5.48 tokens/s, 0.00% control time, 0 switches
- a8 — 4.19 tokens/s, 0.00% control time, 0 switches
- fp32 — 4.07 tokens/s, 0.00% control time, 0 switches
- activation — 4.14 tokens/s, 0.01% control time, 5634 switches
- adaptive — 4.14 tokens/s, 0.14% control time, 5642 switches
- Adaptive versus a8 does not meet the speedup criterion (paired ratio 0.989, 95% CI 0.988–0.991).

### contended
- stock — 0.29 tokens/s, 0.00% control time, 0 switches
- a8 — 0.28 tokens/s, 0.00% control time, 0 switches
- fp32 — 0.28 tokens/s, 0.00% control time, 0 switches
- activation — 0.28 tokens/s, 0.00% control time, 5634 switches
- adaptive — 0.28 tokens/s, 0.11% control time, 5630 switches
- Adaptive versus a8 does not meet the speedup criterion (paired ratio 1.000, 95% CI 0.988–1.012).

### transition
- stock — 0.54 tokens/s, 0.00% control time, 0 switches
- a8 — 0.53 tokens/s, 0.00% control time, 0 switches
- fp32 — 0.52 tokens/s, 0.00% control time, 0 switches
- activation — 0.53 tokens/s, 0.00% control time, 5634 switches
- adaptive — 0.53 tokens/s, 0.11% control time, 5682 switches
- Adaptive versus a8 does not meet the speedup criterion (paired ratio 0.994, 95% CI 0.983–1.006).
