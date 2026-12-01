# Qwen3-4B — 5 seed + H2/H3 ablation (canonical 858, max_seq 1792)

| Run | Cell | Seed | COMET-da 1688 | COMET-QE Tiki | Coverage |
|---|---|---:|---:|---:|---:|
| qwen4b_a_s42 | qwen4b_a_1792 | 42 | 0.7465 | -0.5001 | 100.0% |
| qwen4b_a_s123 | qwen4b_a_1792 | 123 | 0.7457 | -0.4947 | 100.0% |
| qwen4b_a_s2024 | qwen4b_a_1792 | 2024 | 0.7471 | -0.5012 | 100.0% |
| qwen4b_b_s42 | qwen4b_b_1792 | 42 | 0.7293 | -0.5025 | 100.0% |
| qwen4b_b_s123 | qwen4b_b_1792 | 123 | 0.7309 | -0.5042 | 100.0% |
| qwen4b_b_s2024 | qwen4b_b_1792 | 2024 | 0.7302 | -0.5026 | 100.0% |

Per-cell mean ± sd:

- **qwen4b_a_1792**: COMET-da 0.7464 ± 0.0007; QE -0.4987 ± 0.0035
- **qwen4b_b_1792**: COMET-da 0.7301 ± 0.0008; QE -0.5031 ± 0.0009
