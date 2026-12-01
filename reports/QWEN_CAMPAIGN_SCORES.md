# Qwen3-4B — 3 seed A/B (canonical 858, max_seq 1792)

> H2H3 ablation bị loại do vượt thời gian/ngân sách, không kịp tiến độ; ưu tiên A/B.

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

# Qwen3-4B vs NLLB-600M — canonical 1688

| Model | Hướng A | Hướng B | Ablation H2H3 | Seeds |
|---|---:|---:|---:|---:|
| Qwen3-4B | 0.7464 ± 0.0007 | 0.7301 ± 0.0008 | — | 42, 123, 2024 (H: 42) |
| NLLB-600M | 0.6123 ± 0.0010 | 0.5993 ± 0.0026 | — | 7, 42, 123, 2024, 2025 |

- Δ(Qwen − NLLB) trên A: **+0.1342**
- Δ(Qwen − NLLB) trên B: **+0.1309**

Lưu ý: Qwen A/B 3 seed (42/123/2024); ablation H2H3 chỉ 1 seed 42. NLLB đủ 5 seed. So sánh là tham khảo, không phải bootstrap paired vì khác số seed.

# Qwen3-4B vs NLLB-600M — canonical 1688

| Model | Hướng A | Hướng B | Ablation H2H3 | Seeds |
|---|---:|---:|---:|---:|
| Qwen3-4B | 0.7464 ± 0.0007 | 0.7301 ± 0.0008 | — | 42, 123, 2024 (H: 42) |
| NLLB-600M | 0.6123 ± 0.0010 | 0.5993 ± 0.0026 | — | 7, 42, 123, 2024, 2025 |

- Δ(Qwen − NLLB) trên A: **+0.1342**
- Δ(Qwen − NLLB) trên B: **+0.1309**

Lưu ý: Qwen A/B 3 seed (42/123/2024); ablation H2H3 chỉ 1 seed 42. NLLB đủ 5 seed. So sánh là tham khảo, không phải bootstrap paired vì khác số seed.
