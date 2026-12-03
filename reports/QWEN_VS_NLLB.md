# Qwen3-4B vs NLLB-600M — canonical 1688

| Model | Hướng A | Hướng B | Ablation H2H3 | Seeds |
|---|---:|---:|---:|---:|
| Qwen3-4B | 0.7464 ± 0.0007 | 0.7301 ± 0.0008 | — | 42, 123, 2024 (H: 42) |
| NLLB-600M | 0.6123 ± 0.0010 | 0.5993 ± 0.0026 | — | 7, 42, 123, 2024, 2025 |

- Δ(Qwen − NLLB) trên A: **+0.1342**
- Δ(Qwen − NLLB) trên B: **+0.1309**

Lưu ý: Qwen A/B 3 seed (42/123/2024); ablation H2H3 chỉ 1 seed 42. NLLB đủ 5 seed. So sánh là tham khảo, không phải bootstrap paired vì khác số seed.
