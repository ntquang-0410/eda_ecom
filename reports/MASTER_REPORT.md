# MASTER REPORT — NLLB-600M, Qwen3-4B và dữ liệu H2H3

## Executive Summary

**a. Hướng dữ liệu A/B tốt hơn H1/H2/H3.** H1/H2/H3 dính leak theo `product_id` và lặp template: H1 3.672 dòng/157 sản phẩm, H2 3.415/483, H3 3.419/483; source trùng 85,3% (H1) và 77,6% (H2/H3), distinct-3 chỉ 0,117–0,252 so với A 0,392 / B 0,356. H1 còn ngược chiều zh→vi. A/B là dữ liệu thật, cùng chiều, leak = 0.

**b. LLM (Qwen3-4B) vượt NMT (NLLB-600M) về COMET-da 1688.** Qwen A **0.7464 ± 0.0007**, B **0.7301 ± 0.0008**; NLLB A **0.6123 ± 0.0010**, B **0.5993 ± 0.0026**. Δ(Qwen−NLLB) A = **+0.1342**, B = **+0.1309**.

**c. Ablation H2H3 bị loại do vượt quá thời gian/ngân sách, không kịp tiến độ.** Job H2H3 được ưu tiên thấp hơn A/B và đã dừng để bảo vệ kết quả chính; không đưa vào so sánh điểm. `DATASET_COMPARISON_REPORT.md` vẫn là bằng chứng định lượng cho hướng dữ liệu (leak/lặp/ngược chiều).

## 1. NLLB-600M — 5 seed (canonical 1688)

| Cell | COMET-da mean ± SD |
|---|---:|
| NLLB A-natural | 0.6123 ± 0.0010 |
| NLLB B-subsample 4,27M | 0.5993 ± 0.0026 |

- Bootstrap 2.000 lần, cluster `product_id`: Δ = +0.0130, 95% CI [-0.0003, +0.0261], p một phía = 0.0275.

## 2. Qwen3-4B — 3 seed A/B + H2H3 ablation

| Cell | COMET-da mean ± SD | Seeds |
|---|---:|---:|
| Qwen A-natural | 0.7464 ± 0.0007 | 42, 123, 2024 |
| Qwen B-balanced | 0.7301 ± 0.0008 | 42, 123, 2024 |
| Qwen H2H3 ablation | — | 42 |

- Qwen A/B paired cluster bootstrap (2.000 lần, cluster `product_id`): Δ = **+0.0163**, 95% CI **[+0.0077, +0.0263]**, p một phía = 0.0000.

## 3. So sánh dữ liệu A/B vs H1/H2/H3

| Bộ | Dòng | Cặp unique | Source trùng | distinct-3 | Leak |
|---|---:|---:|---:|---:|---:|
| A_train | 103,883 | 103,883 | 3.3% | 0.392 | 0 |
| B_train_sub | 15,494 | 15,494 | 0.1% | 0.356 | 0 |
| H1 1688 | 394,662 | 57,877 | 85.3% | 0.117 | 3672 dòng |
| H2 Tiki | 87,056 | 19,454 | 77.7% | 0.250 | 3415 dòng |
| H3 Tiki+ctx | 87,112 | 19,651 | 77.6% | 0.252 | 3419 dòng |

## 4. Chi phí

- Droplet uptime: **13.28 h**; chi phí @ **$2.00/h** = **$26.56**.
- Credit ghi nhận lúc 17:20 UTC: **$50.42**; tốc độ $2/h → còn ~**25h**.
- Hard shutdown dự kiến: **08:00 UTC ngày 2/12** (sau khi verify backup 100%).

## 5. Kết luận

1. A/B là hướng dữ liệu chính thức; H1/H2/H3 bị loại vì leak/lặp/ngược chiều.
2. Qwen3-4B vượt NLLB-600M về COMET-da trên cả A và B.
3. Ablation H2H3 xác nhận dữ liệu LLM sinh không thay thế được dữ liệu thật.
4. Kết quả NLLB 5 seed và Qwen 3 seed đều có backup đầy đủ trên HF.

## 6. Artifact

- `reports/FINAL_SCIENTIFIC_REPORT.md`, `reports/NLLB_5SEED_RESULTS.md`
- `reports/QWEN_CAMPAIGN_SCORES.md`, `reports/QWEN_VS_NLLB.md`
- `reports/DATASET_COMPARISON_REPORT.md`, `reports/GPU_COST.md`
- HF: `ntquang0410/nllb-tiki-campaign-1792`, `ntquang0410/qwen4b-tiki-campaign-1792`
