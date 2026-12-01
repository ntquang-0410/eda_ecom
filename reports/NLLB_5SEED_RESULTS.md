# NLLB-600M — 5 seed × A-natural vs B-subsample (canonical 858, max_seq 1792)

- Sinh ngày: 2026-12-01 05:12 UTC
- Seeds: 7, 42, 123, 2024, 2025
- Train split only (đã loại sản phẩm eval/test), budget 4M token (~0,936 epoch), 500 step
- LoRA r16/all-linear, lr 3e-5, warmup 20 + cosine, batch 2, `max_seq=1792`, `eval_max_seq=1792`
- Metric xếp hạng: **COMET-da trên 1688** (231 dòng). COMET-QE Tiki (627 dòng) là chẩn đoán.
- Artefact: `.artifacts/canonical/nllb_a_1792`, `.artifacts/canonical/nllb_b_sub427_1792`

## 1. Kết quả chính — COMET-da 1688

| Seed | A-natural | B-subsample | Δ (A−B) | Coverage A | Coverage B |
|---:|---:|---:|---:|---:|---:|
| 7 | 0.6139 | 0.5952 | +0.0187 | 100.0% | 100.0% |
| 42 | 0.6126 | 0.5995 | +0.0131 | 100.0% | 100.0% |
| 123 | 0.6115 | 0.6022 | +0.0094 | 100.0% | 100.0% |
| 2024 | 0.6115 | 0.6005 | +0.0110 | 100.0% | 100.0% |
| 2025 | 0.6117 | 0.5990 | +0.0128 | 100.0% | 100.0% |
| **Mean ± SD** | **0.6123 ± 0.0010** | **0.5993 ± 0.0026** | **+0.0130 ± 0.0035** | — | — |

- A thắng ở **5/5 seed** (Δ > 0).
- Δ trung bình = **+0.0130**; SD giữa seed = 0.0035.

## 2. Paired cluster bootstrap (1688)

- Số dòng: **231**; số cluster `product_id`: **157**
- Δ quan sát (A−B): **+0.0130**
- 95% CI: **[-0.0003, +0.0261]**
- Bootstrap mean ± SD: +0.0129 ± 0.0066
- p (một phía, A > B): **0.0275**; p (hai phía): 0.0550
- Kết luận: CI chứa 0 → **chưa đủ bằng chứng A khác B**.

Phương pháp: lấy trung bình COMET-da của 5 seed cho từng `eval_id`, rồi resample **cluster `product_id`** 2.000 lần (giữ toàn bộ dòng trong cluster); tính lại Δ mean. Đây là bootstrap theo cụm, phù hợp vì các dòng cùng sản phẩm không độc lập.

## 3. Tiki — COMET-QE (chẩn đoán)

| Seed | A-natural | B-subsample | Δ (A−B) |
|---:|---:|---:|---:|
| 7 | -1.0063 | -0.9990 | -0.0073 |
| 42 | -1.0081 | -1.0028 | -0.0053 |
| 123 | -0.9976 | -1.0077 | +0.0101 |
| 2024 | -1.0034 | -1.0030 | -0.0004 |
| 2025 | -1.0065 | -1.0052 | -0.0013 |
| **Mean ± SD** | **-1.0044 ± 0.0041** | **-1.0035 ± 0.0032** | **-0.0009 ± 0.0067** |

> QE không dùng để xếp hạng chính thức; chỉ kiểm tra xu hướng có nhất quán với 1688 không.

## 4. Macro theo stratum (1688)

| Cell | macro_unw | macro_w |
|---|---:|---:|
| A | 0.5541 | 0.6123 |
| B | 0.5443 | 0.5993 |

| Stratum | Δ (A−B) |
|---|---:|
| attribute | +0.0414 |
| description | -0.0021 |
| title | -0.0097 |

## 5. Learning curve (train vs dev)

| Step | A train | A dev | B train | B dev |
|---:|---:|---:|---:|---:|
| 100 | 2.2057 ± 0.0075 | 2.6634 ± 0.0054 | 3.5751 ± 0.0053 | 3.3989 ± 0.0023 |
| 200 | 1.8887 ± 0.0030 | 2.2949 ± 0.0073 | 3.3497 ± 0.0022 | 3.1912 ± 0.0045 |
| 300 | 1.8173 ± 0.0018 | 2.2036 ± 0.0047 | 3.2508 ± 0.0031 | 3.0990 ± 0.0027 |
| 400 | 1.7956 ± 0.0019 | 2.1757 ± 0.0059 | 3.2162 ± 0.0044 | 3.0656 ± 0.0036 |
| final | 1.7931 ± 0.0016 | 2.1722 ± 0.0052 | 3.2106 ± 0.0041 | 3.0607 ± 0.0035 |

![loss](figures/nllb_loss_curve.png)
![loss_by_seed](figures/nllb_loss_curve_by_seed.png)

- Train loss giảm đều từ step 100 → 500; dev loss giảm theo và không có dấu hiệu tăng ngược (U-shape) → **không thấy overfit rõ rệt**.
- Dev loss vẫn giảm/plateau ở cuối → model **chưa underfit nặng**; việc tăng thêm step có thể cải thiện nhẹ nhưng budget 4M token đã cân bằng giữa A/B.

## 6. Kết luận

- Sau khi cân bằng epoch (cùng 4M token, ~0,936 epoch), A-natural đạt **0.6123 ± 0.0010**, B-subsample đạt **0.5993 ± 0.0026** trên COMET-da 1688.
- Δ = **+0.0130**, 95% CI **[-0.0003, +0.0261]** → không kết luận.
- Nếu CI chứa 0: không thể khẳng định A hơn B; nếu CI > 0: A thực sự tốt hơn B sau khi đã cân bằng epoch. Đây là kết luận chính thức thay cho so sánh 2 seed trước đó.

## 7. Hình

- ![comet](figures/nllb_comet_by_seed.png)
- ![bootstrap](figures/nllb_bootstrap_delta.png)
- ![loss](figures/nllb_loss_curve.png)
- ![loss_by_seed](figures/nllb_loss_curve_by_seed.png)
- ![stratum](figures/nllb_delta_by_stratum.png)

## 8. Provenance

- Repo: `ntquang0410/nllb-tiki-campaign-1792` (private)
- Canonical index: `data/cleaned/eval_paired_858.parquet` (1688 = 231, Tiki = 627)
- Mỗi run có `manifest.json` + md5 adapter; checkpoint 100 step trên HF.
- Môi trường: xem `reports/ENV_MI300X.md` (torch 2.10.0+rocm7.0, transformers 5.24.1, peft 0.22.0).

