# CANONICAL EVAL V2 — bảng chính thức (5 seed, max_seq 1792)

> Bảng này thay thế `LEGACY_CANONICAL_EVAL.md` cho các cell NLLB đã chạy đủ ≥5 seed. Các cell khác vẫn tham chiếu legacy, **không xếp hạng lại** trong tài liệu này.

Index: `data/cleaned/eval_paired_858.parquet` (1688 = 231, Tiki = 627). Quy ước: join theo `eval_id`; hyp rỗng ⇒ 0 điểm, không lọc dòng; coverage = % hyp không rỗng. Metric xếp hạng: **COMET-da (1688)**; COMET-QE (Tiki) chỉ chẩn đoán.

## 1. Bảng chính thức

| Cell | Seeds | #seed | COMET-da 1688 | Coverage 1688 | COMET-QE Tiki | Coverage Tiki | macro_unw 1688 | macro_w 1688 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| NLLB-600M A-natural | 7, 42, 123, 2024, 2025 | 5 | **0.6123 ± 0.0010** | 100.0% | -1.0044 ± 0.0041 | 100.0% | 0.5541 | 0.6123 |
| NLLB-600M B-subsample 4,27M | 7, 42, 123, 2024, 2025 | 5 | **0.5993 ± 0.0026** | 100.0% | -1.0035 ± 0.0032 | 100.0% | 0.5443 | 0.5993 |

## 2. Paired cluster bootstrap (1688)

- Δ (A−B) = **+0.0130**, 95% CI **[-0.0003, +0.0261]**, p một phía = 0.0275 (2.000 lần, cluster = `product_id`, 157 cluster / 231 dòng).
- Kết luận: CI chứa 0 → **chưa đủ bằng chứng A khác B**.

## 3. Per-seed

| Seed | A COMET-da | B COMET-da | Δ | A QE | B QE |
|---:|---:|---:|---:|---:|---:|
| 7 | 0.6139 | 0.5952 | +0.0187 | -1.0063 | -0.9990 |
| 42 | 0.6126 | 0.5995 | +0.0131 | -1.0081 | -1.0028 |
| 123 | 0.6115 | 0.6022 | +0.0094 | -0.9976 | -1.0077 |
| 2024 | 0.6115 | 0.6005 | +0.0110 | -1.0034 | -1.0030 |
| 2025 | 0.6117 | 0.5990 | +0.0128 | -1.0065 | -1.0052 |

## 4. Ghi chú

- Bảng đầy đủ cho các model khác: `LEGACY_CANONICAL_EVAL.md` (đơn seed, max_seq 960) — chỉ đối chiếu lịch sử, không dùng xếp hạng chính thức.
- Chi tiết campaign, biểu đồ, learning curve: `NLLB_5SEED_RESULTS.md`.

