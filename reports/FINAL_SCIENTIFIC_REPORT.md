# BÁO CÁO KHOA HỌC CUỐI CÙNG — NLLB-600M A-natural vs B-subsample

- Seeds: **7, 42, 123, 2024, 2025** (5 seed/bên)
- Canonical 858 dòng: 1688 = 231, Tiki = 627; metric xếp hạng **COMET-da 1688**
- Train split only (đã loại sản phẩm eval/test); budget 4M token (~0,936 epoch); 500 step; `max_seq=1792`, `eval_max_seq=1792`; LoRA r16/all-linear
- Bootstrap: 2.000 lần, cluster = `product_id`

## 0. Kết luận điều hành

- A-natural: **0.6123 ± 0.0010** COMET-da; B-subsample: **0.5993 ± 0.0026** COMET-da.
- Δ(A−B) = **+0.0130**, 95% CI **[-0.0003, +0.0261]**, p một phía = 0.0275 → **không kết luận**.
- CI 95% **chứa 0** → chưa đủ bằng chứng A khác B sau khi cân bằng epoch.
- Sau khi cân bằng epoch, A/B là hai hướng dữ liệu **hợp lệ duy nhất** để so sánh sạch; H1/H2/H3 bị loại vì leak/lặp/ngược chiều (mục 2).

## 1. Kết quả NLLB 5 seed

### 1.1. COMET-da 1688 theo seed

| Seed | A-natural | B-subsample | Δ (A−B) | Coverage A | Coverage B |
|---:|---:|---:|---:|---:|---:|
| 7 | 0.6139 | 0.5952 | +0.0187 | 100.0% | 100.0% |
| 42 | 0.6126 | 0.5995 | +0.0131 | 100.0% | 100.0% |
| 123 | 0.6115 | 0.6022 | +0.0094 | 100.0% | 100.0% |
| 2024 | 0.6115 | 0.6005 | +0.0110 | 100.0% | 100.0% |
| 2025 | 0.6117 | 0.5990 | +0.0128 | 100.0% | 100.0% |
| **Mean ± SD** | **0.6123 ± 0.0010** | **0.5993 ± 0.0026** | **+0.0130 ± 0.0035** | — | — |

### 1.2. Paired cluster bootstrap (1688)

- Số dòng: **231**, số cluster `product_id`: **157**
- Δ quan sát: **+0.0130**; bootstrap mean ± SD: +0.0129 ± 0.0066
- 95% CI: **[-0.0003, +0.0261]**
- p (một phía A>B): **0.0275**; p (hai phía): 0.0550
- **Kết luận: CI 95% **chứa 0** → chưa đủ bằng chứng A khác B sau khi cân bằng epoch.**

> Cách làm: lấy trung bình COMET-da của 5 seed cho từng `eval_id`, rồi resample cluster `product_id` 2.000 lần (giữ toàn bộ dòng trong cluster). Bootstrap theo cụm vì các dòng cùng sản phẩm không độc lập.

### 1.3. Tiki — COMET-QE (chẩn đoán)

| Seed | A | B | Δ (A−B) |
|---:|---:|---:|---:|
| 7 | -1.0063 | -0.9990 | -0.0073 |
| 42 | -1.0081 | -1.0028 | -0.0053 |
| 123 | -0.9976 | -1.0077 | +0.0101 |
| 2024 | -1.0034 | -1.0030 | -0.0004 |
| 2025 | -1.0065 | -1.0052 | -0.0013 |
| **Mean ± SD** | **-1.0044 ± 0.0041** | **-1.0035 ± 0.0032** | **-0.0009 ± 0.0067** |

### 1.4. Learning curve (train vs dev)

| Step | A train | A dev | B train | B dev |
|---:|---:|---:|---:|---:|
| 100 | 2.2057 ± 0.0075 | 2.6634 ± 0.0054 | 3.5751 ± 0.0053 | 3.3989 ± 0.0023 |
| 200 | 1.8887 ± 0.0030 | 2.2949 ± 0.0073 | 3.3497 ± 0.0022 | 3.1912 ± 0.0045 |
| 300 | 1.8173 ± 0.0018 | 2.2036 ± 0.0047 | 3.2508 ± 0.0031 | 3.0990 ± 0.0027 |
| 400 | 1.7956 ± 0.0019 | 2.1757 ± 0.0059 | 3.2162 ± 0.0044 | 3.0656 ± 0.0036 |
| final | 1.7931 ± 0.0016 | 2.1722 ± 0.0052 | 3.2106 ± 0.0041 | 3.0607 ± 0.0035 |

![loss](figures/nllb_loss_curve.png)
![loss_by_seed](figures/nllb_loss_curve_by_seed.png)

- Train loss giảm đơn điệu từ step 100 → 500; dev loss giảm/plateau, không có U-shape → **không thấy overfit rõ rệt**.
- Dev loss vẫn giảm ở cuối → **chưa underfit nặng**; budget 4M token là điểm cân bằng.

## 2. So sánh hướng dữ liệu: A/B vs H1/H2/H3

### 2.1. Chất lượng dữ liệu

| Bộ | Hướng | Dòng | Cặp unique | Token/dòng | Source trùng | distinct-3 | Leak (dòng / sản phẩm) |
|---|---|---:|---:|---:|---:|---:|---:|
| A_train | vi->zh | 103.883 | 103.883 | 7 | 3.3% | 0.392 | 0 |
| B_train_sub | vi->zh | 15.494 | 15.494 | 39 | 0.1% | 0.356 | 0 |
| H1 1688 desc | zh->vi | 394.662 | 57.877 | 6 | 85.3% | 0.117 | 3.672 / 157 |
| H2 Tiki desc | vi->zh | 87.056 | 19.454 | 6 | 77.7% | 0.250 | 3.415 / 483 |
| H3 Tiki desc+ctx | vi->zh | 87.112 | 19.651 | 6 | 77.6% | 0.252 | 3.419 / 483 |

**Sau khi lọc sản phẩm trùng eval:**

| Bộ | Dòng gốc | Bỏ do trùng eval | Còn lại | Cặp unique còn lại |
|---|---:|---:|---:|---:|
| H1_1688_desc | 394.662 | 3.672 (0.93%) | 390.990 | 57.260 |
| H2_tiki_desc | 87.056 | 3.415 (3.92%) | 83.641 | 18.751 |
| H3_tiki_desc_ctx | 87.112 | 3.419 (3.92%) | 83.693 | 18.936 |

- H2 ∩ H3: **86.4%** cặp H2 nằm trong H3; **85.6%** ngược lại → gần như cùng một bộ.

### 2.2. Điểm số

- A/B có COMET-da đầy đủ 5 seed: A **0.6123 ± 0.0010**, B **0.5993 ± 0.0026**; Δ = **+0.0130** (95% CI [-0.0003, +0.0261]).
- H1/H2/H3 **chưa được huấn luyện/chấm điểm** trong campaign này, nên không có điểm để so trực tiếp. Việc loại H1/H2/H3 không dựa trên điểm mà dựa trên **điều kiện dữ liệu**:
  - **Leak:** H1 3.672 dòng/157 sản phẩm; H2 3.415 dòng/483 sản phẩm; H3 3.419 dòng/483 sản phẩm trùng `eval_F_v2` — phải lọc ở mức `product_id`, không chỉ source.
  - **Lặp/template:** source trùng H1 85,3%, H2/H3 77,6% (A 3,3%, B 0,08%); distinct-3 H1 0,117, H2/H3 ~0,25 (A 0,392, B 0,356).
  - **Ngược chiều:** H1 là zh→vi (1688 gốc tiếng Trung), không cùng chiều vi→zh của eval; phía Việt là translationese, đơn vị là cặp thuộc tính `name:value`.
  - **Trùng lặp giữa H2/H3:** 86% cặp trùng nhau; không phải hai bộ độc lập.

### 2.3. Kết luận hướng dữ liệu

**A/B thắng thế hoàn toàn về tính hợp lệ khoa học**, không phải vì H1/H2/H3 thua điểm (chưa có điểm), mà vì:
1. A/B là dữ liệu thật, cùng chiều vi→zh, **leak = 0** sau khi lọc `split == train`;
2. A/B đa dạng hơn: distinct-3 0,392/0,356 so với 0,117–0,252 của H;
3. H1/H2/H3 là cặp thuộc tính template, sau dedup chỉ còn ~57,9k / 18,8k / 18,9k cặp; không đại diện cho câu mô tả dài;
4. Dùng H1/H2/H3 sẽ tạo **leak theo sản phẩm** hoặc **học vẹt template**, làm sai lệch kết luận A/B.

## 3. Thời gian GPU và ngân sách

| Chỉ số | Giá trị |
|---|---:|
| Droplet boot | 2026-11-30T16:06:06+00:00 |
| Campaign bắt đầu | 2026-11-30T18:02:45+00:00 |
| Droplet uptime (billing) | **13.28 h** |
| Campaign window | **11.34 h** |
| Tổng compute-time 10 job | 77.11 h |
| Run đã có `run_seed.json` | 10/10 |
| Hệ số song song | 6.8× |

| Cách tính | On-demand $2.59/h | Reserved $1.91/h |
|---|---:|---:|
| **Theo droplet uptime** | **$34.40** (**36.2%** ngân sách) | $25.36 (26.7%) |
| Theo campaign window | $29.36 (30.9%) | $21.65 (22.8%) |

- Ngân sách **$95**; giá on-demand $2.59/GPU/h (DigitalOcean, truy cập 2026-11-30), reserved 12 tháng $1.91/GPU/h.
- Billing DigitalOcean theo **wall-clock droplet**, không theo GPU utilization; compute-time 10 job chỉ là quy đổi tham khảo.

## 4. Kết luận chung

1. Sau khi cân bằng epoch, **A vs B: không kết luận** (Δ = +0.0130, 95% CI [-0.0003, +0.0261]).
2. Cả A và B đều hội tụ ổn định (train/dev loss giảm, không U-shape); không có bằng chứng overfit/underfit nặng trong budget 4M token.
3. A/B là hướng dữ liệu chính thức; H1/H2/H3 bị loại khỏi so sánh do leak/lặp/ngược chiều.
4. Chi phí nằm trong ngân sách $95 (xem mục 3).

## 5. Artifact

- `reports/NLLB_5SEED_RESULTS.md`, `reports/CANONICAL_EVAL_V2.md`
- `reports/nllb_5seed_metrics.json`, `reports/nllb_5seed_bootstrap.json`
- `reports/loss_curve.json`, `reports/figures/*.png`
- HF: `ntquang0410/nllb-tiki-campaign-1792` (private)

