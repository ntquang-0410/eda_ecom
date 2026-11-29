# Thực nghiệm còn lại — 29/11/2026

Nguồn: `.artifacts/canonical/*/seed*.parquet` + `campaign/jobs.json` + `reports/SEED_MATRIX.md`.
Chỉ tính run **chưa có artefact canonical**. Run 960 hiện có là **legacy**, không tính vào campaign 1792.

## 1. Tổng quan

- Cell chính @1792: **48 run còn thiếu ≈ 178 giờ GPU** (50 run theo policy, đã xong 1, đang chạy 1).
- Control: **13 run ≈ 81 giờ**.
- **Tổng: 61 run ≈ 259 giờ GPU** (~22 ngày nếu chỉ 1 A100 12h/ngày; ~11 ngày nếu 3 account Kaggle chạy song song ~8h/ngày/account).

## 2. Cell chính — 5 seed @ `max_seq=1792`

| Cell | Seed đã xong @1792 | Đang chạy | Seed còn thiếu | # | Giờ GPU | Ghi chú |
|---|---|---|---|---:|---:|---|
| Qwen3-8B A-natural | — | — | 7, 42, 123, 2024, 2025 | 5 | 42.5 |  |
| Qwen3-8B B-balanced | — | — | 7, 42, 123, 2024, 2025 | 5 | 42.5 |  |
| Qwen3-4B A-natural | 2024 | 42 | 7, 123, 2025 | 3 | 18.0 |  |
| Qwen3-4B B-balanced | — | — | 7, 42, 123, 2024, 2025 | 5 | 30.0 |  |
| EcomGPT-7B A-natural | — | — | 7, 42, 123, 2024, 2025 | 5 | 13.5 | token budget hiệu dụng ~1,42M (recipe encoded) |
| EcomGPT-7B B-balanced | — | — | 7, 42, 123, 2024, 2025 | 5 | 13.5 |  |
| Moses A | — | — | 7, 42, 123, 2024, 2025 | 5 | 3.0 | CPU |
| Moses B | — | — | 7, 42, 123, 2024, 2025 | 5 | 3.0 | CPU |
| OpenNMT A | — | — | 7, 42, 123, 2024, 2025 | 5 | 6.0 |  |
| OpenNMT B-natural | — | — | 7, 42, 123, 2024, 2025 | 5 | 6.0 |  |

## 3. Control — ≥3 seed

| Cell | Seed đã có | Seed còn thiếu | # | Giờ GPU |
|---|---|---|---:|---:|
| Qwen3-8B A-balanced | 42 | 7, 123 | 2 | 17.0 |
| Qwen3-8B B-natural | 42 | 7, 123 | 2 | 17.0 |
| Qwen3-4B A-balanced | 42 | 7, 123 | 2 | 12.0 |
| Qwen3-4B B-natural | 42 | 7, 123 | 2 | 12.0 |
| EcomGPT-7B A-balanced | 42 | 7, 123 | 2 | 5.4 |
| NLLB-600M A | 7, 42 | 123 | 1 | 7.0 |
| NLLB-600M B (full) | 7, 42 | 123 | 1 | 5.0 |
| NLLB-600M B subsample 4,84M | 7, 42 | 123 | 1 | 6.0 |

## 4. Bị chặn / thất bại

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| EcomGPT-7B B-natural | ❌ FAILED 2 lần (lr 1e-4: 1.471/1.500 rỗng; lr 5e-5: 1.499/1.500 rỗng) | Không phải lỗi LR; cần đổi recipe (prompt có ngữ cảnh, dừng sớm 200–300 step) hoặc bỏ cell |
| Human eval Tiki (metric chính thức) | ❌ chưa có người chấm | Sheet đã sinh: 120 item × 4 hệ thống, ẩn danh; cần ≥2 rater + Krippendorff α |
| Provenance cho 13 cell | ⚠️ thiếu adapter/md5 | QE đang bị ẩn; muốn hiện phải chạy lại cell @1792 (manifest tự ghi) |
| Audit 858 | ✅ xong | 27 dòng Tiki zero-fill, báo cáo `AUDIT_858.md` |
| Harness eval (`truncate` + `--eval-max-seq`) | ✅ xong | đã dùng cho run 1792 |

## 5. Việc không cần GPU

| Việc | Trạng thái |
|---|---|
| Chấm COMET cho hyp mới | ✅ tự động theo kernel |
| Cập nhật bảng canonical sau mỗi run | ✅ `score_canonical.py` + `aggregate_canonical.py` |
| Human eval Tiki | ❌ cần người |
| Rà soát provenance | ⚠️ 13 cell còn thiếu |

## 6. Thứ tự ưu tiên đề xuất

1. **Qwen3-4B A/B** (6 h/run) — nơi có tuyên bố so sánh A/B; 4B A đã có 1 seed @1792, đang chạy seed 42.
2. **Qwen3-8B A/B** (8,5 h/run) — nặng nhất, ưu tiên sau khi 4B xong.
3. **NLLB B subsample** thêm seed 123/2024/2025 (6 h) — củng cố kết luận epoch (std đã giảm 10× với 2 seed).
4. **EcomGPT A/B** @1792 (2,7 h/run) — nhanh, nhưng phải xử lý vấn đề ngân sách token hiệu dụng trước.
5. **Moses/OpenNMT** (0,6–1,2 h/run) — rẻ, chạy cuối.
6. **EcomGPT B-natural**: chỉ quay lại nếu đổi recipe; hiện không dùng.

## 7. Ghi chú vận hành

- Kaggle: 3 account (`nguynthanhquang`, `anhtamxinhdep`, `nadsa091`), **1 kernel/account**, tối đa 12 h/kernel.
- `machine_shape: NvidiaL4` chỉ được cấp khi kernel có `competition_sources` (+ docker BYOD với 4B); nếu không Kaggle fallback T4 14,56 GB → OOM.
- 4B @1792 trên L4: ~11,3 h/500 step; 8B @1792 cần kiểm tra lại thời gian (có thể vượt 12 h → cần chia 2 phiên với checkpoint 25 step).
- Mọi run phải log `adapter_provenance` + `config_hash`; checkpoint 25 step để resume khi bị cắt.

## 8. Quota GPU còn lại (kiểm tra 29/11 18:05 UTC)

Nguồn: `kaggle quota` (CLI 2.2.5). Chu kỳ làm mới: **2026-12-05 00:00 UTC**.

| Account | Đã dùng | Còn lại | Tổng |
|---|---:|---:|---:|
| `nguynthanhquang` | 26,64 h | **3,36 h** | 30 h |
| `anhtamxinhdep` | 23,34 h | **6,66 h** | 30 h |
| `nadsa091` | 32,96 h | **0,00 h** (vượt 2,96 h) | 30 h |
| **Tổng** | | **~10,0 h** | |

- Chỉ đủ cho: 1 NLLB (~5–6 h) trên acc02, 1 EcomGPT (~2,7 h) trên acc01; **không đủ** cho 4B (11,3 h) hay 8B (17 h) trước 05/12.
- acc03 đang chạy 4B A seed 42 @1792 (vượt quota nhưng kernel đang chạy sẽ tiếp tục tới trần 12 h ~19:12).
- Sau 05/12: 90 h/tuần (3 account). Với 259 h còn lại ⇒ **~3 tuần** (kể cả Colab).

## 9. colab_a100 — ước lượng

- Hiện chỉ có phiên CPU `m-s-usc1c0-3hqhb7ui1z4g0`; thử `colab new --gpu A100` lúc 18:04 → **503 (hết capacity)**.
- Lịch sử gần đây: phải thử 3–20 lần (5–60+ phút) mới vào; phiên thường bị thu hồi sau **2–3 h** (có lần tới 12 h).
- Nếu cần dùng: `colab stop -s m-s-usc1c0-3hqhb7ui1z4g0` rồi `colab new -s colab_a100 --gpu A100` (ssh proxy từ chối khi còn assignment khác).
- Ước tính thực dụng: **~2–3 h GPU/lần** vào được; 4B (11,3 h) cần ~2 phiên, 8B (17 h) cần ~3 phiên có checkpoint.

## 10. Cập nhật 18:15 UTC — account thứ 4 (`trinhnhatanh`)

- Phát hiện token mới `/root/.kaggle_04` → account **trinhnhatanh**, quota **30,00 h GPU còn nguyên** (refresh 05/12).
- Tổng quota còn lại trước 05/12: **3,36 + 6,66 + 0 + 30 = ~40,0 h**.
- Đã upload `trinhnhatanh/tiki-matrix-data` + `tiki-matrix-tools-v2`, push
  `trinhnhatanh/tiki-m4b-b-s42-1792` (**Qwen3-4B B-balanced seed 42 @1792**, L4, gemma+docker) → RUNNING.
  ETA ~11,3 h → **~05:30 30/11**.
- acc03 vẫn chạy 4B A seed 42 @1792 (kết thúc ~19:12).
- Sau run B s42, acc04 còn ~18 h → đủ 1 run 4B nữa (ví dụ B seed 2024 hoặc A seed 7).
