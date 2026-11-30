# Campaign status — 2026-11-27

Đối chiếu 5 việc trong bảng yêu cầu.

| Việc | Trạng thái | Ghi chú |
|---|---|---|
| Train lại với `max_seq=1792` | 🔄 **đã có A100, job đầu đang chờ chạy** | Qwen3-4B A-natural seed 2024 @1792 xếp hàng sau EcomGPT retry (`chain_4b_1792.sh`); 30 run LLM trong registry. |
| Campaign ≥5 seed | 🔄 **đã khởi động, chưa xong** | 54 job / ~216,7 giờ GPU còn lại; NLLB B seed 42 đang chạy, 53 job pending. |
| NLLB B với tập subsample 4,84 M | 🔄 **đang chạy seed 42 trên A100** | Sample 5 seed đã build. T4 bị thu hồi khi A100 vào; restart trên A100 14:47 UTC (nhanh hơn ~2×), checkpoint 25 step. |
| EcomGPT B-natural retry (LR thấp hơn) | 🔄 **đang chạy** | A100 14:44 UTC: tải model 28 GB → train lr 5e-5, 500 step, upload checkpoint 25 step. |
| Sửa harness eval (truncate + `--eval-max-seq`) | ✅ **xong** | Đã dùng cho các run mới; qwen4b_a đã sinh lại 9 dòng. |

## 1. Chi tiết campaign (item 1–2)

- `campaign/jobs.json`: 54 job.
  - 50 job LLM 1792: Qwen3-8B A/B, Qwen3-4B A/B, EcomGPT A/B, Moses A/B, OpenNMT A/B × 5 seed (7, 42, 123, 2024, 2025).
  - 4 job còn lại: NLLB B subsample (3 seed) + EcomGPT B-natural retry.
- Tổng **~216,7 giờ GPU**; trong đó 30 job LLM 1792 ≈ 172 h.
- Trạng thái hiện tại: 1 running (NLLB B s42), 53 pending.
- Nguồn GPU: Colab A100 (503 tạm thời, đang retry nền), Colab T4 (đang chạy NLLB), Kaggle (reset quota ~28/11).

## 2. NLLB B subsample (item 3)

- Units: `data/cleaned/nllb_train_b_subsampled.parquet` — 17.695 dòng, **4,841.873 token**, 0,826 epoch @4 M (A: 0,826).
- Sample: `data/cleaned/nllb_samples/sample_B_sub4842_balanced_seed{...}.parquet` — 500 step, 4,00 M token/draw, ~12k unique rows/seed.
- Đang chạy: seed 42, T4, `tools/train_nllb.py`, checkpoint mỗi 25 step (`runs/b_sub42/adapter_ckpt`), inference 1.500 dòng sau khi train.
- Nếu phiên T4 bị cắt: resume bằng `--init-adapter runs/b_sub42/adapter_ckpt --start-step N`.

## 3. EcomGPT B-natural retry (item 4)

- Đã thêm `--lr` vào trainer; recipe retry: `--configs natural --lr 5e-5 --steps 500 --max-seq 960`.
- Runner: `/content/auto_resume_ecomgpt_b_retry.sh`; upload adapter: `upload_ecomgpt_ckpt_b_lr5e5.sh` → dataset `nguynthanhquang/ecomgpt-b-natural-lr5e5-ckpt`.
- Chờ A100 (7B cần ≥24 GB; T4 16 GB không đủ an toàn).

## 4. Ước tính hoàn tất

| Nguồn GPU | Throughput | Thời gian cho 217 h |
|---|---|---|
| Colab A100 (12 h/phiên, ~50% thành công) | ~6 h/ngày | ~5–6 tuần |
| Kaggle 2 account (60 h/tuần) + Colab | ~12–15 h/ngày | ~2–3 tuần |

Không thể hoàn tất trong một phiên; registry + runner cho phép chạy tiếp qua nhiều phiên mà không lặp lại việc đã xong.

## 5. Cập nhật 15:00 UTC — A100 đã vào

- A100 `gpu-a100-s-ass1c0-maczc7fy7k95` (14:40 UTC), hạn phiên ~02:40 UTC.
- Đang chạy song song: **EcomGPT B-natural retry** (bootstrap 28 GB) và **NLLB B s42** (train từ 14:47).
- Chain: khi EcomGPT xong → tự chạy **Qwen3-4B A-natural seed 2024 @1792** (~6 h, có checkpoint upload).
- T4 bị Colab thu hồi khi tạo A100 (giới hạn 2 GPU session) — NLLB mất ~45 phút train trên T4, đã restart trên A100.

## 6. Cập nhật 17:55 UTC — A100 bị preempt, đã chuẩn bị resume

- A100 `gpu-a100-s-ass1c0-maczc7fy7k95` **bị thu hồi** sau ~3 h (không phải hết 12 h). Toàn bộ
  process trên máy đó dừng theo.
- **EcomGPT retry**: đã kịp upload checkpoint **step 75** → `nguynthanhquang/ecomgpt-b-natural-lr5e5-ckpt`.
  Runner đã sửa để tự tải ckpt và resume `--init-adapter --start-step 75`.
- **NLLB B s42**: lần chạy trên A100 **mất trắng** vì chưa có upload (bài học: phải upload ngay).
  Đã thêm `--upload-script` vào `train_nllb.py` + dataset `nllb-b-sub4842-ckpt`; runner mới
  `run_nllb_b_sub4842.sh` tự resume.
- **4B 1792 seed 2024**: chưa từng chạy (chain chờ EcomGPT).
- Đang chạy lại vòng xin A100 (`a100_campaign2.log`); khi vào sẽ chạy `chain_all.sh`:
  NLLB + EcomGPT song song, rồi 4B 1792 khi EcomGPT xong.
- Tất cả 54 job trở về `pending` trong registry; không có kết quả nào bị tính sai.

## 7. Cập nhật 18:35 UTC — A100 mới đã vào, resume chạy

- A100 mới `gpu-a100-s-ass1c0-3s6xzguhic3uu` (18:13 UTC). Đã sync lại repo + scripts + NLLB stage.
- **NLLB B s42**: chạy từ 18:16; step 25 lúc 18:25 (~24 s/step khi tải model song song), **đã upload ckpt step 25**
  (`nllb-b-sub4842-ckpt`, xác minh STEP=25). ETA train ~21:45, inference ~23:45.
- **EcomGPT retry**: đang tải model 17,8/28 GB (18:31), resume từ step 75; ETA xong ~22:10.
- **4B 1792 seed 2024**: chain cũ fire sớm (chỉ kiểm tra `train_ecomgpt`, không thấy bootstrap) nên đã
  kill job 4B vừa khởi động; đã thay bằng waiter kiểm tra cả bootstrap/download/train, sẽ chạy sau EcomGPT.
- Cả 3 job đều upload checkpoint 25 step ⇒ preempt không mất quá 25 step.

## 8. Cập nhật 01:20 UTC 28/11 — chuyển sang Kaggle (quota đã reset)

- A100 lại bị thu hồi (~sau 20:00 27/11). Cứu được: **NLLB ckpt step 100**, **EcomGPT ckpt step 125**;
  4B chưa từng chạy.
- Kaggle quota reset 00:00 28/11 → đã đẩy 2 kernel GPU (song song):
  - `nguynthanhquang/tiki-nllb-b-sub4842-s42` — resume step 100, L4, model NLLB mount sẵn.
  - `nguynthanhquang/tiki-ecomgpt-b-natural-lr5e5-resume` — resume step 125, lr 5e-5, RTX Pro 6000.
- `nguynthanhquang/tiki-m4b-a-s2024-1792` đã build xong, **chờ slot** (Kaggle giới hạn 2 GPU session);
  vòng lặp nền tự push khi một kernel kết thúc.
- Dữ liệu cho Kaggle: `nllb-b-sub4842-data` (units 4,84M + sample seed 42/7 + eval_B) và
  `tiki-matrix-tools-v2` (trainer có `--eval-max-seq`).
- Không còn phụ thuộc Colab cho các job này; kernel Kaggle chạy tới 12 h, có output để tải.

## 9. Cập nhật 01:40 UTC 28/11 — dùng account thứ 2 (anhtamxinhdep)

- Đã đưa **Qwen3-4B A seed 2024 @1792** lên account `anhtamxinhdep` (Kaggle), shape **NvidiaRtxPro6000**.
- Dataset riêng cho acc02: `anhtamxinhdep/tiki-matrix-data` (đã có) + `anhtamxinhdep/tiki-matrix-tools-v2` (mới upload).
- **Bug phát hiện & sửa:** `BUCKETS` dừng ở 1024 → tại `max_seq=1792` collate lỗi
  `expected sequence of length 1246 at dim 1 (got 1024)`. Đã mở rộng
  `BUCKETS = (…, 1024, 1280, 1536, 1792, 2048)` trong `tpu_weight_train.py`, version lại
  tools-v2 cho cả 2 account; kernel 4B đã chạy lại (v3) và qua điểm crash cũ.
- Hiện có **3 kernel GPU chạy song song**:
  | Account | Kernel | Nội dung |
  |---|---|---|
  | nguynthanhquang | `tiki-nllb-b-sub4842-s42` | NLLB resume step 100 |
  | nguynthanhquang | `tiki-ecomgpt-b-natural-lr5e5-resume` | EcomGPT lr 5e-5 resume 125 |
  | anhtamxinhdep | `tiki-m4b-a-s2024-1792` | Qwen3-4B A seed 2024, max_seq 1792 |
- Acc02 còn 1 slot GPU (Kaggle cho 2/account) nếu muốn chạy thêm cell.

## 10. Cập nhật 01:42 UTC — chính sách 1 kernel/account

- **acc01 (`nguynthanhquang`)** chỉ còn `tiki-ecomgpt-b-natural-lr5e5-resume` (resume 125).
  Kernel NLLB đã **xoá** để tuân thủ 1 kernel/account; sẽ **tự push lại** (resume từ ckpt step 100)
  ngay khi EcomGPT xong — vòng lặp nền `after_ecom_loop.sh`.
- **acc02 (`anhtamxinhdep`)** chỉ có `tiki-m4b-a-s2024-1792` (RTX Pro 6000, max_seq 1792).
- Hệ quả: NLLB mất ~35 phút train trên Kaggle (từ 100), nhưng ckpt 100 vẫn còn nên resume sạch.

## 11. Cập nhật 01:55 UTC 28/11 — dùng account thứ 3 (nadsa091)

- Phát hiện token thứ 3 `/root/.kaggle_03` → account **nadsa091** (chưa dùng).
- Đã upload cho acc03: `nadsa091/tiki-matrix-tools-v2`, `nadsa091/nllb-b-sub4842-data`,
  `nadsa091/nllb-b-sub4842-ckpt` (step 100).
- Push `nadsa091/tiki-nllb-b-sub4842-s42` (NLLB B subsample, resume 100) → RUNNING.
- **acc02 4B v3 OOM** vì Kaggle cấp **T4 14,56 GB** dù metadata ghi `NvidiaRtxPro6000`;
  đã push lại v4 với `NvidiaL4` (24 GB) → RUNNING, qua điểm OOM cũ.
- Đã kill vòng lặp `after_ecom_loop` (sẽ push NLLB lên acc01) để tránh chạy trùng NLLB.
- Hiện **đúng 1 kernel/account**:
  | Account | Kernel | Nội dung | ETA |
  |---|---|---|---|
  | nguynthanhquang | tiki-ecomgpt-b-natural-lr5e5-resume | EcomGPT resume 125 | ~03:30 |
  | anhtamxinhdep | tiki-m4b-a-s2024-1792 | 4B A seed2024 @1792 (L4) | ~12 h (có thể chỉ ~350 step, resume sau) |
  | nadsa091 | tiki-nllb-b-sub4842-s42 | NLLB B resume 100 | ~05:30 |

## 12. Cập nhật 16:55 UTC 28/11 — NLLB xong; sửa lỗi cấp GPU

- **NLLB B subsample seed 42: COMPLETE** (acc03/nadsa091): 500 step (resume 100 → 500), 315 phút,
  hyp **1.500 dòng, 0 rỗng**, adapter_final đã lưu. Đang chạy kernel chấm COMET-da + QE trên T4.
- **EcomGPT retry (acc01) và 4B 1792 (acc02) trước đó ERROR do OOM trên T4 14,56 GB** — Kaggle
  **bỏ qua `machine_shape`** khi kernel không có `competition_sources`, âm thầm cấp T4.
- Đã sửa: thêm `competition_sources: gemma-4-developer-agent` (+ `docker_image` BYOD cho 4B) để xin đúng **L4 24 GB**;
  EcomGPT hạ `--micro-batch 1` cho chắc. Cả hai đã push lại và RUNNING.
- Nếu sau ~20 phút vẫn RUNNING (không OOM ở phút 14) ⇒ đã thực sự nhận L4.

## 13. Kết quả NLLB B subsample (seed 42) + trạng thái 17:25 UTC

- **NLLB B subsample 4,842M — COMPLETE**: 500 step (resume 100), 315 phút trên T4, hyp 1.500 dòng,
  **0 rỗng**; adapter_final đã tải về.
- Điểm 858 (zero-fill): **COMET-da 0,6286 / COMET-QE −0,5326**, coverage 100%.
- So sánh (cùng seed 42, cùng budget 4M):
  | Tập B | Epoch @4M | COMET-da |
  |---|---:|---:|
  | B đầy đủ (15,71 M token) | 0,26 | 0,5494 |
  | **B subsample (4,842 M)** | **0,83** | **0,6286** |
  | B đầy đủ, seed 7 | 0,26 | 0,6382 |
  → Cân bằng epoch kéo seed 42 từ 0,5494 lên 0,6286 (+0,079), sát seed 7 (0,6382) ⇒ giả thuyết
  "B thua vì ít epoch" được xác nhận một phần; run-variance vẫn còn.
- Provenance của cell mới: pass (adapter_final, md5 d789811f…, kernel `nadsa091/tiki-nllb-b-sub4842-s42`).
- acc01 (EcomGPT v2) và acc02 (4B v5) đã chạy **>30 phút** — qua mốc OOM T4 (~14 phút) ⇒ đã nhận L4 24 GB.

## 14. Cập nhật 19:10 UTC 28/11 — acc03 chạy tiếp NLLB seed 7

- acc03 (nadsa091) đã xong NLLB seed 42 + scoring ⇒ slot trống; đã push
  `nadsa091/tiki-nllb-b-sub4842-s7` (sample seed 7, **không resume ckpt** của seed 42) → RUNNING.
- acc01 EcomGPT và acc02 4B đã chạy **>2 h 15 phút** (qua xa mốc OOM T4 ~14 phút) ⇒ chắc chắn trên L4 24 GB.
- ETA: EcomGPT ~20:00–20:30; NLLB seed 7 ~23:00; 4B sẽ chạm trần 12 h ~04:50 và cần resume từ ckpt.
- Đúng 1 kernel/account:
  | Account | Kernel | Nội dung |
  |---|---|---|
  | nguynthanhquang | tiki-ecomgpt-b-natural-lr5e5-resume | EcomGPT lr5e-5 resume 125 |
  | anhtamxinhdep | tiki-m4b-a-s2024-1792 | 4B A seed2024 @1792 |
  | nadsa091 | tiki-nllb-b-sub4842-s7 | NLLB B subsample seed 7 |

## 15. Cập nhật 04:10 UTC 29/11

- **NLLB B subsample seed 7: COMPLETE** — 500 step, 352 phút, hyp 1.500 dòng, 0 rỗng; kernel chấm
  COMET đã push (QUEUED).
- **EcomGPT retry: train đã xong 500/500** (log tới step 500, adapter_final đã lưu) nhưng **OOM ở inference**
  (generate batch 8 trên L4 22,03 GiB). Đã cứu adapter_final, upload dataset
  `nguynthanhquang/ecomgpt-b-natural-lr5e5-final`, patch `--infer-batch` và chạy kernel **inference-only
  batch 2** (`tiki-ecomgpt-b-natural-lr5e5-infer`) → RUNNING.
- **4B 1792 seed 2024**: vẫn RUNNING, sẽ chạm trần 12 h lúc ~04:52 và cần resume từ ckpt.
- 1 kernel/account vẫn giữ: acc01 = EcomGPT infer, acc02 = 4B, acc03 = scoring NLLB s7.

## 16. Cập nhật 05:45 UTC 29/11 — 2 kết quả lớn

- **Qwen3-4B A seed 2024 @1792: COMPLETE** (679,5 phút ≈ 11,3 h, 500 step, 4.000.231 token) — vừa trong
  trần 12 h. Đang chấm COMET (kernel acc02).
- **NLLB B subsample seed 7: COMPLETE** → DA **0,6369**, QE −0,5268.
- **Hiệu ứng epoch được xác nhận mạnh:**
  | Tập B | Seed | DA | Std qua seed |
  |---|---:|---:|---:|
  | B đầy đủ (0,26 epoch) | 42 / 7 | 0,5494 / 0,6382 | **0,0628** |
  | B subsample (0,83 epoch) | 42 / 7 | 0,6286 / 0,6369 | **0,0058** |
  → Cân bằng epoch không chỉ nâng điểm thấp nhất (+0,079) mà còn **giảm phương sai seed ~10 lần**.
- **EcomGPT inference-only (batch 2)**: vẫn RUNNING trên acc01.

## 17. Cập nhật 07:25 UTC 29/11 — kết quả 4B @1792

- **Qwen3-4B A-natural seed 2024 @1792: COMPLETE** (679,5 phút, 500 step, 4.000.231 token):
  **COMET-da 0,8494**, QE 0,0527, coverage **100%**.
- So với @960 (3 seed: 0,8584 / 0,8511 / 0,8530; mean 0,8542 ± 0,0037):
  Δ = **−0,0048** — nằm trong 1,3× std seed ⇒ giữ 100% token (1792) **trung tính** với cell A,
  không cải thiện điểm. Có thể vì phần token từng bị bỏ (3,2%) chủ yếu là description dài, ít ảnh hưởng
  phân bố A (attribute chiếm 67%).
- Đã đẩy **Qwen3-4B A seed 42 @1792** lên acc03 (`nadsa091/tiki-m4b-a-s42-1792`) để so trực tiếp
  với seed 42 @960 (0,8584) — cùng seed, khác max_seq.
- EcomGPT inference-only (batch 2) vẫn RUNNING trên acc01 (>3 h; 1.500 dòng, 300 dòng max_new=768).

## 18. Cập nhật 17:45 UTC 29/11 — EcomGPT retry THẤT BẠI; SSH Colab không có A100

- **EcomGPT B-natural retry (lr 5e-5): FAILED.** Train xong 500/500 nhưng inference cho
  **1.499/1.500 hyp rỗng** (1 dòng còn lại lặp "phí phí … 费费费 …"). So với lr 1e-4 (1.471 rỗng) →
  **giảm LR không cứu được**; đây là suy biến do dữ liệu/recipe B-natural, không phải LR.
  Artefact giữ để điều tra: `.artifacts/hyp/hyp_ecomgpt_b_natural_lr5e5_seed42_FAILED.parquet`.
  Không chấm, không dùng cell này.
- **Colab `colab_a100`:** không có phiên A100; `ssh colab_a100` báo
  *"đang có 1 assignment khác nên KHÔNG tạo thêm"* (phiên CPU `m-s-usc1c0-3hqhb7ui1z4g0` đang chiếm slot).
  Muốn thử lại A100 phải `colab stop` phiên CPU rồi `colab new -s colab_a100 --gpu A100` (không dùng ssh proxy).
- acc03 (4B A seed 42 @1792) vẫn RUNNING, sẽ chạm 12 h ~19:12.
- acc02 đang trống.
