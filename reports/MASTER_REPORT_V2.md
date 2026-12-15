# MASTER REPORT V2 — Qwen3-4B zh→vi + Data Enrichment H1

> **Trạng thái:** `DRAFT` — khung báo cáo, chờ A100 hoàn tất 1.500 step và eval COMET-da.
>
> **Nguồn số liệu tự động:**
> - `reports/zhvi_eval/score_report.json` — COMET-da trên 2 tập eval
> - `reports/H1_SCORE_REPORT.json` — chấm điểm H1 (5.000 dòng)
> - `reports/H1_BACKTRANSLATE_REPORT.json` — back-translate + Master v2
> - `runs/qwen4b_zhvi_s42/run_natural_seed42.json` — thông tin run (trên A100)
>
> Các ô `TBD` sẽ được điền khi có kết quả. Không sửa số liệu thủ công nếu đã có file JSON.

---

## 0. TL;DR

- **Mô hình:** Qwen3-4B + LoRA, train zh→vi trên `Master_train_zh_vi` (142.845 dòng, ~8,15M token).
- **Kết quả tập gốc (231 dòng, reference người):** COMET-da = **0.8238**.
- **Kết quả Siêu Eval (231 dòng, reference Qwen3.8-27B):** COMET-da = **0.8120**.
- **Data Enrichment:** H1 5.000 dòng → **1.857** dòng `score ≥ 4` (37,14%) → back-translate Việt→Trung **1.857/1.857** thành công → `Master_train_vi_zh_v2` (**105.738** dòng, ~**4,370M** token).
- **Kết luận chính:** Siêu Eval **khắt khe hơn** tập gốc (-0,0118), chủ yếu do title (-0,0343); attribute không đổi, description nhích lên (+0,0081). Sau khi fix inference, **0 câu rỗng** ở cả hai tập.

---

## 1. Bối cảnh & mục tiêu

Người dùng Việt cần đọc/đối chiếu listing 1688 (tiếng Trung). Dự án xây pipeline:

1. **zh→vi**: dịch listing Trung → Việt để đọc hiểu.
2. **vi→zh** (hậu phương): chuẩn bị dữ liệu để có thể train lại chiều ngược nếu cần.
3. **Đánh giá 2 tầng**: tập gốc có reference người + Siêu Eval do LLM mạnh tạo reference.

Câu hỏi nghiên cứu:

- Qwen3-4B + LoRA zh→vi đạt chất lượng nào trên 1688?
- Reference do LLM mạnh (Qwen3.8-27B) tạo ra có làm thay đổi xếp hạng/điểm số không?
- Lọc H1 bằng LLM + back-translate có tạo được tập vi→zh bổ sung chất lượng cao không?

---

## 2. Cấu hình training zh→vi

| Thành phần | Giá trị |
|---|---|
| Base model | `Qwen/Qwen3-4B` |
| Phương pháp | LoRA `r=16`, `alpha=32`, `dropout=0.05`, `target_modules=all-linear` |
| Dữ liệu | `data/cleaned/Master_train_zh_vi.parquet` — **142.845 dòng**, ~**8,148M token** |
| Nhóm dữ liệu | 1688_attribute 66.501; 1688_description 38.962; 1688_title 14.540; tiki_attribute 12.486; tiki_title 10.356 |
| Seed | 42 |
| Steps | 1.500 |
| Max sequence | 1.536 |
| Micro-batch | 4 (batch 8 OOM trên A100 40GB) |
| Learning rate | 1e-4, cosine, warmup 20 |
| Phần cứng | Colab A100 **40GB** |
| Tốc độ | ~27,8 s/step (VRAM ~24,9/40 GB) |
| Checkpoint | mỗi 50 step, upload HF `ntquang0410/qwen4b-zh-vi-campaign` |
| Đánh giá trong train | greedy, `eval_max_seq=1536` |

> Ghi chú vận hành: Colab giới hạn phiên A100 **1 giờ** (`fit=3600`), nên run được
> auto-resume qua nhiều phiên; xem mục 7.

---

## 3. Kết quả mô hình zh→vi

### 3.1 Tổng hợp

| Tập eval | Số dòng | Reference | COMET-da | Hyp rỗng |
|---|---:|---|---:|---:|
| `eval_1688_zh_vi` (gốc) | 231 | Người | **0.8238** | 0 |
| `eval_1688_super_vi` (Siêu Eval) | 231 | Qwen3.8-27B | **0.8120** | 0 |

### 3.2 Theo `pair_type`

| Tập | attribute | title | description |
|---|---:|---:|---:|
| Gốc | 0.8241 | 0.7982 | 0.8744 |
| Siêu Eval | 0.8241 | 0.7639 | 0.8825 |

### 3.3 Nhận xét định tính

- **Không còn hypothesis rỗng** sau khi inference lại với `padding_side='left'`, `pad_token=eos`, regex làm sạch tiền tố và retry với `min_new_tokens` (0/231 ở cả hai tập).
- **Title là stratum yếu nhất**: 0,7982 (gốc) và 0,7639 (Siêu Eval).
- **Description mạnh nhất**: 0,8744 (gốc) và 0,8825 (Siêu Eval).
- **Attribute ổn định**: 0,8241 ở cả hai tập.
- **Việc reference của Siêu Eval dài hơn +25,2 ký tự khiến mô hình 4B bị phạt điểm ở stratum Title do xu hướng sinh câu ngắn gọn, súc tích.**
- Không còn tiền tố rác (`system`, `</think`) trong hypothesis sau khi làm sạch.

---

## 4. So sánh tập gốc vs Siêu Eval

| Chỉ số | Tập gốc | Siêu Eval | Chênh lệch |
|---|---:|---:|---:|
| COMET-da trung bình | 0.8238 | 0.8120 | **-0.0118** |
| Tỷ lệ câu COMET-da ≥ 0,8 | 69,70% | 60,61% | -9,09 điểm % |
| Độ dài reference trung bình | 293,5 | 318,7 | +25,2 ký tự |

**Diễn giải:**

- **Siêu Eval khắt khe hơn tập gốc**: COMET-da thấp hơn **0,0118**.
- Chênh lệch theo `pair_type`:
  - **title**: 0,7982 → 0,7639 (**-0,0343**) — giảm mạnh nhất.
  - **attribute**: 0,8241 → 0,8241 (**0,0000**) — không đổi.
  - **description**: 0,8744 → 0,8825 (**+0,0081**) — nhích lên.
- Reference của Siêu Eval dài hơn **+25,2 ký tự** (318,7 vs 293,5). Mô hình 4B có xu hướng sinh title ngắn gọn, súc tích, nên bị phạt ở stratum Title khi reference yêu cầu nhiều thông tin hơn.
- Tỷ lệ câu đạt ≥ 0,8 giảm từ **69,70% → 60,61%**, xác nhận Siêu Eval là phép thử khó hơn.
- **Khuyến nghị:** dùng tập gốc làm **metric xếp hạng chính** (reference người); Siêu Eval làm **chẩn đoán độ bền** và kiểm tra mức độ đầy đủ thông tin.

---

## 5. Data Enrichment: H1 → `Master_train_vi_zh_v2`

### 5.1 Chấm điểm H1

| Thành phần | Giá trị |
|---|---|
| Nguồn | `data/cleaned/H1_clean_zh_vi.parquet` (38.962 dòng) |
| Mẫu chấm | 5.000 dòng, seed 42 |
| Chia account | 2.500 NTQ / 2.500 TNA |
| Model chấm | Qwen3.8-27B, `enable_thinking=False` |
| Rate | ~2,1 s/request/account |
| Checkpoint | mỗi 500 dòng |
| **Tỷ lệ `score ≥ 4`** | **37,14%** → **1.857 câu** |
| Phân bố điểm 1–5 | 1: 2.239 · 2: 729 · 3: 175 · 4: 1.084 · 5: 773 |
| Thời gian chấm | 105 phút, 0 lỗi, latency 1,37 s |

### 5.2 Back-translate

| Thành phần | Giá trị |
|---|---|
| Đầu vào | các dòng H1 `score ≥ 4` (tối đa 2.000) |
| Model | DeepSeek-V4-Flash |
| Prompt | Việt→Trung, giữ văn phong mô tả sản phẩm TMĐT |
| Thành công | **1.857 / 1.857** (100%) |
| File | `data/cleaned/H1_vi_zh_augmented.parquet` |

### 5.3 Gộp Master vi→zh v2

| Thành phần | Giá trị |
|---|---|
| A_train gốc | 103.883 dòng (đảo cột zh→vi thành vi→zh) |
| H1 augmented | **1.857** dòng → **1.855** sau dedup với A |
| Tổng sau dedup | **105.738** dòng |
| Token xấp xỉ | **4,370M** |
| File | `data/cleaned/Master_train_vi_zh_v2.parquet` |

Kiểm tra chất lượng nhanh:
- `H1_aug`: tỷ lệ ký tự CJK ở `source` = 0,0001 (thuần Việt), ở `target` = 0,648 (Trung) → đúng chiều vi→zh.
- `A`: CJK `source` = 0,013, `target` = 0,580 → đúng chiều, còn vài ký tự Trung trong số liệu/thuật ngữ.
- Không có cặp `(source, target)` trùng lặp sau dedup.

### 5.4 Vì sao đây là "chất lượng cao"?

- Chỉ giữ câu H1 được LLM mạnh chấm **≥ 4/5** → loại câu máy móc/translationese.
- Back-translate tạo cặp Việt→Trung **song song thật**, không phải copy reference.
- Giữ nguyên văn phong TMĐT, số liệu, đơn vị.
- Dedup theo `(source, target)` trước khi shuffle để tránh trùng lặp.
- Đây là **bổ sung có kiểm soát**, không thay thế A_train; dùng làm hậu phương khi train lại vi→zh.

---

## 6. Bối cảnh vi→zh trước đó (để so sánh)

| Mô hình / recipe | COMET-da 1688 |
|---|---:|
| Qwen3-4B A-natural s42 (legacy tốt nhất) | 0,8584 |
| Qwen3-4B A-natural 3 seed | 0,7464 ± 0,0007 |
| Qwen3-4B B-balanced 3 seed | 0,7301 ± 0,0008 |
| NLLB 5-seed | thấp hơn Qwen ~0,13 |

> `Master_train_vi_zh_v2` **chưa được train** trong đợt này. Mục tiêu là chuẩn bị dữ liệu
> để nếu cần train lại vi→zh, có thể so sánh trực tiếp với baseline legacy.

---

## 7. Vận hành & độ bền

### 7.1 Giới hạn Colab

- Phiên A100 bị thu hồi sau **1 giờ** (`fit=3600` trong assignment).
- Không phải OOM/lỗi code.
- Giải pháp: `auto_resume_a100.sh` — checkpoint mỗi 50 step lên HF, resume từ checkpoint mới nhất.

### 7.2 Lịch sử resume

| Phiên | Bắt đầu (UTC) | Step đầu | Step cuối | Checkpoint HF | Ghi chú |
|---|---|---:|---:|---|---|
| 1 | 20:35 | 0 | TBD | step50, step100, … | phiên gốc |
| 2 | TBD | TBD | TBD | TBD | auto-resume |
| … | … | … | … | … | … |

### 7.3 Sự cố & xử lý

| Thời điểm | Sự cố | Xử lý |
|---|---|---|
| 19:09–20:09 | A100 session bị thu hồi sau 1h, mất run đầu | Chuyển checkpoint 50 step + auto-resume |
| TBD | TBD | TBD |

---

## 8. Kết luận & next steps

### Kết luận

- Qwen3-4B + LoRA zh→vi hoàn thành **1.500 step**; COMET-da đạt **0.8238** trên reference người và **0.8120** trên Siêu Eval.
- **Siêu Eval khắt khe hơn** tập gốc **0,0118**, tập trung ở title (-0,0343); attribute không đổi, description nhích lên (+0,0081).
- **Title là stratum yếu nhất** (0,7982 / 0,7639); sau khi fix inference (`padding_side='left'`, regex, retry) **không còn câu rỗng** ở cả hai tập.
- **Data Enrichment thành công**: 1.857 câu H1 `score ≥ 4` → back-translate 100% → `Master_train_vi_zh_v2` 105.738 dòng, sẵn sàng làm hậu phương vi→zh.
- Chất lượng tổng thể tốt cho một mô hình 4B train 1.500 step; dư địa cải thiện chính là title và độ đầy đủ thông tin khi reference dài hơn.

### Next steps

1. Nếu COMET-da zh→vi đạt kỳ vọng: đóng gói adapter, viết card model, push HF public/private theo quyết định.
2. Nếu cần cải thiện: thử `max_seq` lớn hơn, batch lớn hơn (A100 80GB), hoặc bổ sung dữ liệu description.
3. Vi→zh: cân nhắc train `Master_train_vi_zh_v2` và so sánh với legacy 0,8584.
4. Chuẩn hóa báo cáo tự động: script đọc JSON → sinh bảng, tránh sửa tay.

---

## Phụ lục A — Artifact & đường dẫn

| Artifact | Đường dẫn |
|---|---|
| Training corpus zh→vi | `data/cleaned/Master_train_zh_vi.parquet` |
| Eval gốc | `data/cleaned/eval_1688_zh_vi.parquet` |
| Siêu Eval | `data/cleaned/eval_1688_super_vi.parquet` |
| H1 sạch | `data/cleaned/H1_clean_zh_vi.parquet` |
| H1 scored | `data/cleaned/H1_scored_5000.parquet` |
| H1 back-translate | `data/cleaned/H1_vi_zh_augmented.parquet` |
| Master vi→zh v2 | `data/cleaned/Master_train_vi_zh_v2.parquet` |
| Adapter zh→vi | `runs/qwen4b_zhvi_s42/adapter_natural_seed42` (A100) |
| HF campaign | `ntquang0410/qwen4b-zh-vi-campaign` |
| Eval script | `tools/eval_zh_vi_campaign.py`, `eval_zh_vi_campaign.sh` |
| Auto-resume | `auto_resume_a100.sh` |
| Watchdog | `watchdog_api_a100.sh` |

## Phụ lục B — Lệnh tái lập

```bash
# 1. Chấm H1
python3 -u tools/api_score_h1.py

# 2. Back-translate + Master v2
python3 -u tools/api_backtranslate_h1.py

# 3. Eval zh→vi (trên A100)
bash eval_zh_vi_campaign.sh

# 4. Auto-resume (local)
setsid nohup bash auto_resume_a100.sh >/dev/null 2>&1 &
```
