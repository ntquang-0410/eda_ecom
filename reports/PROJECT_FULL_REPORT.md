# BÁO CÁO TỔNG HỢP DỰ ÁN — DỊCH TMĐT TRUNG–VIỆT (1688 / TIKI)

> **Ngày tổng hợp:** 2026-12-29  
> **Trạng thái:** Bản tổng hợp cuối phục vụ bàn giao và ra quyết định chọn mô hình.  
> **Phạm vi:** toàn bộ dữ liệu, tiền xử lý (CADO, bitext, làm sạch ký tự, chuẩn hoá đại lượng), các chiến dịch huấn luyện `vi→zh` và `zh→vi`, H1 data enrichment, đánh giá, chẩn đoán lỗi và triển khai API trên AMD MI300X.  
> **Quy ước số:** dấu chấm cho số thập phân, dấu phẩy cho hàng nghìn. Các điểm số chính là **COMET-da trên tập 1688**; COMET-QE Tiki, BLEU, chrF chỉ là chẩn đoán.

---

## 0. TÓM TẮT ĐIỀU HÀNH (TL;DR)

### 0.1. Mô hình chốt

| Hướng | Mô hình / adapter | Dữ liệu | Điểm chính | Trạng thái |
|---|---|---|---|---|
| **`zh→vi`** (production) | `Qwen/Qwen3-4B` + LoRA `r=16, alpha=32`, seed 42; adapter `qwen4b_zhvi_s42/adapter_final` | `Master_train_zh_vi.parquet`: 142,845 dòng, ~8.148M token | **0.8238** (reference người, 231 dòng); **0.8120** (Super Eval Qwen3.8-27B); 0 hyp rỗng | Đang phục vụ trên AMD MI300X |
| **`vi→zh`** (tham chiếu / production cũ) | `Qwen/Qwen3-4B` + LoRA, A-natural, seed 42 — **legacy @ `max_seq=960`** | `A_train` 103,883 dòng (title + attribute) | **0.8584** overall; title 0.8291; attribute 0.8828; description 0.8649 | Adapter phục hồi từ Kaggle; giữ làm mốc tốt nhất |
| **`vi→zh` v2** (chưa train) | Chưa có adapter | `Master_train_vi_zh_v2.parquet`: 105,738 dòng, ~4.370M token | Chưa đánh giá | Dữ liệu đã sẵn sàng, **chưa dùng để train** |

### 0.2. Kết luận chính

1. **`zh→vi` đạt chất lượng dùng được ngay:** clean eval sau khi sửa inference đạt **0.8238** trên reference người và **0.8120** trên Super Eval; **0/231 câu rỗng** ở cả hai tập. Đây là mô hình đang triển khai.
2. **Super Eval khắt khe hơn reference người 0.0118 COMET-da**: title giảm mạnh nhất **−0.0343**, attribute không đổi, description tăng nhẹ **+0.0081**. Reference Super Eval dài hơn **+25.2 ký tự**.
3. **Stratum yếu nhất của `zh→vi` là title:** 0.7982 (reference người) và 0.7639 (Super Eval). Attribute ổn định ở 0.8241; description mạnh nhất 0.8744 / 0.8825.
4. **`vi→zh` tốt nhất là Qwen3-4B A-natural seed 42 legacy @960: 0.8584**, hơn Qwen3-8B B-balanced (0.8572) rất nhẹ nhưng rẻ hơn nhiều. Trong nhóm Qwen4B, A-natural hơn A-balanced 0.0107, B-balanced 0.0113, B-natural 0.0148.
5. **Dữ liệu A/B là dữ liệu thật, cùng chiều `vi→zh`, leak = 0.** H1/H2/H3 bị loại khỏi so sánh `vi→zh` vì leak theo `product_id`, lặp template và (với H1) ngược chiều `zh→vi`. H2/H3 ablation bị dừng, không dùng.
6. **H1 enrichment hoạt động cho chiều `zh→vi`:** 5,000 dòng được chấm, **37.14% đạt score ≥ 4** (1,857 dòng); back-translate thành công **1,857/1,857**; tạo `Master_train_vi_zh_v2` **105,738 dòng** sau dedup. Tuy nhiên **chưa train** mô hình `vi→zh` v2, nên chưa có bằng chứng điểm số cho cải thiện này.
7. **Có một bất thường chưa giải quyết:** chiến dịch Qwen3-4B @ `max_seq=1792` (3 seed) chỉ đạt **0.7464 ± 0.0007** (A) và **0.7301 ± 0.0008** (B), thấp hơn legacy @960 tới ~0.11 COMET-da. Một run riêng seed 2024 @1792 lại đạt **0.8494**. Các run này **không được trộn** vào số liệu chốt; cần audit trước khi dùng chính thức.

---

## 1. BÀI TOÁN, HƯỚNG DỮ LIỆU VÀ CÁCH ĐỌC SỐ LIỆU

### 1.1. Hai hướng dịch

| Hướng | Vai trò | Nguồn tự nhiên | Ghi chú |
|---|---|---|---|
| `vi→zh` | Dịch tiêu đề / thuộc tính / mô tả tiếng Việt sang tiếng Trung | 1688 là dữ liệu Trung gốc, Việt là bản dịch; Tiki là dữ liệu Việt đơn ngữ được back-translate | Dùng cho các campaign A/B và matrix model |
| `zh→vi` | Dịch listing Trung Quốc sang tiếng Việt để đọc hiểu | Dữ liệu 1688 gốc Trung; H1 là cặp thuộc tính Trung → Việt | Hướng phục vụ người dùng cuối; là mô hình đang deploy |

> **Quan trọng:** `A`/`B` là tập `vi→zh`; `H1_clean_zh_vi` là tập `zh→vi`; H1 high-score sau back-translate mới trở thành dữ liệu `vi→zh` bổ sung cho `Master_train_vi_zh_v2`.

### 1.2. Ba họ số liệu không được trộn

| Họ | Định nghĩa | Giá trị tiêu biểu | Dùng để làm gì |
|---|---|---|---|
| **Legacy @960** | Các run `vi→zh` cũ, `max_seq=960`, một số cell có 1 seed; weight legacy phục hồi từ Kaggle | Qwen3-4B A-natural s42 = **0.8584** | Chọn weight `vi→zh` tốt nhất; đối chiếu lịch sử |
| **Campaign @1792** | Các run `vi→zh` trên `tiki-matrix-data` (đã fix leakage), `max_seq=1792`, budget 4M token | Qwen3-4B A natural (3 seed) = **0.7464**; NLLB A (5 seed) = **0.6123** | So sánh sạch theo protocol mới; **không trộn với legacy** |
| **Clean eval `zh→vi`** | Qwen3-4B LoRA trên `Master_train_zh_vi`, inference đã sửa, `max_seq=1536` | Standard **0.8238** / Super **0.8120** | Chốt mô hình `zh→vi` production |

> Trong `ALL_MODELS_METRICS.md`, dòng Qwen3-4B A-natural có `0.8530 ± 0.0039` với 4 seed, nhưng thực tế gồm 3 seed @960 (`0.8584`, `0.8511`, `0.8530`) và seed 2024 @1792 (`0.8494`). Vì vậy báo cáo này **không dùng** con số 0.8530 như một ước lượng thuần @960 hay thuần @1792. Ước lượng thuần @960 cho 3 seed là **0.8542 ± 0.0037**.

### 1.3. Nguyên tắc trích dẫn

- **Xếp hạng model/recipe** chỉ dùng `COMET-da` trên 1688 (231 dòng, reference người).
- **COMET-QE Tiki** (627 dòng) không có reference người; chỉ là chẩn đoán.
- **Human eval Tiki:** đã sinh sheet 120 item × 4 hệ thống nhưng **chưa có người chấm**; trạng thái `MISSING`.
- Mọi so sánh paired dùng bootstrap 2,000 lần theo cluster `product_id`; CI này **chỉ phủ bất định của eval**, không phủ seed/training variance.
- Báo cáo `eval_F_v2` (858 dòng, sạch nội dung) là mốc chuẩn; không dùng bảng `eval_F` gốc 1,500 dòng để kết luận (bảng gốc có 642/1,500 dòng leak).

---

## 2. NGUỒN DỮ LIỆU VÀ EDA

### 2.1. Nguồn 1688

| Hạng mục | Giá trị |
|---|---:|
| File gốc | `data/raw/bilingual_zh_vi.parquet` — **16,348 dòng × 30 cột** |
| Sau dedup title | **16,133 sản phẩm** (bỏ 213) |
| Attribute names | 397,407 (median 22/sản phẩm) |
| Attribute values | 681,232 (median 39/sản phẩm) |
| Key attribute trùng đã gộp | 3,748 |
| Value tiếng Việt còn chữ Hán | 4,934 |
| Alignment attribute theo tên | **99.52%** |
| Title trùng lặp gốc | 485 (~2.97%) |
| Cặp `(title_zh, title_vi)` trùng gốc | 211 |
| `title_zh` có từ Latin | 6,252 (38.2%) |
| `description_zh` có từ Latin | 15,958 (97.6%) |
| `title_zh == title_vi` | 2 |
| Description rỗng | VI 0; ZH 0 |
| Description trùng | VI 18; ZH 79 |

**Điểm dữ liệu quan trọng:**

- 1688 là dữ liệu **Trung gốc — Việt dịch**; cặp tự nhiên là `zh→vi`. Khi dùng cho `vi→zh`, chiều được đảo lại.
- `attributes_vi` và `attributes_zh` **không cùng thứ tự**; không thể ghép theo index. Pipeline phải align theo **tên khóa** (`align_1688_attributes.py`), đạt 99.52%.
- Có hiện tượng `stuffing`, `truncated`, `bloated`; các flag được giữ để audit, không xóa hàng loạt.
- Không có raw/source script cho Tiki trong repo; Tiki chỉ có artifact đã clean.

### 2.2. Nguồn Tiki

| Hạng mục | Giá trị |
|---|---:|
| Artifact Tiki sạch | `data/cleaned/tiki_vi_cado.parquet` — **13,200 × 37** |
| `title_zh` / `description_zh` | Rỗng 100% (Tiki là dữ liệu Việt đơn ngữ) |
| Tiki title + attribute BT units | **45,709 units** cho mỗi model BT |
| Split units | train 36,434 / dev 4,824 / test 4,451 |
| Unique source | 28,620 |
| Source có nhiều target | 131 (0.6B), 337 (1.7B), 380 (4B), 427 (8B) |
| Cặp trùng | 16,942 (0.6B), 16,690 (1.7B), 16,641 (4B), 16,567 (8B) |

**Chất lượng BT Tiki title/attribute (flag heuristic):**

| Model | Hard drop | Untranslated | Partial VI | Latin only | Ratio out | Number mismatch |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 4.82% | 2.39% | 4.88% | 1.42% | 0.58% | 3.80% |
| Qwen3-1.7B | 4.95% | 0.31% | 2.04% | 0.63% | 2.52% | 6.73% |
| Qwen3-4B | 1.24% | 0.07% | 1.28% | 0.10% | 0.19% | 3.01% |
| Qwen3-8B | 1.03% | 0.05% | 1.23% | 0.02% | 0.12% | 3.24% |

**Sau làm sạch Tiki title/attribute:**

| Model | Giữ | Loại | % giữ | Test dùng được | Cặp unique (train+dev) |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 43,694 | 2,204 | 95.59% | 4,262 | 24,493 |
| Qwen3-1.7B | 43,629 | 2,262 | 95.45% | 4,269 | 24,894 |
| Qwen3-4B | 45,192 | 566 | 98.87% | 4,402 | 26,161 |
| Qwen3-8B | 45,285 | 470 | 99.07% | 4,405 | 26,309 |

### 2.3. Tiki description back-translation

- Tiki có **13,200 sản phẩm** description.
- Pipeline BT description chọn **Qwen3-4B** làm model chính; Qwen3-8B chỉ chạy **11,900/13,200** sản phẩm (thiếu 1,300 description dài nhất) nên chưa kết luận 8B > 4B.
- Trên cùng 11,321 sản phẩm: 4B QC ok **89.9%**, 8B **91.2%**; khác biệt nhỏ, 8B chưa phủ đủ đuôi dài.

| Model BT | Input rows | Good | QC ok | QC ok % | Dedup bỏ | Units | Train | Token (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 13,200 | 8,823 | 8,091 | 61.3% | 729 | 7,868 | 6,292 | 3.881 |
| Qwen3-1.7B | 13,200 | 9,550 | 8,984 | 68.1% | 714 | 9,125 | 7,238 | 5.259 |
| **Qwen3-4B** | **13,200** | **11,712** | **11,276** | **85.4%** | **701** | **11,404** | **9,052** | **6.363** |
| Qwen3-8B | 11,900 | 11,374 | 10,752 | 90.3% | 579 | 10,342 | 8,243 | 5.494 |

**Chọn 4B:** phủ đủ 13,200 sản phẩm, QC pass 85.4%, đủ tốt để làm nguồn Tiki description; 8B chỉ là bản partial chưa công bằng.

---

## 3. TIỀN XỬ LÝ DỮ LIỆU

### 3.1. CADO — làm sạch từ tiếng Anh dư thừa

CADO chạy trên `data/raw/bilingual_zh_vi.parquet` (16,348 dòng), sinh artifact `bilingual_zh_vi_cado.parquet`; **T0–T4 + CADO-VI đã chạy full**, T5 (bge-m3) là opt-in và chưa chạy lại trong lần refactor.

| Tầng | Tên | Quyết định | Nguồn |
|---|---|---|---|
| T1 | Whitelist | **Giữ** brand, tech term, đơn vị, từ mượn | `csv/whitelist.csv` (289 từ unique) |
| T2 | Pattern | **Giữ** model code, ALL-CAPS ≤5, CamelCase, từ ≤2 ký tự | regex |
| T3 | Auto loanword | **Giữ** từ lặp ≥3 lần nhưng overlap CEDICT <20% | `cado_core/rules.py` |
| T4 | CC-CEDICT | **Xoá** nếu bản dịch tiếng Trung xuất hiện trong cùng văn bản | CC-CEDICT 125,207 entry |
| T5 | bge-m3 | **Xoá** nếu xoá từ mà embedding câu gần như không đổi (>0.98) | `BAAI/bge-m3`, opt-in |
| CADO-VI | Map EN→VI | Xử lý từ tiếng Anh trong title/description tiếng Việt | `cado_core/cado_vi.py`, 16 từ map |

**Kết quả kiểm chứng T0–T4 + CADO-VI:**

| Chỉ số | Giá trị |
|---|---:|
| Tổng occurrence trong `title_zh` | 9,721 |
| Từ bị xoá | 183 |
| Sản phẩm đổi `title_zh_cleaned` | 145 |
| Auto loanword được giữ | 41 / 478 ứng viên |
| CADO-VI đổi `title_vi_cleaned` | 101 |
| CADO-VI đổi `desc_vi_cleaned` | 73 |
| Bitext preprocess còn lại | 16,346 (loại 2 CJK copy) |

**Lưu ý:** `description_zh` là opt-in; chạy thêm cột này xoá **985 occurrence / 372 dòng** và có thể phá model code (`Type-c`), chỉ dùng sau khi review. Boundary được xử lý bằng lookaround Latin thay vì `\b` để không xoá nhầm trong chuỗi Hán.

### 3.2. Bitext mining / lọc cặp câu

- Preprocess V1–V16, flags, cosine bge-m3, lexical overlap, hybrid, label.
- **Cosine** giữa `title_zh_cleaned` và `title_vi_cleaned`.
- **Lexical overlap** = Jaccard trên brand/model/số/đơn vị; nếu một câu không có entity nào thì `NaN` (không gán 1.0).
- **Hybrid** = `0.7 × cosine + 0.3 × lexical`; nếu lexical `NaN` thì dùng cosine.
- Mặc định cosine: DISCARD nếu cosine < **0.55**.
- Hybrid: DISCARD nếu cosine < 0.55 **hoặc** hybrid < **0.50**.

**Kết quả trên 16,346 dòng preprocess:**

| Chỉ số | Giá trị |
|---|---:|
| Tổng cặp chấm | 16,346 |
| KEEP | **16,201** |
| DISCARD | **145** |
| Cosine mean | **0.7021** |
| Cosine min / max | 0.4399 / 0.9341 |
| Lexical overlap mean | 0.1534 |
| Hybrid mean | 0.5375 |
| Confidence HIGH / MEDIUM | 3,332 / 12,869 |

> Artifact cosine hiện tại là legacy từ lần chạy trước; T5/cosine chưa chạy lại vì cần tải bge-m3 (~2.2 GB). Báo cáo ghi rõ khi trích dẫn.

### 3.3. Làm sạch ký tự nhiễu

Chuẩn hoá NFC; full-width chữ/số → ASCII; ngoặc Trung → ASCII; bỏ control, zero-width, bidi, variation selector, PUA, emoji; bỏ HTML tag/entity, URL, template `{var}` (giữ nội dung); gộp dấu câu lặp (giữ `…`); bỏ ngoặc lẻ. Áp dụng cho 1688 (title, description, attribute name+value VI/ZH) và Tiki (source/target/key; full/train/units). Raw output giữ nguyên để audit.

| Nhóm | Trước | Sau |
|---|---:|---:|
| `【】〖〗〔〕丨` (1688 attr) | 53,050 `【` + 52,910 `】` + 489 `丨` | 0 |
| `（）` full-width (1688 attr_zh) | 31,260 | 0 (đã thành ASCII) |
| Emoji / `★` (attr) | 612–617 dòng | 0 |
| PUA icon font (Tiki) | 1 dòng | 0 |
| Template `{var}` | 54 attr + 15 Tiki source | 0 (giữ nội dung) |
| HTML tag/entity thật | 8–11 description | 0 |
| URL | 2 description | 0 |
| Ngoặc lẻ | 1,291 attr_zh; 46 Tiki source | 0 |
| Dấu câu lặp (Tiki source) | 200 | 0 (trừ `…`) |
| Control / zero-width / bidi / variation | 0 phát hiện | 0 |

Sau làm sạch: 1688 alignment 90.21% sản phẩm align đủ attribute; phân bố `qty_status` gần như không đổi.

### 3.4. Chuẩn hoá đại lượng

Module `cado_core/quantity_norm.py`; 32 test pass. Quy trình: NFKC → phân số → trích số (Ả Rập, số Hán) → khớp đơn vị dài nhất → quy về SI → signature `(dimension, base_value)` → so khớp multiset với dung sai 2%.

**Đơn vị hỗ trợ:** length, mass, volume, area, power, voltage, current, capacity, temperature, time, data, count, currency. **Strict mode** chỉ so đại lượng vật lý, bỏ qua bare number, count, year. Phân loại mismatch: `strong` (cùng dimension, giá trị lệch), `weak` (chỉ một bên có dimension).

| Nhóm | Cặp có đại lượng | Naive match | Quantity match | Cứu được | Bắt thêm | Strong mismatch |
|---|---:|---:|---:|---:|---:|---:|
| 1688 title | 7,632 / 16,133 (47.3%) | 84.66% | **89.92%** | 695 | 274 | 49 |
| 1688 attribute | 104,787 / 395,575 (26.5%) | 68.13% | **96.14%** | 30,823 | 1,473 | 736 |
| Tiki units (8B) | 19,849 / 45,652 (43.5%) | 92.51% | **95.20%** | 1,269 | 735 | 263 |

> Báo cáo `QUANTITY_NORMALIZATION.md` ghi 12,432 cặp attribute được cứu; file audit JSON mới hơn có 30,784 rescued trên 395,493 cặp (96.29%). Xu hướng và kết luận không đổi; khi trích dẫn nên kèm nguồn cụ thể.

Chính sách đề xuất: `strong_mismatch` → weight 0.0 hoặc 0.3; `weak` → 0.7; match → 1.0. Không dùng number mismatch làm hard filter vì có thể mất 22–32% description BT; nếu dùng thì `hard` weight 0.5.

### 3.5. Chất lượng dữ liệu BT description

- `number_mismatch` là lỗi phổ biến nhất ở mọi model BT description (4,248–6,295 dòng).
- Sau retry, empty còn lại: 0.6B 798; 1.7B 626; 4B 393; 8B 619 — đã nằm ngoài `units` (`needs_review`).
- Với 4B, `hard` number mismatch chiếm 22.2% units (2,533/11,404), token hard 1.68M/6.19M; chính sách đề xuất weight 0.5 thay vì xoá.

### 3.6. Dataset C (production mix)

Đã dựng nhưng **không phải trục chính của báo cáo này**:

| Chỉ số | Giá trị |
|---|---:|
| Rows | 146,948 |
| Token | 19.312M |
| Split | train 128,153 / dev 9,512 / test 9,283 |
| Eval C | 900 dòng, 150 mỗi stratum, lấy từ dev |
| Token share natural | 1688_desc 42.8%; tiki_desc 32.2%; 1688_attr 16.6%; 1688_title 3.9%; tiki_title 2.5%; tiki_attr 2.1% |

Cấu hình C: `natural`, `balanced_B`, `title_boost`, `attr_boost`. Các kết quả chính thức trong báo cáo này dùng A/B và matrix, không dùng C.

---

## 4. TẬP A/B, TOKEN SHARE, LEAKAGE VÀ PROTOCOL ĐÁNH GIÁ

### 4.1. Định nghĩa A/B

| | Tập A | Tập B |
|---|---|---|
| Nhóm | `1688_title`, `1688_attribute`, `tiki_title`, `tiki_attribute` | `1688_title`, `1688_description`, `tiki_title`, `tiki_description` |
| Token natural | 1688_attr 65.1%; 1688_title 16.0%; tiki_title 10.4%; tiki_attr 8.6% | 1688_desc 56.6%; tiki_desc 34.9%; 1688_title 5.1%; tiki_title 3.3% |
| Đơn vị | Cặp title + cặp thuộc tính `name:value` | Title + description dài |
| Điểm mạnh | Attribute, title | Description |

### 4.2. Kích thước và xử lý

| Bộ | Input rows | Empty dropped | Dedup | Rows full | Rows units | Chunked parents | Token (M) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 118,477 | 0 | 0 | 118,732 | 118,732 | 127 | 4.842 |
| B | 59,209 | 1,532 | 485 | 57,999 | 57,406 | 626 | 15.710 |

> A trước dedup exact pair có 118,688 dòng; bỏ 211 cặp trùng còn 118,477 dòng đầu vào processing. B là raw BT trước QC.

**Tập A sau processing:**

| Group | Rows | Token share | Median token |
|---|---:|---:|---:|
| 1688_title | 16,133 | 15.5% | 46.5 |
| 1688_attribute | 73,815 | 66.1% | 9.9 |
| tiki_title | 13,057 | 10.1% | 34.6 |
| tiki_attribute | 15,727 | 8.3% | 9.0 |

Split A: train 103,883 / dev 7,536 / test 7,313; eval A 1,200 dòng.

**Tập B sau processing:**

| Group | Rows | Token share | Median token |
|---|---:|---:|---:|
| 1688_title | 16,133 | 4.8% | 46.5 |
| 1688_description | 16,819 | 52.6% | 472.5 |
| tiki_title | 13,057 | 3.1% | 34.6 |
| tiki_description | 11,397 | 39.5% | 535.7 |

Split B: train 49,166 / dev 4,169 / test 4,071; eval B 900 dòng.

**Tập A/B dùng cho campaign 4M token:**

| Tập | Rows train | Eff tokens | Epoch @4M |
|---|---:|---:|---:|
| A_train | 103,883 | ~4.272M | ~0.936 |
| B_train_sub (4.27M, seed 42) | 15,494 | 4.272M | ~0.936 |

`tiki-matrix-data` (bản fix leakage) có A 111,129 rows = train 103,626 + dev 7,503; B 54,006 rows = train 49,774 + dev 4,232; policy dùng train+dev và eval tách riêng.

### 4.3. Phase 0 — token share và weight

Đo trên pair table 1688 + Tiki 8B, token ước lượng `VI/3.6 + ZH/1.6` ký tự:

| Trạng thái | Tổng token | 1688 desc | 1688 attr | Tiki | 1688 title |
|---|---:|---:|---:|---:|---:|
| Tự nhiên (chưa cap, chưa weight) | 15.23M | 55.0% | 33.1% | 6.9% | 4.9% |
| Sau cap 15 attribute/sản phẩm | 13.48M | 62.1% | 24.4% | 7.9% | 5.6% |
| Sau base weight + cap 15 | 10.44M | 64.2% | 18.9% | 9.9% | 6.9% |
| Sau dedup + chunk | 13.23M | 63.2% | 24.3% | 6.8% | 5.7% |

Weight cần để đạt target:

| Cấu hình | title | attr | desc | tiki |
|---|---:|---:|---:|---:|
| balanced | 1.40 | 0.74 | 0.21 | 1.65 |
| no_desc | 1.77 | 0.72 | 0.00 | 1.50 |
| tiki_heavy | 0.81 | 0.46 | 0.14 | 2.58 |
| title_heavy | 2.15 | 0.49 | 0.10 | 1.27 |

Description p50 472 token, p95 936–1006, max 6,640; 358 dòng >1,280 token được chunk; 6,881 dòng >512 token. Sau dedup + chunk, p50 472, p95 936, p99 1,191, max 1,280.

> **Token accounting cảnh báo:** `eff_tokens = clip(960)` là heuristic, không phải tokenizer thật. Với tokenizer Qwen3-4B, A 4M heuristic ≈ **6.56M Qwen tokens** (epoch 0.8855); B ≈ **5.93M Qwen tokens** (epoch 0.2477). B có ~87% description không bao giờ được học; 12.9–30.4% target Tiki description bị cắt tùy cách đếm. Đây là hạn chế bắt buộc ghi khi so sánh A/B.

### 4.4. Leakage audit và `eval_F_v2`

**Lỗi cũ:** `product_id` disjoint = 0 nhưng nội dung leak rất lớn. Trên `eval_F` 1,500 dòng:

| Tiêu chí | A | B |
|---|---:|---:|
| Source trùng nguyên văn | 43 (2.87%) | 10 (0.67%) |
| Source trùng NFKC+casefold | 76 (5.07%) | 11 (0.73%) |
| Cặp `(source,target)` trùng khít | 14 | 0 |
| Near-dup cluster (`nhom_trung` + title + MinHash) | **584 (38.93%)** | **511 (34.07%)** |
| Tổng leak union 5 khóa | **584** | **511** |

Nguyên nhân chính: 2/3 title 1688 trong eval cùng nhóm near-duplicate với train do split cũ chỉ theo `product_id`.

**`eval_F_v2`:** loại một dòng eval nếu khớp bất kỳ khóa nào với train+dev của A hoặc B: `product_id`, `source_hash` (NFKC+casefold+whitespace), `source_hash_strong` (bỏ punctuation/space), `pair_hash`, `near_dup_cluster_id` (nhóm trùng 1688 + title cluster Tiki + MinHash LSH 0.8/32 perm/5-char shingles).

Kết quả: **1,500 → 858 dòng**:

| Stratum | 858 | 831 common |
|---|---:|---:|
| 1688/title | 90 | 90 |
| 1688/attribute | 96 | 96 |
| 1688/description | 45 | 45 |
| tiki/title | 291 | 291 |
| tiki/attribute | 224 | 206 |
| tiki/description | 112 | 103 |
| **Tổng** | **858** | **831** |

> 831 common loại thêm 27 dòng Tiki (18 attribute + 9 description) vì có cell hyp rỗng, sau đó 858 trở thành index chính thức từ 2026-11-27. Trong báo cáo này, `eval_paired_858.parquet` là index canonical cuối cùng: 1688 = 231, Tiki = 627.

**Tác động:** xếp hạng model không đổi; chênh lệch tuyệt đối lớn nhất so với eval gốc là **0.018 COMET** (Qwen-B Tiki). Trên Tiki QE, leaked rows bị chấm cao hơn ~0.07–0.13; trên 1688 chênh ≤0.013. `eval_F` gốc chỉ còn giá trị đối chiếu lịch sử.

**Leak của bộ A/B khi train:** 0 sản phẩm trùng eval; H1 lọc thêm **149 sản phẩm / 461 dòng** trùng `eval_F_v2`. A/B train dùng product-level split, test không đưa vào train.

**So sánh nhanh A/B với H1/H2/H3 (lý do loại khỏi `vi→zh`):**

| Bộ | Hướng | Dòng | Cặp unique | Source trùng | distinct-3 | Leak dòng / sản phẩm |
|---|---|---:|---:|---:|---:|---:|
| A_train | vi→zh | 103,883 | 103,883 | 3.3% | 0.392 | 0 |
| B_train_sub | vi→zh | 15,494 | 15,494 | 0.1% | 0.356 | 0 |
| H1_1688_desc | zh→vi | 394,662 | 57,877 | 85.3% | 0.117 | 3,672 / 157 |
| H2_tiki_desc | vi→zh | 87,056 | 19,454 | 77.7% | 0.250 | 3,415 / 483 |
| H3_tiki_desc_ctx | vi→zh | 87,112 | 19,651 | 77.6% | 0.252 | 3,419 / 483 |

- Sau khi lọc sản phẩm trùng eval: H1 390,990 dòng / 57,260 cặp; H2 83,641 / 18,751; H3 83,693 / 18,936.
- H2 ∩ H3 = 16,816 cặp chung: **86.4%** cặp H2 nằm trong H3, **85.6%** ngược lại → gần như cùng một bộ.
- H1 là cặp thuộc tính `name:value` ngược chiều và phía Việt là translationese; H2/H3 cũng là cặp thuộc tính dạng template, không đại diện cho câu mô tả dài. Vì vậy không trộn trực tiếp vào A/B; H2H3 ablation bị dừng.

### 4.5. Protocol đánh giá

- Index: `data/cleaned/eval_paired_858.parquet` — 858 dòng; `eval_id` là khóa join; hash `9bb7df86...`.
- Join hyp theo `eval_id`; **hyp rỗng = 0 điểm, không lọc dòng**; coverage báo cáo riêng 1688/Tiki.
- Metric xếp hạng: **COMET-da `Unbabel/wmt22-comet-da`** trên 1688.
- Metric chẩn đoán: **COMET-QE `Unbabel/wmt20-comet-qe-da`** trên Tiki; BLEU/chrF câu trên 1688.
- `macro_w` = trung bình theo số dòng; `macro_unw` = trung bình 3 stratum bằng nhau.
- Bootstrap 2,000 lần, cluster `product_id`; `p` một phía cho A > B.
- Seed policy: cell chính ≥5 seed (`7,42,123,2024,2025`); control ≥3 seed; mean ± SD (ddof=1).
- **Human eval Tiki** chưa có; thiết kế 120 item × 4 systems, ≥2 rater, Krippendorff α ≥ 0.6; sheet đã sinh.
- **Lỗi eval từng gặp:** 9 dòng description dài (prompt 971–1,196 token) bị bỏ âm thầm do guard `max_seq=960`; đã sửa bằng `eval_max_seq=1280/1792`; COMET-da 1688 không đổi, QE Tiki tăng ~0.0034 khi sinh lại.

---

## 5. KHẢO SÁT WEIGHT, HYPERPARAM VÀ SÀNG LỌC MODEL

### 5.1. Phase 1 — sàng lọc Qwen 0.6B / 1.7B / 4B / 8B

Cùng harness, 5M token/model, LoRA r=16, left padding; eval 2,000 Tiki test + 1,998 1688 test:

| Model | Tiki pass | 1688 chrF | 1688 qty | Steps | Phút |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 0.8370 | 0.4266 | 0.7983 | 9,597 | 21.6 |
| Qwen3-1.7B | 0.9025 | 0.5268 | 0.8043 | 4,853 | 21.5 |
| **Qwen3-4B** | **0.9565** | 0.5960 | **0.8098** | 2,446 | 31.4 |
| Qwen3-8B | 0.9305 | **0.6114** | 0.8048 | 1,208 | 37.9 |

**Kết luận:** 4B thắng Tiki pass và qty, 8B nhỉnh 1688 chrF nhưng Tiki pass thấp hơn; 0.6B/1.7B không cạnh tranh. **Baseline chọn Qwen3-4B.**

### 5.2. Weight survey A/B — quota sampler

Thiết lập: Qwen3-4B + LoRA r16/all-linear; 4,000,000 token/config; 500 optimizer step; seed 42 và 123 xác nhận; eval A 1,200 dòng, eval B 900 dòng (885 có hyp). **Sampler quota** (không phải `p_i ∝ w_g·t_i`).

**Tập A — title + attribute:**

| Config | 1688 COMET-da | Δ vs natural | Tiki QE |
|---|---:|---:|---:|
| **natural** | **0.856** | 0 | 0.025 |
| attr_heavy | 0.851 | −0.0049 | 0.029 |
| title_heavy | 0.849 | −0.0069 | 0.028 |
| balanced | 0.849 | −0.0074 | 0.025 |
| tiki_heavy | 0.841 | −0.0155 | 0.022 |

Paired bootstrap (seed 42) đều CI không chứa 0 cho Δ1688 của 4 config reweight; Tiki QE không khác biệt. Seed 123 xác nhận `attr_heavy` giảm (−0.0040); không config nào cải thiện Tiki nhất quán. **Kết luận A: giữ `natural`.**

**Tập B — title + description:**

| Config | 1688 COMET-da | Δ vs natural | Tiki QE |
|---|---:|---:|---:|
| title_heavy | **0.857** | +0.0160 | 0.053 |
| **balanced** | 0.855 | +0.0144 | **0.057** |
| tiki_heavy | 0.845 | +0.0047 | 0.052 |
| natural | 0.841 | 0 | 0.056 |
| desc_heavy | 0.835 | −0.0054 | 0.054 |

Seed 123 xác nhận: `balanced` **+0.0147** [+0.0102, +0.0195]; `title_heavy` **+0.0162** [+0.0112, +0.0215]. Tiki QE không đổi đáng kể. **Kết luận B: `balanced` được chọn** (title_heavy tương đương nhưng credit thấp hơn/cực đoan hơn).

**Credit score phụ (gemini-3.8-flash, một phần do quota):**

| Tập | Cao nhất | Thấp nhất |
|---|---|---|
| A (580/1,000) | natural 7.70 | tiki_heavy 7.07 |
| B (680/1,000) | balanced 6.68 | tiki_heavy 6.15 |

**Cảnh báo sampler cũ:** `WEIGHT_EVAL_FINAL.md` (5M token, 625 step, sampler `p∝w·t`) bị lệch nặng do trọng số theo `t_i` tạo phân bố tỷ lệ `Σt_i²` (A natural thực tế attr 88.6% thay vì 65.1%). Kết quả đó chỉ tham khảo lịch sử, không dùng để chốt.

### 5.3. Matrix 5 model × 2 dữ liệu

**Thiết lập:**

| Thành phần | Giá trị |
|---|---|
| Dữ liệu | `tiki-matrix-data` (đã fix leakage); A-natural, B-balanced |
| Budget LLM | 4,000,000 token / 500 step, seed 42 |
| Qwen3-8B | `Qwen/Qwen3-8B`, bf16, LoRA r16/α32/dropout 0.05/all-linear, lr 1e-4 cosine warmup 20, micro-batch 2, max_seq 960 |
| Qwen3-4B | `Qwen/Qwen3-4B`, cùng LoRA/optimizer, micro-batch 4, max_seq 960 |
| EcomGPT-7B | `damo/nlp_ecomgpt_multilingual-7B-ecom`, LoRA r16/α32, micro-batch 2; prompt Alpaca |
| OpenNMT | OpenNMT-py 3.5.1, 4 layer/256 hidden/8 head/ff 1024, 32k vocab, Noam lr 2.0, label smoothing 0.1, beam 5, max_length 512, replace_unk |
| Moses | phrase-based, eflomal alignment, 3-gram LM, phrase length 7, msd-bidirectional-fe |
| Seed | 42 cho tất cả cell (trừ Qwen4B A/B bổ sung seed 123/7/2024 sau) |

**Kết quả clean trên `eval_F_v2_common` (831 dòng; 1688 231, Tiki 600):**

| Model | Data | 1688 COMET-da | 1688 coverage | Tiki COMET-QE | Tiki coverage | BLEU 1688 | chrF 1688 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | A | 0.8567 | 100% | 0.0521 | 98.6% | 53.37 | 52.00 |
| Qwen3-8B | B | 0.8572 | 100% | 0.0509 | 98.6% | 68.38 | 67.22 |
| Qwen3-4B | A | **0.8584** | 100% | 0.0573 | 98.6% | 39.81 | 39.59 |
| Qwen3-4B | B | 0.8471 | 100% | 0.0461 | 98.6% | 66.96 | 65.55 |
| EcomGPT-7B | A | 0.8250 | 100% | 0.0077 | 100% | 27.55 | 27.16 |
| EcomGPT-7B | B | 0.7634 | 100% | −0.1366 | 97.1% | 14.39 | 15.16 |
| Moses | A | 0.7862 | 100% | −0.2439 | 100% | 33.11 | 35.13 |
| Moses | B | 0.8037 | 100% | −0.1593 | 100% | 65.14 | 63.66 |
| OpenNMT | A | 0.3488 | 100% | −1.4177 | 100% | 0.22 | 1.63 |
| OpenNMT | B-natural | 0.3387 | 100% | −1.4074 | 100% | 2.00 | 3.13 |

**Theo stratum 1688:**

| Model | Data | title | attribute | description | macro_unw | macro_w |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B | A | 0.829 | 0.888 | 0.846 | 0.8542 | 0.8567 |
| Qwen3-8B | B | 0.833 | 0.856 | 0.908 | 0.8656 | 0.8572 |
| Qwen3-4B | A | 0.829 | 0.883 | 0.865 | 0.8589 | 0.8584 |
| Qwen3-4B | B | 0.823 | 0.843 | 0.904 | 0.8567 | 0.8471 |
| EcomGPT-7B | A | 0.807 | 0.867 | 0.771 | 0.8151 | 0.8250 |
| EcomGPT-7B | B | 0.808 | 0.823 | 0.548 | 0.7261 | 0.7634 |
| Moses | A | 0.776 | 0.839 | 0.693 | 0.7694 | 0.7862 |
| Moses | B | 0.772 | 0.820 | 0.832 | 0.8081 | 0.8037 |
| OpenNMT | A | 0.254 | 0.451 | 0.322 | 0.3421 | 0.3488 |
| OpenNMT | B-natural | 0.282 | 0.376 | 0.372 | 0.3433 | 0.3387 |

**Kết luận matrix (clean v2):**

- Xếp hạng: Qwen3-4B A (0.8584) ≈ Qwen3-8B B (0.8572) ≈ Qwen3-8B A (0.8567) > Qwen3-4B B (0.8471) > EcomGPT A (0.8250) > Moses B (0.8037) > Moses A (0.7862) > EcomGPT B (0.7634) >> OpenNMT.
- **Qwen4B A vs B:** B−A = **−0.0113** [−0.0217, −0.0014], có ý nghĩa; description +0.0391 nhưng attribute −0.0394. B dạy description tốt hơn nhưng mất attribute.
- **Qwen4B vs Qwen8B:** A +0.0017 [−0.0073, +0.0116] → hòa; B −0.0101 [−0.0174, −0.0035] → 8B nhỉnh B ~0.010. Description 4B đủ dùng, không vượt tuyệt đối.
- **Qwen8B A vs B:** B−A +0.0005 [−0.0099, +0.0112] → hòa; description +0.0614 nhưng attribute −0.0314.
- **EcomGPT:** B kém A rõ rệt (0.7634 vs 0.8250; Tiki QE −0.1366), description B sụp còn 0.548 — model chuyên ngành không chịu được B với truncation/ít mẫu.
- **Moses:** B hơn A trên 1688 (+0.0176) nhờ description (+0.1394), BLEU cao nhưng COMET-QE Tiki vẫn âm.
- **OpenNMT:** mode collapse (chẩn đoán trên `eval_F` 1,500 dòng: 60.2% câu A có 4-gram lặp, 96.9%/100% câu mất số); xem cảnh báo fairness.

**4×2 matrix cũ** (8 cell, eval_F 1,500 dòng) bị thay thế bởi 5×2/eval_F_v2; bảng cũ chỉ giữ lịch sử. `OpenNMT-B` thực chất là **B-natural**, không phải B-balanced; đã relabel và loại khỏi bảng hiệu ứng B−A.

### 5.4. Control 2×2 Qwen3-4B (tách field và quota)

Eval `eval_F_v2_common` 831 dòng, seed 42:

| Cell | Field | Sampling | 1688 COMET-da | Tiki QE |
|---|---|---|---:|---:|
| `qwen4b_a` | A | natural | **0.8584** | **0.0573** |
| `qwen4b_a_balanced` | A | balanced | 0.8477 | 0.0524 |
| `qwen4b_b` | B | balanced | 0.8471 | 0.0461 |
| `qwen4b_b_natural` | B | natural | 0.8436 | 0.0471 |

- A-natural hơn 3 cell còn lại 0.011–0.015 trên 1688 (CI 95% không chứa 0).
- Quota balanced **giảm** A 0.0107; **không cải thiện** B (+0.0035, không ý nghĩa).
- Khác biệt field nhỏ hơn khác biệt sampling: B-natural (0.8436) ≈ A-balanced (0.8477).
- Seed 42 vs 123: A-natural 0.8584 → 0.8511 (−0.0072 [−0.0144, −0.0009]); B-balanced 0.8471 → 0.8479 (+0.0008, ns). Seed noise ước lượng 0.005–0.007 COMET trên 1688; cần ≥3 seed cho kết luận chắc.

### 5.5. Legacy weights phục hồi từ Kaggle

Quét toàn bộ kernel của 4 account (`nguynthanhquang` 34, `anhtamxinhdep` 22, `nadsa091` 27, `trinhnhatanh` 49); tải các adapter còn sống. Các adapter 1688 điểm cao:

| Weight | Title | Attribute | Description | Overall 1688 |
|---|---:|---:|---:|---:|
| **Qwen3-4B A-natural s42** | 0.8291 | **0.8828** | 0.8649 | **0.8584** |
| Qwen3-8B B-balanced s42 | **0.8329** | 0.8563 | **0.9076** | 0.8572 |
| Qwen3-8B A-natural s42 | 0.8288 | **0.8877** | 0.8462 | 0.8567 |
| Qwen3-4B A s2024 | 0.8139 | 0.8805 | 0.8541 | 0.8494 |
| Qwen3-4B B-balanced s123 | 0.8258 | 0.8428 | **0.9030** | 0.8479 |
| Qwen3-4B B-balanced s42 | 0.8226 | 0.8434 | 0.9040 | 0.8471 |

**Khuyến nghị `vi→zh`:** Qwen3-4B A-natural s42 là lựa chọn một-model tốt nhất cho 1688 (0.8584). Nếu ưu tiên description: Qwen3-8B B-balanced (desc 0.9076) hoặc Qwen3-4B B-balanced s123 (desc 0.9030). Các weight phục hồi chính ở `max_seq=960`; riêng dòng A s2024 được ghi nhận là run @1792 (0.8494) theo canonical manifest. Không trộn với campaign 1792.

### 5.6. OpenNMT fairness — phạm vi kết luận

OpenNMT không công bằng với LLM ở nhiều trục: ~37M tham số vs 4–8B; from-scratch vs pretrained; token-pass A 245.8M/B 188.3M vs 4.0M cho LLM (61.4×/47.1×); A 48.3 epoch, B 10 epoch; decode beam 5/max 512/replace_unk. FLOPs fine-tune OpenNMT A (5.46e16) **không lớn hơn** Qwen3-8B (1.97e17); cái lệch là pretraining và token-pass.

**Kết luận được phép:** cấu hình from-scratch 37M/4 layer/256 hidden này sụp mode collapse và không dùng được làm baseline production. **Không được kết luận:** “NMT from-scratch không thể cạnh tranh với LLM” nói chung. NLLB-600M pretrained control hơn OpenNMT A ~0.29 nhưng vẫn kém Qwen3-4B ~0.22, cho thấy vấn đề là pretraining/capacity/recipe.

---

## 6. CAMPAIGN `vi→zh` — NLLB 5 SEED VÀ QWEN 3 SEED

### 6.1. NLLB-600M — 5 seed × A-natural vs B-subsample 4.27M

Thiết lập: `facebook/nllb-200-distilled-600M` + LoRA r16/all-linear; lr 3e-5, warmup 20 + cosine, batch 2, 500 step, `max_seq=1792`, `eval_max_seq=1792`, budget 4M token, train split only (leak 0), epochs ~0.936. Seeds 7,42,123,2024,2025.

| Seed | A-natural | B-subsample | Δ (A−B) | Coverage A | Coverage B |
|---:|---:|---:|---:|---:|---:|
| 7 | 0.6139 | 0.5952 | +0.0187 | 100% | 100% |
| 42 | 0.6126 | 0.5995 | +0.0131 | 100% | 100% |
| 123 | 0.6115 | 0.6022 | +0.0094 | 100% | 100% |
| 2024 | 0.6115 | 0.6005 | +0.0110 | 100% | 100% |
| 2025 | 0.6117 | 0.5990 | +0.0128 | 100% | 100% |
| **Mean ± SD** | **0.6123 ± 0.0010** | **0.5993 ± 0.0026** | **+0.0130 ± 0.0035** | — | — |

- A thắng 5/5 seed, Δ trung bình +0.0130.
- Paired cluster bootstrap 2,000 lần, 231 dòng / 157 cluster `product_id`: Δ = **+0.0130**, 95% CI **[−0.0003, +0.0261]**, p một phía 0.0275, p hai phía 0.0550. **CI chứa 0 → chưa đủ bằng chứng A khác B sau khi cân bằng epoch.**
- Tiki QE chẩn đoán: A −1.0044 ± 0.0041; B −1.0035 ± 0.0032; Δ −0.0009 (không khác biệt).
- Macro 1688: A macro_unw 0.5541 / macro_w 0.6123; B 0.5443 / 0.5993.
- Learning curve: train loss giảm đơn điệu 100→500; dev loss giảm/plateau, không U-shape; chưa thấy overfit rõ. A train 2.2057→1.7931; B train 3.5751→3.2106 (seed mean).
- **Chi phí campaign:** droplet uptime 13.28h; on-demand $2.59/h → **$34.40** (36.2% ngân sách $95); reserved $1.91/h → $25.36; campaign window 11.34h → $29.36 on-demand; 10 job compute-time 77.11h, hệ số song song 6.8×.

### 6.2. Qwen3-4B 3 seed @1792 — số liệu và bất thường

Thiết lập: Qwen3-4B + LoRA r16/all-linear, lr 1e-4 cosine warmup 20, budget 4M token, 500 step, `max_seq=1792`, seed 42/123/2024, train split only, greedy eval.

| Run / cell | Seed | 1688 COMET-da | Tiki QE | Coverage |
|---|---:|---:|---:|---:|
| `qwen4b_a_1792` | 42 | 0.7465 | −0.5001 | 100% |
| `qwen4b_a_1792` | 123 | 0.7457 | −0.4947 | 100% |
| `qwen4b_a_1792` | 2024 | 0.7471 | −0.5012 | 100% |
| `qwen4b_b_1792` | 42 | 0.7293 | −0.5025 | 100% |
| `qwen4b_b_1792` | 123 | 0.7309 | −0.5042 | 100% |
| `qwen4b_b_1792` | 2024 | 0.7302 | −0.5026 | 100% |

- **A:** 0.7464 ± 0.0007; **B:** 0.7301 ± 0.0008; Δ(Qwen−NLLB): A **+0.1342**, B **+0.1309** (tham khảo, khác số seed, không phải paired bootstrap).
- H2H3 ablation bị dừng do thời gian/ngân sách; không có điểm, không đưa vào so sánh.

**Cảnh báo bất thường (chưa giải thích trong tài liệu):**

- 0.7464 thấp hơn legacy @960 (0.8584) tới ~0.11 COMET-da và Tiki QE âm ~−0.50, trong khi legacy Qwen4B A Tiki QE dương ~+0.057.
- Run Qwen3-4B A-natural seed 2024 @1792 riêng (adapter `tiki-m4b-a-s2024-1792`, 679.5 phút, 4.000M token) lại đạt **0.8494** (Tiki QE 0.0527, coverage 100%) — khác biệt lớn so với cell `qwen4b_a_1792` seed 2024 = 0.7471.
- Vì vậy **không dùng campaign 0.7464/0.7301 để chốt `vi→zh`**. Cần audit lại dữ liệu/adapter/code/harness của campaign trước khi dùng chính thức. Số liệu legacy 0.8584 và matrix clean 0.8584 vẫn là bằng chứng chốt weight hiện tại.

---

## 7. `zh→vi`, H1 DATA ENRICHMENT VÀ SUPER EVAL

### 7.1. Chuẩn bị dữ liệu `zh→vi`

**A_train đảo chiều:** `nllb_a_train.parquet` → `A_train_zh_vi.parquet` — **103,883 dòng**, ~4.287M token; group: 1688_attribute 66,501; 1688_title 14,540; tiki_attribute 12,486; tiki_title 10,356; pair_type: attribute 78,987, title 24,896.

**B_train đảo chiều:** `B_train_zh_vi.parquet` — **15,494 dòng**, ~4.349M token; group: 1688_description 4,792; 1688_title 4,535; tiki_title 3,315; tiki_description 2,852. **Không đưa vào Master `zh→vi`.**

**H1 sạch:**

| Bước | Dòng |
|---|---:|
| Raw | 394,662 |
| Sau drop_duplicates | 57,877 |
| Sau lọc `len ≥ 10` | 39,423 |
| Bỏ sản phẩm trùng eval | −461 (149 sản phẩm) |
| **Còn lại** | **38,962** |

- Unique products: **14,638**; unique pairs: **38,962**; token xấp xỉ: **3.860M**.
- H1 là cặp thuộc tính `name_zh: value_zh` → `name_vi: value_vi` (không phải câu mô tả dài), dù tên file có `desc`.
- H1 raw 394,662 nhưng chỉ 57,877 cặp unique (85.3% source trùng); sau lọc còn 38,962.

**Master `zh→vi`:**

| Nguồn | Dòng | Token xấp xỉ |
|---|---:|---:|
| A_train_zh_vi | 103,883 | 4.287M |
| H1_clean_zh_vi | 38,962 | 3.860M |
| **Tổng** | **142,845** | **8.148M** |

Phân bố group: `1688_attribute` 66,501; `1688_description` 38,962 (H1, bản chất attribute); `1688_title` 14,540; `tiki_attribute` 12,486; `tiki_title` 10,356. Cross-set duplicates bỏ: 0. Độ dài source median 15/p95 170/max 5,115; target median 36/p95 380/max 13,834.

### 7.2. H1 scoring — Qwen3.8-27B

- Nguồn: `H1_clean_zh_vi.parquet` (38,962 dòng).
- Mẫu: **5,000 dòng**, seed 42; chia 2 account **2,500 NTQ / 2,500 TNA**; checkpoint mỗi 500 dòng.
- Model: **Qwen3.8-27B**, `enable_thinking=False`; 2 account song song, mỗi request cách ≥2.1s; 429 sleep 10s retry.
- Kết quả: **5,000/5,000** chấm thành công, 0 lỗi; latency trung bình 1.37s; tổng 105.08 phút.
- **Tỷ lệ score ≥ 4: 37.14%** → **1,857 câu**.

| Điểm | Số câu |
|---:|---:|
| 1 | 2,239 |
| 2 | 729 |
| 3 | 175 |
| 4 | 1,084 |
| 5 | 773 |

### 7.3. Super Eval — reference Qwen3.8-27B

- Input: `eval_1688_zh_vi.parquet` — 231 dòng (Chinese source, Vietnamese reference người).
- Model: **Qwen3.8-27B**, `enable_thinking=False` qua `extra_body.chat_template_kwargs`.
- 2 worker song song (mỗi account 1 worker); ≥2.1s/request; 429 sleep 10s.
- Output: `data/cleaned/eval_1688_super_vi.parquet`; bản DeepSeek-V4.1-Flash giữ riêng `eval_1688_super_vi_deepseek.parquet` để đối chiếu.
- Kết quả: **231/231** thành công, 0 empty, `finish_reason=stop` 231/231; account NTQ 116 / TNA 115; 11.37 phút; latency mean 3.88s, p50 1.86s, p95 14.66s, max 40.74s; target chars median 149 / p95 1,309; target có dấu tiếng Việt 87.45%.

> Super Eval là reference LLM mạnh, không phải reference người. Nó dùng để đo độ bền và độ đầy đủ thông tin; metric xếp hạng chính vẫn là tập reference người.

### 7.4. Back-translate H1 và `Master_train_vi_zh_v2`

- Đầu vào: 1,857 dòng H1 `score ≥ 4` (tối đa 2,000).
- Model: **DeepSeek-V4-Flash**, prompt Việt→Trung giữ văn phong TMĐT, giữ số liệu/đơn vị.
- Thành công: **1,857/1,857** (100%); file `data/cleaned/H1_vi_zh_augmented.parquet`.
- Dedup với A: bỏ **2 dòng**, còn **1,855** dòng H1_aug.
- `Master_train_vi_zh_v2.parquet`: A 103,883 + H1_aug 1,855 = **105,738 dòng**, ~**4.370M token**; không còn cặp `(source,target)` trùng sau dedup.
- Kiểm tra hướng: H1_aug CJK ở source 0.0001 / target 0.648 → đúng `vi→zh`; A source 0.013 / target 0.580.
- **Chưa train** mô hình `vi→zh` trên Master v2 → chưa có điểm so sánh với legacy 0.8584.

### 7.5. Huấn luyện `zh→vi` — Qwen3-4B LoRA seed 42

| Thành phần | Giá trị |
|---|---|
| Base model | `Qwen/Qwen3-4B` |
| Phương pháp | LoRA `r=16`, `alpha=32`, `dropout=0.05`, `target_modules=all-linear`, causal LM |
| Dữ liệu | `data/cleaned/Master_train_zh_vi.parquet` — **142,845 dòng**, ~**8.148M token** |
| Group | 1688_attribute 66,501; 1688_description 38,962; 1688_title 14,540; tiki_attribute 12,486; tiki_title 10,356 |
| Seed | 42 |
| Steps | **1,500** |
| Max sequence | **1,536** |
| Micro-batch | **4** (batch 8 OOM trên A100 40GB) |
| Learning rate | 1e-4, cosine, warmup 20 |
| Hardware | Colab A100 **40GB** |
| Tốc độ | ~27.8 s/step (VRAM ~24.9/40 GB) |
| Checkpoint | mỗi **50 step** (`step50`…`step1500`), upload HF `ntquang0410/qwen4b-zh-vi-campaign`, private |
| Adapter final | `qwen4b_zhvi_s42/adapter_final` (30 step adapters + final được giữ; local config snapshot `adapters/qwen4b_zhvi_s42_final`) |
| Eval trong train | greedy, `eval_max_seq=1536` |

**Vận hành:** Colab giới hạn phiên A100 1 giờ (`fit=3600`), nên run được auto-resume từ checkpoint HF mới nhất; không phải OOM/lỗi code. Log auto-resume ở `auto_resume_a100.log`.

**Prompt:** system “professional Simplified Chinese-to-Vietnamese e-commerce translator”, user source, trả về bản dịch, `enable_thinking=False`.

### 7.6. Clean eval `zh→vi`

Inference cuối: `padding_side='left'`, `pad_token=eos`, regex làm sạch tiền tố, retry câu rỗng với `min_new_tokens`; greedy; `max_seq=1536`. COMET-da `Unbabel/wmt22-comet-da`.

| Tập | Dòng | COMET-da | Empty | ≥0.8 | Ref len | Hyp len |
|---|---:|---:|---:|---:|---:|---:|
| Standard (reference người) | 231 | **0.8238** | 0 | 69.70% | 293.5 | 284.0 |
| Super Eval (Qwen3.8-27B) | 231 | **0.8120** | 0 | 60.61% | 318.7 | 284.0 |

**Theo pair_type:**

| Tập | attribute | title | description |
|---|---:|---:|---:|
| Standard | 0.8241 | 0.7982 | 0.8744 |
| Super Eval | 0.8241 | 0.7639 | 0.8825 |

**So sánh hai tập:**

| Chỉ số | Standard | Super | Δ |
|---|---:|---:|---:|
| COMET-da | 0.8238 | 0.8120 | **−0.0118** |
| ≥0.8 | 69.70% | 60.61% | −9.09 điểm % |
| Reference len | 293.5 | 318.7 | +25.2 ký tự |

- Title giảm mạnh nhất **−0.0343**; attribute không đổi; description tăng **+0.0081**.
- Title là stratum yếu nhất; description mạnh nhất.
- **Bug inference cũ đã bị loại:** right-padding/tiền tố rác cho standard 0.6751 / super 0.6583, 2 câu rỗng. Clean run mới là số liệu chính thức.

---

## 8. CHẨN ĐOÁN LỖI VÀ GIỚI HẠN

### 8.1. Lỗi bề mặt (từ `MODEL_DIAGNOSTICS.md`, eval_F 1,500 dòng — chỉ để chẩn đoán)

| Model | Rỗng % | rep4 | Sót tiếng Việt | Mất số | Nhận xét |
|---|---:|---:|---:|---:|---|
| Qwen3-4B A | 1.0% (eval cũ; `qwen4b_a` đã sinh lại 0/858) | 0.042 | 1.1% | 17.0% | Ổn định, description đủ trường |
| Qwen3-4B B | 1.0% (cũ) | 0.044 | 1.1% | 16.3% | Description tốt hơn A, attribute yếu hơn |
| Qwen3-8B A/B | 1.0% (cũ) | 0.046 | 1.1–1.7% | 16.1–16.9% | Tương đương 4B ở A, nhỉnh B nhẹ |
| EcomGPT-7B A | 0.0% | 0.062 | 0.1% | 26.0% | Attribute/title khá, description zero-shot yếu |
| EcomGPT-7B B | 1.4% | 0.060 | 0.1% | 41.4% | Description sụp; 21/300 Tiki attr rỗng |
| Moses A/B | 0.0% | 0.036–0.037 | 0.9–1.0% | 12.6–12.8% | BLEU cao, ngữ nghĩa/trật tự yếu |
| OpenNMT A/B | 0.0% | 0.389–0.519 | 0.0–4.3% | 96.9–100% | Mode collapse, lặp cụm |

Nguyên nhân chính: EcomGPT B không có attribute trong train, description bị cắt + ít mẫu → học template ngắn; Moses không có ngữ cảnh toàn câu và còn sót tiếng Việt; OpenNMT under-capacity, target char-level, beam + `replace_unk`, không pretraining.

### 8.2. Giới hạn dữ liệu và đánh giá

- **1688 description chỉ còn 45 dòng** trong eval 858/1688 231 → CI rộng, kết luận stratum description phải đọc kèm n.
- **Human eval Tiki MISSING**: chưa có ground truth người cho Tiki; COMET-QE chỉ là proxy.
- **Near-dup:** `eval_F_v2` được lọc hậu hoc từ eval cũ; cần `eval_F_v3` thiết kế trước inference, tách near-dup group ngay từ đầu.
- **Seed variance:** nhiều cell matrix chỉ 1 seed; Qwen4B seed noise 0.005–0.007; bootstrap chỉ phủ eval variance.
- **Token accounting:** 4M heuristic ≠ 4M Qwen tokens; A/B exposure lệch; B description bị cắt.
- **OpenNMT/NMT fairness:** không được dùng OpenNMT để kết luận phủ định toàn paradigm; NLLB control đã làm rõ vai trò pretraining/capacity.
- **H2/H3:** chưa train/score; bị loại vì leak/lặp; H2/H3 gần như trùng nhau (86.4%/85.6% cặp), chỉ nên coi là một bộ; H2/H3 sanitized combined còn 21,468 dòng / 8,770 sản phẩm, 1.149M token nếu cần audit sau.
- **H1 ablation `zh→vi`:** Master `zh→vi` gồm A + H1 clean; **chưa có ablation A-only vs A+H1** nên không thể tách đóng góp của H1 vào 0.8238.
- **Qwen campaign @1792 bất thường:** 0.7464/0.7301 thấp hơn legacy; chưa có giải thích; cần audit adapter/data/harness.
- **`ALL_MODELS_METRICS` 0.8530:** là mean trộn 3 seed @960 + 1 seed @1792; không dùng như ước lượng thuần.
- **Chi phí:** chỉ campaign NLLB có log billing đầy đủ; các run Colab/Kaggle/AMD không có bảng chi phí hợp nhất trong repo.

---

## 9. TRIỂN KHAI AMD MI300X VÀ API

### 9.1. Môi trường hiện tại

| Thành phần | Giá trị |
|---|---|
| GPU | AMD Instinct MI300X VF — gfx942, **196,288 MB VRAM** |
| CPU / RAM | 20 vCPU Xeon 8568Y+ / 235 GiB RAM |
| ROCm | 10.2.0 |
| Container | `vllm` (host port 8000 → container vLLM 8001); container `rocm` cũ đã dừng |
| Image | `rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0` |
| vLLM | `0.32.1.dev0+g5df63a720.d20261119.rocm102` |
| Torch | `2.14.0+rocm10.2.0` |
| Base model | `/shared-docker/models/Qwen3-4B` |
| Adapter `zh-vi` | `/shared-docker/adapters/adapter_natural_seed42` (nội dung là adapter `zh→vi` `qwen4b_zhvi_s42/adapter_final`; 127 MB safetensors) |
| Endpoint | `http://165.245.128.151:8000/v1` |
| Model name | `zh-vi` |
| API key | lưu server-side tại `/shared-docker/api_key.txt`; **không commit** |
| Trạng thái | **Verify live 2026-12-29**: `/v1/models` trả HTTP 200, có model `zh-vi` |

**vLLM args chính:** `--enable-lora --lora-modules zh-vi=... --max-lora-rank 16 --max-model-len 2048 --gpu-memory-utilization 0.85 --default-chat-template-kwargs '{"enable_thinking": false}' --api-key <key> --host 0.0.0.0 --port 8001 --enforce-eager`.

### 9.2. Kiến trúc proxy

```text
Internet → http://165.245.128.151:8000/v1
  → proxy.py (port 8000): auth passthrough, bảo vệ/khôi phục tag, chunk, JSON array
  → vLLM ROCm OpenAI server (port 8001): Qwen3-4B + LoRA zh-vi
```

### 9.3. Tối ưu phía server

| Tối ưu | Chi tiết |
|---|---|
| Chunking | 3 item/request; batch lớn chia nhỏ; retry item lẻ nếu JSON lỗi |
| Song song | tối đa 8 request đồng thời (`asyncio.gather` + `Semaphore(8)`) |
| Structured output | vLLM 0.32 dùng `structured_outputs: {"json": {"type":"array","items":{"type":"string"},"minItems":k,"maxItems":k}}`; **không dùng `guided_json`** |
| Decoding | greedy / temperature 0; `repetition_penalty=1.10` để tránh lặp từ |
| Max tokens | thích ứng: `min(1536, max(256, 3*total_chars+128))` |
| Cache | LRU 20,000 entry trong bộ nhớ; key = hash(system prompt) + source item; chỉ cache khi đủ tag và khác source |
| Tag restore | sentinel `⟦T0⟧...⟦/T0⟧` / `⟦V0⟧`; khôi phục biến thể `⟧/T0⟧`, `⟹T0⟹`, `[T0]`…; `repair_tags` chèn thẻ thiếu theo vị trí; retry item nếu vẫn thiếu |
| Echo guard | phát hiện tỷ lệ Hán ≥60% hoặc output == source; retry adapter ở temperature 0.2; nếu vẫn echo → fallback base Qwen3-4B |
| Auth | Bearer API key; thiếu key → 401 |
| `/v1` alias | tránh 404 khi extension POST vào `/v1` |

**Hiệu năng đo được:**

- Single-stream: ~21–23 tok/s.
- 10 concurrent chunks: ~164 tok/s.
- Batch 30 item: ~7.7s cold (trước tối ưu ~10.2s); batch 23 item ~7.1s cold; warm cache ~0.014–0.016s.
- 13-title batch: 13/13 unique; tag batch 6 items: `<t0>...</t0>`, `<v0/>` preserved.
- VRAM ~166.6 GB / 196.3 GB (0.85 utilization).

### 9.4. Ánh xạ lỗi extension (`LOI_EXTENSION.md`)

| Mã lỗi | Nguyên nhân | Xử lý server-side |
|---|---|---|
| `TAG_MISMATCH` | Model làm mất/đổi thứ tự thẻ `<tN>`, `<vN/>` | Robust restore sentinel + `repair_tags`; retry item lẻ; nếu vẫn thiếu trả về trạng thái lỗi để extension fallback leaf |
| `UNTRANSLATED_ECHO` | Model trả nguyên chữ Hán hoặc giữ ≥60% Hán | Echo guard; retry temp 0.2; fallback base model |
| `INVALID_RESPONSE` | Output không phải JSON array đúng k phần tử, phần tử không phải string | Structured outputs JSON array đúng k; retry/chunk lại |
| `TIMEOUT` | Request >30s của extension | Giảm cold latency bằng chunk/parallel/cache; batch 30 ~7.7s |
| `HTTP 404` ở `/v1` | Extension POST nhầm base path | `/v1` alias trong proxy |
| `AUTH` | Thiếu/sai API key | Bearer auth; trả 401 rõ ràng; key không commit |
| Cache / lỗi output | — | Bản dịch lỗi hoặc echo không ghi cache |

---

## 10. CHỐT MODEL VÀ BẰNG CHỨNG

### 10.1. Quyết định cuối

| Hạng mục | Chọn | Bằng chứng chính | Không chọn |
|---|---|---|---|
| **`zh→vi` production** | Qwen3-4B + LoRA seed 42, adapter `qwen4b_zhvi_s42/adapter_final`, train trên Master 142,845 dòng | 0.8238 standard / 0.8120 Super Eval; 0 empty; đã deploy AMD; 0.8+ rate 69.70%/60.61% | Không dùng checkpoint @1792 của campaign `vi→zh`; không dùng inference cũ 0.6751/0.6583 |
| **`vi→zh` một model** | Qwen3-4B A-natural seed 42 **legacy @960** | Overall **0.8584**; title 0.8291; attr 0.8828; desc 0.8649; cao nhất bảng legacy; rẻ hơn 8B | B-balanced thấp hơn 0.011 trong single-model; 8B chỉ hơn 0.0012 và đắt hơn nhiều |
| **`vi→zh` nếu ưu tiên description** | Qwen3-8B B-balanced s42 (desc 0.9076) hoặc Qwen3-4B B-balanced s123 (desc 0.9030) | Description stratum cao nhất; đổi lại attribute/overall thấp hơn | Không dùng cho mục tiêu tổng hợp 1688 |
| **A vs B** | A-natural cho 1688 tổng hợp; B-balanced là recipe description | A-natural 0.8584 vs B-balanced 0.8471 (Qwen4B); Qwen8B A/B hòa tổng nhưng B tăng desc +0.0614, giảm attr −0.0314 | Không tuyên bố một recipe thắng tuyệt đối mọi stratum |
| **H1/H2/H3 cho `vi→zh`** | Loại | Leak product, lặp template, H1 ngược chiều; H2/H3 trùng nhau; H2H3 ablation dừng | Không trộn vào A/B; không dùng H1/H2/H3 làm kết quả |
| **H1 enrichment** | Dùng cho `zh→vi` và chuẩn bị `Master_train_vi_zh_v2` | H1 38,962 dòng trong Master `zh→vi`; 1,857/1,857 back-translate; 105,738 dòng v2 | Chưa claim cải thiện `vi→zh` vì chưa train/eval |

### 10.2. Vì sao K4B A-natural s42 là lựa chọn `vi→zh` hợp lý

1. **Điểm tổng hợp cao nhất** trong legacy weights (0.8584) và trong matrix clean (0.8584), hơn 8B B 0.0012 — nằm trong nhiễu, nhưng 4B rẻ hơn ~2× tham số, dễ phục vụ.
2. **Attribute là stratum mạnh nhất** (0.8828) và chiếm phần lớn token 1688; B-balanced mất attribute ~0.039 để đổi lấy description, không phù hợp mục tiêu tổng hợp.
3. **Đã kiểm chứng nhiều seed:** 3 seed @960 (0.8584/0.8511/0.8530; mean 0.8542 ± 0.0037), seed 7 @960 = 0.8530, seed 2024 @1792 = 0.8494; seed noise 0.005–0.007.
4. **Kiểm soát 2×2** xác nhận A-natural hơn A-balanced/B-balanced/B-natural 0.011–0.015; không có bằng chứng quota balanced giúp 1688.
5. **Không dùng 0.7464 @1792** vì bất thường chưa giải thích; không dùng 0.8530 của bảng tổng hợp làm ước lượng thuần.

### 10.3. Vì sao Qwen3-4B LoRA s42 là lựa chọn `zh→vi`

1. **Chất lượng:** 0.8238 reference người, 0.8120 Super Eval; đây là mức tốt cho model 4B LoRA 1,500 step.
2. **Ổn định inference:** 0/231 hyp rỗng sau khi sửa left padding/regex/retry; không còn tiền tố rác `system`, `</think`.
3. **Phủ dữ liệu:** train trên cả title, attribute, description từ A + H1; không bị thiếu stratum như A/B `vi→zh`.
4. **Triển khai được:** AMD MI300X vLLM 0.85 utilization, ~21–23 tok/s single-stream, ~164 tok/s 10 concurrent, phù hợp extension.
5. **Điểm yếu đã biết:** title 0.7982/0.7639; Super Eval khắt khe hơn 0.0118; cần cải thiện title và độ đầy đủ nếu có vòng sau.

### 10.4. Việc cần làm trước khi tuyên bố thêm

- Audit campaign Qwen3-4B @1792 để giải thích 0.7464/0.7301 vs 0.8494/0.8584.
- Chạy human eval Tiki (120 item, ≥2 rater, α ≥0.6).
- Ablation `zh→vi`: A-only vs A+H1 để tách đóng góp H1.
- Train/eval `Master_train_vi_zh_v2` nếu muốn dùng H1 high-score cho `vi→zh`.
- Thiết kế `eval_F_v3` trước inference, tách near-dup group từ split.
- Nếu cần cải thiện title `zh→vi`: thử `max_seq` lớn hơn, batch lớn hơn trên A100 80GB, hoặc bổ sung dữ liệu title; giữ nguyên protocol eval.

---

## 11. TÁI LẬP NHANH VÀ ARTIFACT

### 11.1. Lệnh tiêu biểu

```bash
# CADO + CADO-VI (T1–T4) và bitext preprocess
python run_pipeline.py cado
python run_pipeline.py bitext --preprocess-only

# Khảo sát weight A/B / train Qwen (ví dụ A natural, quota)
python tools/train_weight_quota_gpu.py \
  --dataset A --data-root /path/to/tiki-matrix-data --out runs/qwen4b_a_s42 \
  --model /path/Qwen3-4B --seed 42 --tokens 4000000 --steps 500 \
  --configs natural --micro-batch 4 --max-seq 960 --save-every 50

# Chuẩn bị dữ liệu zh→vi (A/B đảo chiều + H1 + Master)
python tools/prepare_zh_vi_data.py

# Chấm H1 và back-translate H1 (Qwen3.8-27B / DeepSeek-V4-Flash)
python tools/api_score_h1.py
python tools/api_backtranslate_h1.py

# Eval zh→vi clean (A100/AMD, cần COMET-da)
python tools/eval_zh_vi_clean.py \
  --model /path/Qwen3-4B --adapter /path/adapter_final \
  --eval-standard data/cleaned/eval_1688_zh_vi.parquet \
  --eval-super data/cleaned/eval_1688_super_vi.parquet

# Tổng hợp campaign NLLB/Qwen
python tools/aggregate_canonical.py
python tools/compare_qwen_nllb.py
python tools/master_report.py
```

### 11.2. Artifact chính

| Nhóm | File |
|---|---|
| 1688 sạch | `data/raw/bilingual_zh_vi.parquet`; `data/cleaned/bilingual_zh_vi_cado.parquet`; `data/cleaned/bitext_scored.parquet` |
| Tiki | `data/cleaned/tiki_vi_cado.parquet`; `data/cleaned/bt_tiki/`; `data/cleaned/bt_tiki_desc/` |
| A/B | `data/cleaned/processed_A/units.parquet`; `processed_B/units.parquet`; `data/cleaned/weight_splits_v2/` |
| Eval | `data/cleaned/eval_paired_858.parquet`; `eval_F_v2_common.parquet`; `eval_F_v2_meta.json` |
| `zh→vi` | `data/cleaned/A_train_zh_vi.parquet`; `B_train_zh_vi.parquet`; `H1_clean_zh_vi.parquet`; `Master_train_zh_vi.parquet` |
| H1 eval | `data/cleaned/H1_score_sample_5000.parquet`; `H1_scored_5000.parquet`; `eval_1688_super_vi.parquet` |
| `vi→zh` v2 | `data/cleaned/H1_vi_zh_augmented.parquet`; `Master_train_vi_zh_v2.parquet`; `reports/H1_BACKTRANSLATE_REPORT.json` |
| Adapter | `adapters/qwen4b_zhvi_s42_hf/qwen4b_zhvi_s42/adapter_final`; 30 step checkpoints; HF `ntquang0410/qwen4b-zh-vi-campaign` (private) |
| Báo cáo nền | `reports/FINAL_SCIENTIFIC_REPORT.md`; `MASTER_REPORT.md`; `MASTER_REPORT_V2.md`; `MATRIX_5X2_EVAL_F_V2.md`; `LEGACY_WEIGHTS.md`; `LEGACY_CANONICAL_EVAL.md`; `QWEN_CAMPAIGN_SCORES.md`; `NLLB_5SEED_RESULTS.md`; `H1_SCORE_REPORT.md`; `API_SUPER_EVAL.md`; `zhvi_eval_clean/SCORE_REPORT_CLEAN.md` |
| Triển khai | `deploy/amd/` (fallback Transformers); `deploy/amd_vllm/` (vLLM ROCm + proxy); `deploy/vllm/` (A100/Colab bundle); live `/shared-docker/proxy.py` |
| GitHub | `https://github.com/ntquang-0410/eda_ecom` — push gần nhất trước báo cáo: `ee77cbf` |

### 11.3. Nguồn số liệu đối chiếu nhanh

| Kết luận | Nguồn |
|---|---|
| `zh→vi` 0.8238 / 0.8120 | `reports/zhvi_eval_clean/score_report_clean.json`; `SCORE_REPORT_CLEAN.md` |
| H1 37.14% / 1,857 | `reports/H1_SCORE_REPORT.json`; `H1_BACKTRANSLATE_REPORT.json` |
| Super Eval 231/231 | `reports/API_SUPER_EVAL.md`; `api_super_eval_errors.json` |
| NLLB 5 seed | `reports/nllb_5seed_metrics.json`; `nllb_5seed_bootstrap.json`; `FINAL_SCIENTIFIC_REPORT.md` |
| Legacy weights 0.8584 | `reports/LEGACY_WEIGHTS.md`; `.artifacts/canonical/qwen4b_a/seed42.parquet` |
| Qwen @1792 0.7464 | `reports/QWEN_CAMPAIGN_SCORES.md`; `.artifacts/canonical/qwen4b_a_1792/` |
| Matrix clean | `reports/MATRIX_5X2_EVAL_F_V2.md`; `ALL_MODELS_METRICS.md` |
| Leakage / eval 858 | `reports/LEAKAGE_AUDIT.md`; `data/cleaned/eval_F_v2_meta.json`; `AUDIT_858.md` |
| Quantity | `reports/QUANTITY_NORMALIZATION.md`; `data/cleaned/quantity_audit.json` |
| Deployment | `deploy/amd_vllm/README.md`; `state.json`; endpoint `/v1/models` |

---

## 12. KẾT LUẬN

- **Sản phẩm `zh→vi`:** Qwen3-4B LoRA seed 42 đã đạt **0.8238** reference người và **0.8120** Super Eval, 0 câu rỗng, đã triển khai API ổn định trên AMD MI300X.
- **`vi→zh`:** Qwen3-4B A-natural seed 42 legacy @960 (**0.8584**) là lựa chọn tốt nhất hiện có; B-balanced là lựa chọn chuyên description; 8B không đủ lợi thế để thay thế 4B cho một model tổng hợp.
- **Dữ liệu:** A/B là nền khoa học hợp lệ; H1 đóng vai trò enrichment `zh→vi` và nguồn tạo `Master_train_vi_zh_v2`; H2/H3 bị loại khỏi so sánh.
- **Trước khi mở rộng:** cần audit bất thường Qwen @1792, bổ sung human eval Tiki và ablation H1 `zh→vi`; không dùng các con số chưa được kiểm chứng để ghi đè mốc 0.8238/0.8120 và 0.8584.
