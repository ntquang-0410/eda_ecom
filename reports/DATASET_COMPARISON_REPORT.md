# So sánh bộ dữ liệu — unified

Eval tham chiếu: `eval_F_v2` (858 dòng, 641 sản phẩm).

| Bộ | Hướng | Dòng | Sản phẩm | Domain | Token (src/tgt) | Ký tự src (med/p95) | Ký tự tgt (med/p95) | Rỗng | Trùng source | CJK src/tgt | Việt src/tgt | Trùng product với eval |
|---|---|---:|---:|---|---:|---|---|---:|---:|---:|---:|---:|
| A_train (vi->zh, title+attribute) | vi->zh | 103.883 | 24.933 | 1688:81041, tiki:22842 | — | 35/349 | 15/141 | 0 | 3431 | 0.02/0.85 | 0.79/0.00 | 0 |
| B_train_sub (vi->zh, 4.27M) | vi->zh | 15.494 | 12.954 | 1688:9327, tiki:6167 | — | 177/2071 | 74/755 | 0 | 13 | 0.00/1.00 | 1.00/0.02 | 0 |
| H1_1688_desc (zh->vi) | zh->vi | 394.662 | 16.342 | shoes:85443, mother_baby:61509, home:55253 | — | 9/36 | 29/78 | 0 | 336785 | 1.00/0.01 | 0.00/1.00 | 157 |
| H2_tiki_desc (vi->zh) | vi->zh | 87.056 | 13.187 | food:16100, home:15837, electronics:15198 | — | 29/76 | 10/38 | 0 | 67602 | 0.00/1.00 | 0.97/0.01 | 483 |
| H3_tiki_desc_ctx (vi->zh) | vi->zh | 87.112 | 13.187 | food:16110, home:15854, electronics:15201 | — | 29/76 | 10/38 | 0 | 67605 | 0.00/1.00 | 0.97/0.01 | 483 |

## Trùng lặp product_id giữa các bộ

- A_train (vi->zh, title+attribute) ∩ B_train_sub (vi->zh, 4.27M): **12929** sản phẩm
- A_train (vi->zh, title+attribute) ∩ H1_1688_desc (zh->vi): **14534** sản phẩm
- A_train (vi->zh, title+attribute) ∩ H2_tiki_desc (vi->zh): **10383** sản phẩm
- A_train (vi->zh, title+attribute) ∩ H3_tiki_desc_ctx (vi->zh): **10383** sản phẩm
- B_train_sub (vi->zh, 4.27M) ∩ H1_1688_desc (zh->vi): **7747** sản phẩm
- B_train_sub (vi->zh, 4.27M) ∩ H2_tiki_desc (vi->zh): **5196** sản phẩm
- B_train_sub (vi->zh, 4.27M) ∩ H3_tiki_desc_ctx (vi->zh): **5196** sản phẩm
- H1_1688_desc (zh->vi) ∩ H2_tiki_desc (vi->zh): **0** sản phẩm
- H1_1688_desc (zh->vi) ∩ H3_tiki_desc_ctx (vi->zh): **0** sản phẩm
- H2_tiki_desc (vi->zh) ∩ H3_tiki_desc_ctx (vi->zh): **13187** sản phẩm

## Leak check (eval_F_v2 product_id trong units gốc)

- A_all: 2469 dòng khớp, split = {'test': 2469}, **trong train = 0**
- B_all: 1237 dòng khớp, split = {'test': 1237}, **trong train = 0**

→ Eval products chỉ nằm ở **test split**; train phải lọc `split == 'train'` (đã áp dụng cho A_train/B_train_sub).


## Đọc kết quả

- H1/H2/H3 là **cặp thuộc tính** (name:value), không phải câu; độ dài ngắn, nhiều boilerplate.
- A gồm title + attribute; B-subsample gồm title + description (câu dài) — không so trực tiếp độ dài.
- Trùng `product_id` với eval = 0 là điều kiện leak-check; nếu >0 phải loại trước khi train.
- H1 là zh→vi (ngược chiều với A/B); chỉ dùng làm dữ liệu bổ trợ/đánh giá chéo, không trộn trực tiếp.

---

## Đánh giá và Khuyến nghị

### Cách đo (tái lập)

- Token hoá: regex `[A-Za-zÀ-ỹ0-9]+|[\u4e00-\u9fff]` (mỗi chữ Hán = 1 token), chữ thường.
- `distinct-n` = số n-gram unique / tổng n-gram trên **nguồn** → đo mức lặp toàn corpus.
- `within_row_rep_3` = trung bình `1 − unique_trigram / tổng_trigram` trong từng dòng (dòng ≥ 4 token) → đo lặp cục bộ trong câu.
- `dup_source_ratio` = `1 − unique(source)/rows`.
- Script: `tools/analyze_dataset_quality.py`; số liệu thô: `reports/dataset_quality.json`.
- A/B được đo trên **train split** (đã loại sản phẩm eval), nên không có leak.

### 1. Vì sao H1 (394.662 dòng) là zh→vi, và có dùng làm augmentation được không?

**Vì sao ngược chiều.** 1688 là sàn TMĐT Trung Quốc; dữ liệu crawl gốc là tiếng Trung, bản tiếng Việt được dịch/căn chỉnh sau đó. Vì vậy cặp tự nhiên là **zh→vi**, ngược với A/B của nhóm (vi→zh). Đây là lý do dữ liệu, không phải lựa chọn thiết kế.

**Ý nghĩa.** Về kỹ thuật, cặp song ngữ có thể hoán đổi source/target để tạo vi→zh, nhưng:
- phía tiếng Việt là **bản dịch** (translationese), không phải câu tiếng Việt tự nhiên;
- đơn vị là **cặp thuộc tính `name: value`**, không phải câu mô tả (median 6 token, 9 ký tự nguồn);
- 394.662 dòng nhưng chỉ **57.877 cặp unique** (85,3% trùng lặp; 1,32M token nguồn unique so với 7,41M token thô).

**Dùng được cho:**
1. **Huấn luyện đa chiều / bidirectional** với language tag (`zho_Hans`/`vie_Latn`) — tận dụng tín hiệu từ vựng hai chiều;
2. **Back-translation / augmentation**: hoán đổi hoặc sinh thêm cặp vi→zh tổng hợp, rồi lọc chất lượng;
3. **Đánh giá chéo chiều ngược** (kiểm tra model có hiểu thuộc tính 1688 hay không).

**Không nên** trộn trực tiếp vào A/B vì khác chiều, khác đơn vị (thuộc tính vs câu) và phía Việt là translationese — sẽ làm nhiễu so sánh A/B. Nếu dùng, phải **dedup trước**, giới hạn **≤10–20% token** và báo cáo ablation riêng. Lưu ý 3.672 dòng (157 sản phẩm) trùng `eval_F_v2` → phải lọc; sau lọc còn **390.990 dòng / 57.260 cặp unique**.

### 2. H2/H3 trùng 483 sản phẩm eval: có phải loại bỏ? Còn bao nhiêu dòng?

**Có, phải loại ở mức `product_id`, không chỉ lọc source trùng khớp.** `eval_F_v2` có 641 sản phẩm; 483 sản phẩm xuất hiện trong H2/H3. Nếu chỉ lọc các dòng có source trùng đúng câu eval, các **thuộc tính khác của cùng sản phẩm** vẫn nằm lại → leak theo sản phẩm.

| Bộ | Dòng gốc | Dòng bị loại (product trùng eval) | % | Dòng còn lại | Cặp unique còn lại | Token nguồn unique còn lại |
|---|---:|---:|---:|---:|---:|---:|
| H2_tiki_desc | 87.056 | 3.415 | 3,92% | **83.641** | 18.751 | ~267.500 |
| H3_tiki_desc_ctx | 87.112 | 3.419 | 3,92% | **83.693** | 18.936 | ~268.900 |
| H1_1688_desc | 394.662 | 3.672 | 0,93% | 390.990 | 57.260 | ~1.310.000 |

**H2 và H3 gần như là một bộ.** 16.816 cặp chung; **86,4%** cặp H2 nằm trong H3 và **85,6%** ngược lại. Không nên coi H2/H3 là hai bộ độc lập để cộng dồn; hãy chọn một (H3 có thêm cột ngữ cảnh/nguồn bản dịch) hoặc merge rồi dedup. Sau lọc + dedup, H2/H3 chỉ còn **~18,8k cặp unique** — nhỏ hơn rất nhiều so với con số 87k dòng.

### 3. Đa dạng từ vựng, độ dài và mức lặp: A/B thật vs H1/H2/H3

| Bộ | Dòng | Token | Token/dòng (median) | Ký tự nguồn (median) | Vocab | TTR | distinct-2 | distinct-3 | Lặp trigram trong dòng | % dòng có trigram lặp | Source trùng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_train | 103.883 | 4,34M | 7 | 35 | 49.720 | 0,0114 | 0,186 | **0,392** | 0,046 | 13,9% | 3,3% |
| B_train_sub | 15.494 | 4,49M | 39 | 177 | 37.182 | 0,0083 | 0,167 | **0,356** | **0,043** | **51,0%** | **0,08%** |
| H1_1688_desc | 394.662 | 7,41M | 6 | 9 | 31.170 | 0,0042 | 0,050 | 0,117 | 0,009 | 2,5% | **85,3%** |
| H2_tiki_desc | 87.056 | 1,49M | 6 | 29 | 16.862 | 0,0113 | 0,136 | 0,251 | 0,003 | 2,2% | 77,6% |
| H3_tiki_desc_ctx | 87.112 | 1,50M | 6 | 29 | 16.959 | 0,0113 | 0,137 | 0,252 | 0,003 | 2,2% | 77,6% |

**Độ dài.** A ngắn (7 token, 35 ký tự), B dài (39 token, 177 ký tự). H1/H2/H3 rất ngắn (6 token; H1 chỉ 9 ký tự) vì là cặp thuộc tính, **không phải mô tả đầy đủ** dù tên file có chữ `descriptions`.

**Đa dạng từ vựng.** Vocab tuyệt đối: A (49,7k) > B (37,2k) > H1 (31,2k) > H3 (17,0k) ≈ H2 (16,9k). TTR phụ thuộc mạnh vào kích thước corpus nên không so trực tiếp; dùng **distinct-3**: A 0,392 > B 0,356 > H3 0,252 ≈ H2 0,251 > H1 0,117. Như vậy **dữ liệu thật A/B đa dạng hơn rõ rệt**; H1 lặp nặng nhất, H2/H3 ở giữa.

**Mức lặp — phải tách hai định nghĩa:**
- **Lặp toàn corpus (template/dư thừa):** H1 nặng nhất (85,3% source trùng; trigram phổ biến nhất `是 否 跨` từ cụm “是否跨境”), H2/H3 cũng cao (77,6% source trùng; `xuất xứ made` chiếm ~2,3% trigram), trong khi A chỉ 3,3% và B 0,08%.
- **Lặp cục bộ trong dòng (degeneration):** B cao nhất (0,043; **51,0%** dòng có trigram lặp) vì mô tả dài lặp tên sản phẩm/thông số; A 0,046 (13,9% dòng); H1/H2/H3 thấp (0,003–0,009) vì cặp thuộc tính quá ngắn.

**Kết luận.** Nếu hỏi “bộ nào lặp nhiều hơn”:
- theo **dư thừa mẫu toàn corpus**: **H1 > H2/H3 ≫ A/B**;
- theo **lặp cục bộ trong câu**: **B > A > H1/H2/H3**.

Vì vậy H1/H2/H3 **không thể thay thế** A/B cho bài toán sinh mô tả: chúng là dữ liệu thuộc tính dạng template, thông tin hiệu dụng sau dedup thấp (H1 57,9k cặp; H2 19,5k; H3 19,7k). A/B vẫn là nguồn chính; H chỉ nên là bổ trợ có kiểm soát.

### 4. Khuyến nghị hành động

| Hạng mục | Khuyến nghị |
|---|---|
| Train chính | Giữ `A_train` + `B_train_sub` (đã lọc `split == train`, leak = 0) |
| H2/H3 | Lọc theo `product_id` eval (bỏ 3.415/3.419 dòng), dedup cặp; **chọn một bộ** (H3) hoặc merge + dedup; nếu thêm, giới hạn ≤10–20% token và chạy ablation có/không |
| H1 | Chỉ dùng auxiliary/bidirectional/back-translation; dedup (còn 57,3k cặp), ≤10% token; không trộn trực tiếp vào run so sánh A/B |
| Đánh giá | Giữ nguyên `eval_F_v2` 858 dòng; báo cáo riêng ablation để tách đóng góp của H |
| Chống lặp | Dedup `(source, target)`, lọc boilerplate (`xuất xứ made`, `是否跨境`), theo dõi `distinct-3` và `within_row_rep_3` khi sinh |

*Số liệu trong mục này sinh bởi `tools/analyze_dataset_quality.py`; bảng gốc ở `reports/dataset_quality.json`.*
