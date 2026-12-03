# Legacy weights — phục hồi từ Kaggle (04 account)

Quét **toàn bộ kernel** của 4 account: `nguynthanhquang` (34), `anhtamxinhdep` (22), `nadsa091` (27), `trinhnhatanh` (49). Các output có `adapter_model.safetensors` đã được liệt kê và tải về.

## 1. Kết quả phục hồi

| Account | Kernel | Adapter | Model / config | Trạng thái |
|---|---|---|---|---|
| nguynthanhquang | `tiki-matrix-m8b-b` | `adapter_balanced_seed42` | Qwen3-8B B-balanced | ✅ đã tải |
| nguynthanhquang | `tiki-matrix-m8b-a` | `adapter_natural_seed42` | Qwen3-8B A-natural | ✅ đã tải |
| nguynthanhquang | `tiki-matrix-m4b-a` | `adapter_natural_seed42` | Qwen3-4B A-natural s42 | ✅ đã tải |
| nguynthanhquang | `tiki-weight-final-s123` | `adapter_final_seed123` | Qwen3-4B final s123 | ✅ đã tải |
| anhtamxinhdep | `tiki-m4b-a-s2024-1792` | `adapter_natural_seed2024` | Qwen3-4B A s2024 | ✅ đã tải |
| anhtamxinhdep | `tiki-m4b-b-s123` | `adapter_balanced_seed123` | Qwen3-4B B s123 | ✅ đã tải |
| anhtamxinhdep | `tiki-weight-final-4m` / `tiki-weight-final` | `adapter_final_seed42` | Qwen3-4B final s42 | ✅ đã tải |
| anhtamxinhdep | `tiki-weight-seed123-a` | natural / attr_heavy | Qwen3-4B A s123 | ✅ đã tải |
| anhtamxinhdep | `tiki-weight-seed123-b` | balanced / natural / title_heavy | Qwen3-4B B s123 | ✅ đã tải |
| nadsa091 | `tiki-m4b-a-s42-1792` | final + ckpt | Qwen3-4B A s42 | ✅ đã tải |
| nadsa091 | `tiki-m4b-abal` | `adapter_balanced_seed42` | Qwen3-4B A-balanced s42 | ✅ đã tải |
| nadsa091 | `tiki-m4b-bnat` | `adapter_natural_seed42` | Qwen3-4B B-natural s42 | ✅ đã tải |
| nadsa091 | `tiki-weight-ab-a` | 5 config seed42 | Qwen3-4B A survey | ✅ đã tải |
| nadsa091 | `tiki-weight-ab-b` | 5 config seed42 | Qwen3-4B B survey | ✅ đã tải |
| trinhnhatanh | `ft-qwen3-4b-mo-hinh` | full model 3 shards | Qwen3-4B cũ (Nov 4) | ⚠️ project cũ, chưa eval |
| trinhnhatanh | `ft-qwen3-4b-cuoi-luu` | adapter | Qwen3-4B cũ (Nov 7) | ⚠️ project cũ, chưa eval |

**Không tìm thấy output adapter:**
- `tiki-matrix-qwen4b-a-s7`, `tiki-matrix-qwen4b-b-s7` (output rỗng).
- `tiki-m4b-a-s123` (output rỗng), `tiki-m4b-a-s7-retry2` (rỗng), `tiki-m4b-b-s7-infer` (không có adapter).
- `tiki-weight-gpu-stage-a` (rỗng).
- Account 4: `vi-to-zh-qwen3` không có file output.

## 2. Điểm 1688 của các weight phục hồi

| Weight | Title | Attribute | Description | Overall 1688 |
|---|---:|---:|---:|---:|
| **Qwen3-4B A-natural s42** | 0.8291 | **0.8828** | 0.8649 | **0.8584** |
| Qwen3-8B B-balanced s42 | **0.8329** | 0.8563 | **0.9076** | 0.8572 |
| Qwen3-8B A-natural s42 | 0.8288 | **0.8877** | 0.8462 | 0.8567 |
| Qwen3-4B A s2024 | 0.8139 | 0.8805 | 0.8541 | 0.8494 |
| Qwen3-4B B-balanced s123 | 0.8258 | 0.8428 | **0.9030** | 0.8479 |
| Qwen3-4B B-balanced s42 | 0.8226 | 0.8434 | 0.9040 | 0.8471 |

> Điểm legacy ở `max_seq=960`; dùng để chọn weight, không trộn với bảng 1792.

## 3. Khuyến nghị cho 1688

- **Một bộ 4B tốt nhất cho 1688:** **Qwen3-4B A-natural s42** — overall 0.8584, attribute 0.8828, title 0.8291.
- **Nếu ưu tiên description:** Qwen3-4B B-balanced s123 (desc 0.9030) hoặc Qwen3-8B B-balanced (0.9076).
- **Nếu 8B và chất lượng tuyệt đối:** Qwen3-8B B-balanced (0.8572; desc 0.9076, title 0.8329).
- **Tránh:** account 4 old weights chưa đánh giá; adapter 1792 mới có description collapse.

## 4. Đã upload lên HF

Repo `ntquang0410/qwen4b-tiki-campaign-1792`:

```text
legacy/qwen4b_a_natural_s42/       # 0.8584 — khuyên dùng cho 1688
legacy/qwen4b_b_balanced_s123/     # desc 0.9030
legacy/qwen8b_b_balanced_s42/      # 0.8572, desc 0.9076
legacy/qwen8b_a_natural_s42/       # attr 0.8877
```

Base tương ứng: `Qwen/Qwen3-4B` hoặc `Qwen/Qwen3-8B` (Apache-2.0). Adapter config ghi path Kaggle cũ; khi load chỉ cần thay base model.
