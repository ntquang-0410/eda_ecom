# API Super Eval Set — 1688 zh→vi

- Script: `tools/api_super_eval.py`
- Model: **Qwen3.8-27B** (AMD OpenAI-compatible API)
- `enable_thinking=False` qua `extra_body.chat_template_kwargs`
- Input: `data/cleaned/eval_1688_zh_vi.parquet` (231 dòng)
- Output: **`data/cleaned/eval_1688_super_vi.parquet`** (120 KB)

## Kết quả

| Chỉ số | Giá trị |
|---|---:|
| Tổng dòng | 231 |
| Thành công | **231 (100%)** |
| Empty | **0** |
| `finish_reason=stop` | **231/231** |
| Account NTQ | 116 dòng |
| Account TNA | 115 dòng |
| Thời gian chạy | **11,37 phút** |
| Latency trung bình | 3,88 s |
| Latency p50 / p95 | 1,86 s / 14,66 s |
| Latency max | 40,74 s |
| Target chars median / p95 | 149 / 1.309 |
| Target có dấu tiếng Việt | 87,45% |

## Rate limit

- 2 worker song song, mỗi account 1 worker.
- Mỗi request cách nhau **≥ 2,1 s** (dưới 30 RPM/key).
- 429 → sleep 10 s + retry (không có lỗi trong lần chạy này).

## Ghi chú

- Qwen3.8-27B mặc định dùng reasoning; nếu không tắt `enable_thinking`,
  `content` rỗng và toàn bộ token bị dùng cho reasoning. Đã fix bằng
  `extra_body={"chat_template_kwargs":{"enable_thinking":False}}`.
- Bản dịch tham khảo bằng DeepSeek-V4.1-Flash được giữ riêng tại
  `data/cleaned/eval_1688_super_vi_deepseek.parquet` để đối chiếu.
- `source` = tiếng Trung, `target` = bản dịch Qwen 27B, `reference` = bản người.
