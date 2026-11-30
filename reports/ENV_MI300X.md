# Môi trường MI300X — campaign NLLB 10 run (1792)

Cập nhật: 2026-11-30 (UTC)

## Phần cứng / driver

| Thành phần | Giá trị |
|---|---|
| GPU | AMD Instinct MI300X (VF SR-IOV), gfx942:sramecc+:xnack- |
| VRAM khả dụng | 196.288 MB (205,8 GB theo torch) |
| ROCm | 7.0.51831 (`torch.version.hip`) |
| SMI | `amd-smi` (rocm-smi deprecated từ ROCm 10.1) |
| Cảnh báo vô hại | `/opt/amdgpu/share/libdrm/amdgpu.ids: No such file or directory` |

## Python / thư viện

| Gói | Phiên bản | Ghi chú |
|---|---|---|
| torch | **2.10.0+rocm7.0** | cài từ `https://download.pytorch.org/whl/rocm7.0`; index `rocm10.2` trả 403 |
| transformers | 5.24.1 | |
| peft | 0.22.0 | LoRA r16/all-linear |
| unbabel-comet | **2.2.7** | cài `--no-deps` để không kéo torch CUDA |
| pytorch-lightning | 2.6.6 | |
| torchmetrics | 1.9.0 | |
| pandas / numpy | 3.1.2 / 2.5.5 | |
| bitsandbytes | **không cài** | đúng yêu cầu |

### Cài đặt (tóm tắt)

```bash
export PIP_BREAK_SYSTEM_PACKAGES=1
python3 -m pip install --ignore-installed torch==2.10.0+rocm7.0 \
  --index-url https://download.pytorch.org/whl/rocm7.0
# cài các gói còn lại TRƯỚC, rồi cài lại torch ROCm SAU CÙNG
python3 -m pip install --no-deps unbabel-comet entmax scipy cloudpickle \
  pytorch-lightning torchmetrics jsonargparse sacremoses tabulate lightning-utilities
```

> Nếu cài `accelerate`/`peft` sau torch, pip có thể kéo `torch 2.15.0+cu132` từ PyPI
> → `torch.version.hip = None`, `cuda.is_available() = False`. Luôn kiểm tra lại
> `torch.version.hip` sau khi cài.

## Patch COMET cho transformers 5

COMET 2.2.7 giả định `self.model(...)` trả tuple 3 phần tử (transformers 4.x).
Transformers 5 trả `ModelOutput`/tuple 2 phần tử → lỗi
`ValueError: not enough values to unpack (expected 3, got 2)`.

Đã patch trực tiếp (có backup `.py.orig`) trong:

- `/usr/local/lib/python3.12/dist-packages/comet/encoders/xlmr.py`
- `/usr/local/lib/python3.12/dist-packages/comet/encoders/bert.py`

Cách patch: đọc `last_hidden_state` / `hidden_states` từ `ModelOutput` nếu không phải tuple 3.
Đã test load + chấm 1 câu trên CPU cho cả `wmt22-comet-da` và `wmt20-comet-qe-da` — OK.

`tools/score_canonical.py` cũng được thêm fallback: thử `gpus=1`, nếu ROCm/VRAM lỗi thì
chấm `gpus=0` (CPU).

## Script vận hành

| Script | Việc |
|---|---|
| `tools/train_nllb.py` | trainer NLLB LoRA; đã thêm `--eval-max-seq` (mặc định 1792), `--hub-repo`, manifest + md5, loss logging |
| `tools/infer_nllb_adapter.py` | inference dự phòng từ `adapter_final` |
| `wait_and_score.sh` | đợi 10 job xong → infer nếu thiếu hyp → chấm canonical → push HF |
| `tools/check_loss_curve.py` | đo loss trên checkpoint (sau train) để kiểm tra loss có giảm |
| `tools/analyze_dataset_quality.py` | đo độ dài/đa dạng/lặp của A/B/H1/H2/H3 |
| `tools/evaluate_datasets_unified.py` | so sánh unified các bộ dữ liệu |

## Trạng thái campaign

- 10 job (5 seed × A/B) chạy song song, `--max-seq 1792 --eval-max-seq 1792`,
  train split only (leak = 0), budget 4M token (~0,936 epoch).
- Backup HF: repo private `ntquang0410/nllb-tiki-campaign-1792`, push mỗi 100 step
  (`<run>/stepN/`) + `adapter_final` cuối run; `wait_and_score.sh` push thêm
  `scores/`, `hyps/`, báo cáo tổng hợp.
