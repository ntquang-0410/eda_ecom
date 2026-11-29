# Fix SSH `colab_a100` + cơ chế checkpoint/keepalive

## 1. Nguyên nhân không SSH được

`ssh colab_a100` dùng ProxyCommand `~/.local/bin/colab-ssh colab_a100 --gpu A100`. Trong script:

```bash
active=$(colab usage | sed -n 's/.*Active assignments:[[:space:]]*\([0-9]*\).*/\1/p')
if [ "$active" -gt 0 ]; then
  echo "colab-ssh: đang có ${active} assignment khác nên KHÔNG tạo thêm '$name'." >&2
  exit 1
fi
```

- `colab usage` trả **Active assignments: 1** (phiên CPU điều phối `m-s-usc1c0-3hqhb7ui1z4g0`).
- Vì > 0, helper **từ chối tự tạo** `colab_a100` → SSH đóng kết nối.
- **Không phải** lỗi auth, token, mạng hay GPU quota. Đây là thiết kế "chỉ auto-create khi rảnh".

## 2. Cách sửa

Tạo tường minh (không qua proxy), rồi SSH sẽ attach vào assignment có sẵn:

```bash
colab new -s colab_a100 --gpu A100    # retry khi 503 capacity
colab sessions                        # thấy [colab_a100]
ssh colab_a100                        # lúc này colab-ssh thấy session -> exec colab ssh
```

- `503 Service Unavailable` ở bước `colab new` là **hết capacity A100**, khác lỗi SSH; cần retry 3–15 phút/lần.
- Không cần `colab stop` phiên CPU (Colab cho 2 assignment; A100 sẽ thay chỗ T4 nếu có).

## 3. Checkpoint + keepalive (đã thêm)

- Trainer chạy `--save-every 25` và `--upload-script`: mỗi 25 step đẩy adapter lên
  `trinhnhatanh/qwen4b-b-s42-1792-ckpt` (dataset version), resume bằng `--init-adapter ... --start-step N`.
- `a100_keepalive.sh`: mỗi **1 giờ** ping `torch.cuda` + ghi `heartbeat` + log `nvidia-smi`/step cuối
  → chống idle disconnect và có dấu hiệu sống.
- Khi bị thu hồi: chạy lại `a100_run_4b_b_s42.sh` với `--init-adapter` trỏ dataset checkpoint.

## 3b. Lỗi 403 khi bootstrap (đã sửa)

Lần chạy đầu dùng token `trinhnhatanh` nhưng tải `nguynthanhquang/tiki-matrix-data` (private) → **403**.
Đã sửa `a100_bootstrap_data.sh` thử `trinhnhatanh/tiki-matrix-data` trước (đã upload cho acc04),
fallback acc01. Sau đó job chạy bình thường (leak-check 0, GPU 100%).

## 4. Job giao cho A100

| Thứ tự | Job | Ước tính A100 |
|---|---|---:|
| 1 | Qwen3-4B B-balanced seed 42 @1792 | ~6 h (train ~5 h + infer ~1 h) |
| 2 | Qwen3-4B A-natural seed 123 @1792 (nếu session còn) | ~6 h |

Chạy **song song** với Kaggle Phase A (NLLB + 4B ctrl 0,5M) — không tiêu quota Kaggle.
