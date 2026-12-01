# Chi phí GPU — campaign NLLB 10 run

- Sinh lúc: 2026-12-01 05:14 UTC
- Droplet boot: 2026-11-30 16:06 UTC
- Campaign bắt đầu (log đầu): 2026-11-30 18:02 UTC
- Ngân sách: **$95**

## 1. Thời gian

| Chỉ số | Giá trị |
|---|---:|
| Droplet uptime (billing) | **13.14 h** |
| Campaign window (log → nay) | **11.20 h** |
| Tổng compute-time 10 job (train+eval) | 77.11 h |
| Run đã có `run_seed.json` | 10/10 |
| Hệ số song song trung bình | 6.88× |

## 2. Chi phí

| Cách tính | On-demand $2.59/h | Reserved $1.91/h |
|---|---:|---:|
| Theo droplet uptime | **$34.05** (**35.8%** ngân sách) | $25.11 (26.4%) |
| Theo campaign window | $29.01 (30.5%) | $21.39 (22.5%) |
| Quy đổi compute-time 10 job | $199.71 (không phải bill) | — |

## 3. Ghi chú

- DigitalOcean bill theo **wall-clock droplet**, không theo GPU utilization; 10 job chạy song song nên compute-time lớn hơn wall-clock.
- Giá lấy từ trang DigitalOcean `pricing/gpu-droplets` (truy cập 2026-11-30): MI300X on-demand **$2.59/GPU/h**, reserved 12 tháng **$1.91/GPU/h**.
- `$95` tương đương **36,7 h** on-demand hoặc **49,7 h** reserved.
- Còn lại on-demand: **$60.95** (~23.5 h).
