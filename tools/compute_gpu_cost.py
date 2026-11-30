#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tính thời gian GPU / chi phí campaign từ log + run_seed*.json.

- campaign window: từ log đầu tiên (18:02) đến hiện tại
- droplet uptime: từ `uptime -s` đến hiện tại (đây là cơ sở billing của DigitalOcean)
- compute-time: tổng `minutes` của 10 run (train + eval), không phải billing vì chạy song song

Giá niêm yết DigitalOcean (trang pricing/gpu-droplets, truy cập 2026-11-30):
  - MI300X on-demand: $2.59/GPU/giờ
  - MI300X reserved 12 tháng: $1.91/GPU/giờ
Ngân sách: $95.

Chạy: python3 tools/compute_gpu_cost.py
Xuất: reports/gpu_cost.json + reports/GPU_COST.md
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime, time, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGET = float(os.environ.get("GPU_BUDGET_USD", "95"))
RATE_ON = float(os.environ.get("GPU_RATE_ONDEMAND", "2.59"))
RATE_RES = float(os.environ.get("GPU_RATE_RESERVED", "1.91"))


def run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


def parse_uptime(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


def campaign_start(logs: list[Path]) -> datetime:
    births = []
    for p in logs:
        try:
            w = int(run(["stat", "-c", "%W", str(p)]))
        except Exception:
            w = 0
        if w > 0:
            births.append(w)
    if births:
        return datetime.fromtimestamp(min(births), tz=timezone.utc)
    # fallback: dòng đầu log + ngày của file
    p = logs[0]
    first = p.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    m = re.search(r"\[(\d{2}):(\d{2}):(\d{2})\]", first)
    d = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).date()
    if m:
        hh, mm, ss = map(int, m.groups())
        return datetime.combine(d, time(hh, mm, ss), tzinfo=timezone.utc)
    return datetime.fromtimestamp(p.stat().st_ctime, tz=timezone.utc)


def sum_run_minutes() -> tuple[float, int, list[str]]:
    total, done, missing = 0.0, 0, []
    for seed in (7, 42, 123, 2024, 2025):
        for pre in ("nllb_a_s", "nllb_b_s"):
            run = f"{pre}{seed}"
            p = ROOT / f"runs/{run}/run_seed{seed}.json"
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                total += float(d.get("minutes", 0.0))
                done += 1
            else:
                missing.append(run)
    return total, done, missing


def main() -> None:
    now = datetime.now(timezone.utc)
    boot = parse_uptime(run(["uptime", "-s"]))
    logs = sorted(ROOT.glob("log_nllb_*.txt"))
    if not logs:
        raise SystemExit("không tìm thấy log_nllb_*.txt")
    start = campaign_start(logs)

    droplet_hours = (now - boot).total_seconds() / 3600
    campaign_hours = (now - start).total_seconds() / 3600
    minutes, done, missing = sum_run_minutes()
    job_hours = minutes / 60

    def pct(cost: float) -> float:
        return 100.0 * cost / BUDGET

    out = {
        "generated_at": now.isoformat(),
        "boot": boot.isoformat(),
        "campaign_start": start.isoformat(),
        "droplet_hours": round(droplet_hours, 3),
        "campaign_hours": round(campaign_hours, 3),
        "sum_run_minutes": round(minutes, 2),
        "sum_run_hours": round(job_hours, 3),
        "runs_done": done,
        "runs_expected": 10,
        "missing_runs": missing,
        "concurrency_equivalent": round(job_hours / campaign_hours, 2) if campaign_hours else None,
        "rates_usd_per_gpu_hour": {"on_demand": RATE_ON, "reserved_12m": RATE_RES},
        "budget_usd": BUDGET,
        "cost": {
            "droplet_on_demand": round(droplet_hours * RATE_ON, 2),
            "droplet_on_demand_pct": round(pct(droplet_hours * RATE_ON), 2),
            "droplet_reserved": round(droplet_hours * RATE_RES, 2),
            "droplet_reserved_pct": round(pct(droplet_hours * RATE_RES), 2),
            "campaign_on_demand": round(campaign_hours * RATE_ON, 2),
            "campaign_on_demand_pct": round(pct(campaign_hours * RATE_ON), 2),
            "campaign_reserved": round(campaign_hours * RATE_RES, 2),
            "campaign_reserved_pct": round(pct(campaign_hours * RATE_RES), 2),
            "compute_equivalent_on_demand": round(job_hours * RATE_ON, 2),
        },
        "notes": [
            "Billing DigitalOcean tính theo wall-clock droplet, không theo mức sử dụng GPU.",
            "`sum_run_minutes` là tổng thời gian 10 job (train+eval) chạy song song; "
            "không dùng để tính bill.",
            "Giá on-demand $2.59/GPU/h là mức thận trọng; reserved 12 tháng $1.91/GPU/h.",
        ],
    }

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/gpu_cost.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Chi phí GPU — campaign NLLB 10 run", "",
        f"- Sinh lúc: {now.strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Droplet boot: {boot.strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Campaign bắt đầu (log đầu): {start.strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Ngân sách: **${BUDGET:.0f}**", "",
        "## 1. Thời gian", "",
        "| Chỉ số | Giá trị |", "|---|---:|",
        f"| Droplet uptime (billing) | **{droplet_hours:.2f} h** |",
        f"| Campaign window (log → nay) | **{campaign_hours:.2f} h** |",
        f"| Tổng compute-time 10 job (train+eval) | {job_hours:.2f} h |",
        f"| Run đã có `run_seed.json` | {done}/10 |",
        f"| Hệ số song song trung bình | {out['concurrency_equivalent']}× |", "",
        "## 2. Chi phí", "",
        "| Cách tính | On-demand $2.59/h | Reserved $1.91/h |",
        "|---|---:|---:|",
        f"| Theo droplet uptime | **${out['cost']['droplet_on_demand']:.2f}** "
        f"(**{out['cost']['droplet_on_demand_pct']:.1f}%** ngân sách) | "
        f"${out['cost']['droplet_reserved']:.2f} ({out['cost']['droplet_reserved_pct']:.1f}%) |",
        f"| Theo campaign window | ${out['cost']['campaign_on_demand']:.2f} "
        f"({out['cost']['campaign_on_demand_pct']:.1f}%) | "
        f"${out['cost']['campaign_reserved']:.2f} ({out['cost']['campaign_reserved_pct']:.1f}%) |",
        f"| Quy đổi compute-time 10 job | ${out['cost']['compute_equivalent_on_demand']:.2f} "
        f"(không phải bill) | — |", "",
        "## 3. Ghi chú", "",
        "- DigitalOcean bill theo **wall-clock droplet**, không theo GPU utilization; "
        "10 job chạy song song nên compute-time lớn hơn wall-clock.",
        "- Giá lấy từ trang DigitalOcean `pricing/gpu-droplets` (truy cập 2026-11-30): "
        "MI300X on-demand **$2.59/GPU/h**, reserved 12 tháng **$1.91/GPU/h**.",
        "- `$95` tương đương **36,7 h** on-demand hoặc **49,7 h** reserved.",
        f"- Còn lại on-demand: **${BUDGET - out['cost']['droplet_on_demand']:.2f}** "
        f"(~{BUDGET / RATE_ON - droplet_hours:.1f} h).", "",
    ]
    (ROOT / "reports/GPU_COST.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
