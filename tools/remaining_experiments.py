#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Xuất bảng các thực nghiệm còn lại → reports/REMAINING_EXPERIMENTS.md"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANON = ROOT / ".artifacts/canonical"

TARGET_MAIN = [7, 42, 123, 2024, 2025]
TARGET_CTRL = [7, 42, 123]

# cell -> (label, giờ GPU/run @1792, ghi chú)
MAIN = {
    "qwen8b_a": ("Qwen3-8B A-natural", 8.5, ""),
    "qwen8b_b": ("Qwen3-8B B-balanced", 8.5, ""),
    "qwen4b_a": ("Qwen3-4B A-natural", 6.0, ""),
    "qwen4b_b": ("Qwen3-4B B-balanced", 6.0, ""),
    "ecomgpt_a": ("EcomGPT-7B A-natural", 2.7, "token budget hiệu dụng ~1,42M (recipe encoded)"),
    "ecomgpt_b": ("EcomGPT-7B B-balanced", 2.7, ""),
    "moses_a": ("Moses A", 0.6, "CPU"),
    "moses_b": ("Moses B", 0.6, "CPU"),
    "onmt_a": ("OpenNMT A", 1.2, ""),
    "onmt_b": ("OpenNMT B-natural", 1.2, ""),
}
CTRL = {
    "qwen8b_a_balanced": ("Qwen3-8B A-balanced", 8.5),
    "qwen8b_b_natural": ("Qwen3-8B B-natural", 8.5),
    "qwen4b_a_balanced": ("Qwen3-4B A-balanced", 6.0),
    "qwen4b_b_natural": ("Qwen3-4B B-natural", 6.0),
    "ecomgpt_a_balanced": ("EcomGPT-7B A-balanced", 2.7),
    "nllb_a": ("NLLB-600M A", 7.0),
    "nllb_b": ("NLLB-600M B (full)", 5.0),
    "nllb_b_sub4842": ("NLLB-600M B subsample 4,84M", 6.0),
}

RUNNING = {"qwen4b_a": {42}}   # seed đang chạy @1792 trên acc03


def seeds(cell: str) -> list[int]:
    d = CANON / cell
    if not d.exists():
        return []
    out = []
    for p in d.glob("seed*.parquet"):
        s = int(p.stem.replace("seed", ""))
        m = d / f"seed{s}.manifest.json"
        ms = None
        if m.exists():
            try:
                ms = (json.loads(m.read_text()).get("cell_config") or {}).get("max_seq")
            except Exception:
                ms = None
        out.append((s, ms))
    return out


def main() -> None:
    rows_main, rows_ctrl = [], []
    total_main = total_ctrl = 0.0
    n_main = n_ctrl = 0

    for cell, (label, h, note) in MAIN.items():
        done1792 = {s for s, ms in seeds(cell) if ms == 1792}
        run = RUNNING.get(cell, set())
        missing = [s for s in TARGET_MAIN if s not in done1792 and s not in run]
        hours = len(missing) * h
        total_main += hours; n_main += len(missing)
        rows_main.append(f"| {label} | {', '.join(map(str, sorted(done1792))) or '—'} | "
                         f"{', '.join(map(str, sorted(run))) or '—'} | "
                         f"{', '.join(map(str, missing)) or '—'} | {len(missing)} | {hours:.1f} | {note} |")

    for cell, (label, h) in CTRL.items():
        done = {s for s, ms in seeds(cell)}
        missing = [s for s in TARGET_CTRL if s not in done]
        hours = len(missing) * h
        total_ctrl += hours; n_ctrl += len(missing)
        rows_ctrl.append(f"| {label} | {', '.join(map(str, sorted(done))) or '—'} | "
                         f"{', '.join(map(str, missing)) or '—'} | {len(missing)} | {hours:.1f} |")

    md = [
        "# Thực nghiệm còn lại — 29/11/2026", "",
        "Nguồn: `.artifacts/canonical/*/seed*.parquet` + `campaign/jobs.json` + `reports/SEED_MATRIX.md`.",
        "Chỉ tính run **chưa có artefact canonical**. Run 960 hiện có là **legacy**, không tính vào campaign 1792.", "",
        f"## 1. Tổng quan", "",
        f"- Cell chính @1792: **{n_main} run còn thiếu ≈ {total_main:.0f} giờ GPU** "
        f"(50 run theo policy, đã xong 1, đang chạy 1).",
        f"- Control: **{n_ctrl} run ≈ {total_ctrl:.0f} giờ**.",
        f"- **Tổng: {n_main + n_ctrl} run ≈ {total_main + total_ctrl:.0f} giờ GPU** (~{ (total_main+total_ctrl)/12:.0f} ngày nếu chỉ 1 A100 12h/ngày; "
        f"~{(total_main+total_ctrl)/24:.0f} ngày nếu 3 account Kaggle chạy song song ~8h/ngày/account).", "",
        "## 2. Cell chính — 5 seed @ `max_seq=1792`", "",
        "| Cell | Seed đã xong @1792 | Đang chạy | Seed còn thiếu | # | Giờ GPU | Ghi chú |",
        "|---|---|---|---|---:|---:|---|",
        *rows_main, "",
        "## 3. Control — ≥3 seed", "",
        "| Cell | Seed đã có | Seed còn thiếu | # | Giờ GPU |",
        "|---|---|---|---:|---:|",
        *rows_ctrl, "",
        "## 4. Bị chặn / thất bại", "",
        "| Hạng mục | Trạng thái | Ghi chú |",
        "|---|---|---|",
        "| EcomGPT-7B B-natural | ❌ FAILED 2 lần (lr 1e-4: 1.471/1.500 rỗng; lr 5e-5: 1.499/1.500 rỗng) | "
        "Không phải lỗi LR; cần đổi recipe (prompt có ngữ cảnh, dừng sớm 200–300 step) hoặc bỏ cell |",
        "| Human eval Tiki (metric chính thức) | ❌ chưa có người chấm | Sheet đã sinh: 120 item × 4 hệ thống, ẩn danh; cần ≥2 rater + Krippendorff α |",
        "| Provenance cho 13 cell | ⚠️ thiếu adapter/md5 | QE đang bị ẩn; muốn hiện phải chạy lại cell @1792 (manifest tự ghi) |",
        "| Audit 858 | ✅ xong | 27 dòng Tiki zero-fill, báo cáo `AUDIT_858.md` |",
        "| Harness eval (`truncate` + `--eval-max-seq`) | ✅ xong | đã dùng cho run 1792 |",
        "",
        "## 5. Việc không cần GPU", "",
        "| Việc | Trạng thái |",
        "|---|---|",
        "| Chấm COMET cho hyp mới | ✅ tự động theo kernel |",
        "| Cập nhật bảng canonical sau mỗi run | ✅ `score_canonical.py` + `aggregate_canonical.py` |",
        "| Human eval Tiki | ❌ cần người |",
        "| Rà soát provenance | ⚠️ 13 cell còn thiếu |",
        "",
        "## 6. Thứ tự ưu tiên đề xuất", "",
        "1. **Qwen3-4B A/B** (6 h/run) — nơi có tuyên bố so sánh A/B; 4B A đã có 1 seed @1792, đang chạy seed 42.",
        "2. **Qwen3-8B A/B** (8,5 h/run) — nặng nhất, ưu tiên sau khi 4B xong.",
        "3. **NLLB B subsample** thêm seed 123/2024/2025 (6 h) — củng cố kết luận epoch (std đã giảm 10× với 2 seed).",
        "4. **EcomGPT A/B** @1792 (2,7 h/run) — nhanh, nhưng phải xử lý vấn đề ngân sách token hiệu dụng trước.",
        "5. **Moses/OpenNMT** (0,6–1,2 h/run) — rẻ, chạy cuối.",
        "6. **EcomGPT B-natural**: chỉ quay lại nếu đổi recipe; hiện không dùng.",
        "",
        "## 7. Ghi chú vận hành", "",
        "- Kaggle: 3 account (`nguynthanhquang`, `anhtamxinhdep`, `nadsa091`), **1 kernel/account**, tối đa 12 h/kernel.",
        "- `machine_shape: NvidiaL4` chỉ được cấp khi kernel có `competition_sources` (+ docker BYOD với 4B); nếu không Kaggle fallback T4 14,56 GB → OOM.",
        "- 4B @1792 trên L4: ~11,3 h/500 step; 8B @1792 cần kiểm tra lại thời gian (có thể vượt 12 h → cần chia 2 phiên với checkpoint 25 step).",
        "- Mọi run phải log `adapter_provenance` + `config_hash`; checkpoint 25 step để resume khi bị cắt.",
    ]
    out = ROOT / "reports/REMAINING_EXPERIMENTS.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"main {n_main} run {total_main:.1f}h | ctrl {n_ctrl} run {total_ctrl:.1f}h")
    print("wrote", out)


if __name__ == "__main__":
    main()
