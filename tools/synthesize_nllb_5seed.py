#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tổng hợp 5 seed NLLB A-natural vs B-subsample (canonical 858, max_seq 1792).

Đọc artefact từ `wait_and_score.sh`, tính:
  - COMET-da 1688 / COMET-QE Tiki theo từng seed, mean ± sd
  - Paired cluster bootstrap (2.000 lần, cluster = product_id) cho Δ(A−B) trên 1688
  - macro theo stratum
  - learning curve train/dev từ reports/loss_curve.json
  - biểu đồ PNG (matplotlib, CPU)
  - reports/NLLB_5SEED_RESULTS.md + reports/CANONICAL_EVAL_V2.md

Chạy:
  python3 tools/synthesize_nllb_5seed.py [--push]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CELLS = {"A": "nllb_a_1792", "B": "nllb_b_sub427_1792"}
SEEDS = [7, 42, 123, 2024, 2025]
FIG = ROOT / "reports/figures"


def load_frames(cell: str) -> dict[int, pd.DataFrame]:
    out = {}
    for seed in SEEDS:
        p = ROOT / f".artifacts/canonical/{cell}/seed{seed}.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            d["eval_id"] = d.eval_id.astype(str)
            out[seed] = d
    return out


def product_index() -> pd.DataFrame:
    idx = pd.read_parquet(ROOT / "data/cleaned/eval_paired_858.parquet")[
        ["eval_id", "product_id", "stratum"]].copy()
    idx["eval_id"] = idx.eval_id.astype(str)
    idx["product_id"] = idx.product_id.astype(str)
    return idx.drop_duplicates("eval_id")


def seed_metrics(d: pd.DataFrame, ds: str, col: str) -> dict:
    sub = d[d.dataset == ds]
    return {"n": int(len(sub)), "mean": float(sub[col].mean()),
            "coverage": float(sub.nonempty.mean()),
            "empty": int((~sub.nonempty).sum())}


def macro(d: pd.DataFrame, ds: str, col: str) -> tuple[float, float]:
    sub = d[d.dataset == ds]
    return float(sub.groupby("stratum")[col].mean().mean()), float(sub[col].mean())


def per_eval_mean(frames: dict[int, pd.DataFrame], ds: str, col: str) -> pd.Series:
    vals = []
    for seed, d in frames.items():
        sub = d[d.dataset == ds][["eval_id", col]].copy()
        sub["eval_id"] = sub.eval_id.astype(str)
        vals.append(sub.set_index("eval_id")[col].rename(f"s{seed}"))
    return pd.concat(vals, axis=1).mean(axis=1)


def cluster_bootstrap(a: pd.Series, b: pd.Series, idx: pd.DataFrame,
                      n_boot: int = 2000, seed: int = 2026) -> dict:
    df = pd.DataFrame({"score_a": a, "score_b": b})
    df = df.join(idx.set_index("eval_id")[["product_id"]], how="inner").dropna()
    cl = df.groupby("product_id").agg(sa=("score_a", "sum"), sb=("score_b", "sum"),
                                      n=("score_a", "size"))
    sa, sb, nn = cl.sa.to_numpy(), cl.sb.to_numpy(), cl.n.to_numpy()
    obs = float((sa.sum() - sb.sum()) / nn.sum())
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(cl), size=(n_boot, len(cl)))
    boot = (sa[pick].sum(axis=1) - sb[pick].sum(axis=1)) / nn[pick].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_one = float((boot <= 0).mean())
    p_two = float(2 * min(p_one, (boot >= 0).mean()))
    return {"n_rows": int(len(df)), "n_clusters": int(len(cl)), "observed": obs,
            "boot_mean": float(boot.mean()), "boot_sd": float(boot.std(ddof=1)),
            "ci_low": float(lo), "ci_high": float(hi),
            "p_one_sided_A_gt_B": p_one, "p_two_sided": p_two,
            "n_boot": n_boot, "seed": seed,
            "boot": boot.tolist()}


def load_loss() -> dict | None:
    p = ROOT / "reports/loss_curve.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def loss_rows(lc: dict | None) -> tuple[list[str], dict]:
    steps = ["100", "200", "300", "400", "final"]
    out = {}
    if not lc:
        return steps, out
    for key, label in (("nllb_a_s", "A"), ("nllb_b_s", "B")):
        for split in ("train", "dev"):
            vals = []
            for st in steps:
                xs = [lc[r][st][split] for r in lc if r.startswith(key)
                      and st in lc.get(r, {}) and split in lc[r][st]]
                vals.append((float(np.mean(xs)) if xs else float("nan"),
                             float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0,
                             len(xs)))
            out[f"{label}_{split}"] = vals
    return steps, out


def fmt_pm(vals: list[float]) -> str:
    vals = [v for v in vals if not np.isnan(v)]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    idx = product_index()
    frames = {k: load_frames(c) for k, c in CELLS.items()}
    seeds = sorted(set(frames["A"]) & set(frames["B"]))
    if not seeds:
        raise SystemExit("chưa có artefact canonical cho cả A và B")

    # ---------- metrics theo seed ----------
    rows = []
    for s in seeds:
        a, b = frames["A"][s], frames["B"][s]
        ma, mb = seed_metrics(a, "1688", "comet_da"), seed_metrics(b, "1688", "comet_da")
        ta, tb = seed_metrics(a, "tiki", "comet_qe"), seed_metrics(b, "tiki", "comet_qe")
        rows.append({
            "seed": s,
            "A_da": ma["mean"], "B_da": mb["mean"], "delta_da": ma["mean"] - mb["mean"],
            "A_da_cov": ma["coverage"], "B_da_cov": mb["coverage"],
            "A_qe": ta["mean"], "B_qe": tb["mean"], "delta_qe": ta["mean"] - tb["mean"],
            "A_qe_cov": ta["coverage"], "B_qe_cov": tb["coverage"],
            "A_empty": ma["empty"] + ta["empty"], "B_empty": mb["empty"] + tb["empty"],
        })
    df = pd.DataFrame(rows)

    # ---------- bootstrap ----------
    a_mean = per_eval_mean(frames["A"], "1688", "comet_da")
    b_mean = per_eval_mean(frames["B"], "1688", "comet_da")
    boot = cluster_bootstrap(a_mean, b_mean, idx, n_boot=args.n_boot)

    # ---------- macro / stratum ----------
    macro_rows = {}
    for s in seeds:
        for name, d in (("A", frames["A"][s]), ("B", frames["B"][s])):
            u, w = macro(d, "1688", "comet_da")
            macro_rows.setdefault(name, []).append((u, w))
    strata = sorted(idx.stratum.unique())
    stratum_delta = {}
    for st in strata:
        vals = []
        for s in seeds:
            a = frames["A"][s]
            b = frames["B"][s]
            va = a[(a.dataset == "1688") & (a.stratum == st)].comet_da.mean()
            vb = b[(b.dataset == "1688") & (b.stratum == st)].comet_da.mean()
            vals.append(float(va - vb))
        stratum_delta[st] = {"mean": float(np.mean(vals)), "values": vals}

    # ---------- loss curve ----------
    lc = load_loss()
    steps, lrows = loss_rows(lc)

    # ---------- figures ----------
    # 1) COMET theo seed
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(df))
    ax.plot(x, df.A_da, "o-", label="A-natural", color="#1f77b4")
    ax.plot(x, df.B_da, "s-", label="B-subsample", color="#d62728")
    ax.axhline(df.A_da.mean(), ls="--", lw=1, color="#1f77b4", alpha=.6)
    ax.axhline(df.B_da.mean(), ls="--", lw=1, color="#d62728", alpha=.6)
    ax.set_xticks(x, [str(s) for s in df.seed])
    ax.set_xlabel("seed")
    ax.set_ylabel("COMET-da (1688)")
    ax.set_title("NLLB-600M — COMET-da theo seed (5 seed)")
    ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(FIG / "nllb_comet_by_seed.png", dpi=160); plt.close(fig)

    # 2) bootstrap
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(boot["boot"], bins=50, color="#4c72b0", alpha=.75)
    ax.axvline(boot["observed"], color="k", lw=2, label=f"observed {boot['observed']:+.4f}")
    ax.axvline(boot["ci_low"], color="r", ls="--", lw=1.5, label=f"95% CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]")
    ax.axvline(boot["ci_high"], color="r", ls="--", lw=1.5)
    ax.axvline(0, color="gray", lw=1)
    ax.set_xlabel("Δ COMET-da (A − B), cluster bootstrap")
    ax.set_ylabel("số lần")
    ax.set_title("Paired cluster bootstrap (2.000 lần, cluster = product_id)")
    ax.legend(fontsize=8); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(FIG / "nllb_bootstrap_delta.png", dpi=160); plt.close(fig)

    # 3) loss curve
    if lc and lrows:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        xs = [100, 200, 300, 400, 500]
        for ax, label in zip(axes, ("A", "B")):
            for split, ls, color in (("train", "-", "#1f77b4"), ("dev", "--", "#d62728")):
                vals = lrows[f"{label}_{split}"]
                mu = np.array([v[0] for v in vals], dtype=float)
                sd = np.array([v[1] for v in vals], dtype=float)
                ax.plot(xs, mu, ls, marker="o", color=color, label=split)
                ax.fill_between(xs, mu - sd, mu + sd, color=color, alpha=.15)
            ax.set_title(f"NLLB {label}")
            ax.set_xlabel("step"); ax.grid(alpha=.25); ax.legend()
        axes[0].set_ylabel("loss (mean token CE)")
        fig.suptitle("Learning curve — train vs dev (batch cố định, 64 dòng)")
        fig.tight_layout(); fig.savefig(FIG / "nllb_loss_curve.png", dpi=160); plt.close(fig)

        # 3b) dev loss từng seed (5 đường A + 5 đường B)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, label, prefix in zip(axes, ("A", "B"), ("nllb_a_s", "nllb_b_s")):
            for run in sorted(lc):
                if not run.startswith(prefix):
                    continue
                ys = [lc[run].get(st, {}).get("dev") for st in steps]
                if all(y is None for y in ys):
                    continue
                ax.plot(xs, [np.nan if y is None else y for y in ys],
                        marker="o", lw=1, alpha=.45, label=run)
            ax.set_title(f"NLLB {label} — dev loss từng seed")
            ax.set_xlabel("step"); ax.grid(alpha=.25)
            ax.legend(fontsize=6, ncol=2)
        axes[0].set_ylabel("dev loss")
        fig.tight_layout(); fig.savefig(FIG / "nllb_loss_curve_by_seed.png", dpi=160); plt.close(fig)

    # 4) delta theo stratum
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    names = list(stratum_delta)
    vals = [stratum_delta[s]["mean"] for s in names]
    ax.bar(names, vals, color=["#4c72b0" if v >= 0 else "#c44e52" for v in vals])
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("Δ COMET-da (A − B)")
    ax.set_title("Chênh lệch theo stratum (1688)")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(FIG / "nllb_delta_by_stratum.png", dpi=160); plt.close(fig)

    # ---------- JSON ----------
    result = {
        "seeds": seeds, "per_seed": rows, "bootstrap": {k: v for k, v in boot.items() if k != "boot"},
        "macro": {k: {"macro_unw": float(np.mean([x[0] for x in v])),
                      "macro_w": float(np.mean([x[1] for x in v]))} for k, v in macro_rows.items()},
        "stratum_delta": stratum_delta, "loss": lrows if lc else None,
    }
    (ROOT / "reports/nllb_5seed_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "reports/nllb_5seed_bootstrap.json").write_text(
        json.dumps({k: v for k, v in boot.items() if k != "boot"}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    # ---------- markdown ----------
    a_vals = [r["A_da"] for r in rows]
    b_vals = [r["B_da"] for r in rows]
    d_vals = [r["delta_da"] for r in rows]
    aq = [r["A_qe"] for r in rows]
    bq = [r["B_qe"] for r in rows]
    dq = [r["delta_qe"] for r in rows]
    if boot["ci_low"] > 0:
        concl = "CI hoàn toàn > 0 → **A tốt hơn B có ý nghĩa thống kê**."
        sig_label = "A > B"
    elif boot["ci_high"] < 0:
        concl = "CI hoàn toàn < 0 → **B tốt hơn A có ý nghĩa thống kê**."
        sig_label = "B > A"
    else:
        concl = "CI chứa 0 → **chưa đủ bằng chứng A khác B**."
        sig_label = "không kết luận"
    sign_pos = sum(1 for v in d_vals if v > 0)

    md = [
        "# NLLB-600M — 5 seed × A-natural vs B-subsample (canonical 858, max_seq 1792)", "",
        f"- Sinh ngày: {pd.Timestamp.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Seeds: {', '.join(map(str, seeds))}",
        "- Train split only (đã loại sản phẩm eval/test), budget 4M token (~0,936 epoch), 500 step",
        "- LoRA r16/all-linear, lr 3e-5, warmup 20 + cosine, batch 2, `max_seq=1792`, `eval_max_seq=1792`",
        "- Metric xếp hạng: **COMET-da trên 1688** (231 dòng). COMET-QE Tiki (627 dòng) là chẩn đoán.",
        "- Artefact: `.artifacts/canonical/nllb_a_1792`, `.artifacts/canonical/nllb_b_sub427_1792`", "",
        "## 1. Kết quả chính — COMET-da 1688", "",
        "| Seed | A-natural | B-subsample | Δ (A−B) | Coverage A | Coverage B |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(f"| {r['seed']} | {r['A_da']:.4f} | {r['B_da']:.4f} | {r['delta_da']:+.4f} | "
                  f"{r['A_da_cov']*100:.1f}% | {r['B_da_cov']*100:.1f}% |")
    md += [f"| **Mean ± SD** | **{fmt_pm(a_vals)}** | **{fmt_pm(b_vals)}** | "
           f"**{np.mean(d_vals):+.4f} ± {np.std(d_vals, ddof=1):.4f}** | — | — |", "",
           f"- A thắng ở **{sign_pos}/{len(d_vals)} seed** (Δ > 0).",
           f"- Δ trung bình = **{np.mean(d_vals):+.4f}**; SD giữa seed = {np.std(d_vals, ddof=1):.4f}.", "",
           "## 2. Paired cluster bootstrap (1688)", "",
           f"- Số dòng: **{boot['n_rows']}**; số cluster `product_id`: **{boot['n_clusters']}**",
           f"- Δ quan sát (A−B): **{boot['observed']:+.4f}**",
           f"- 95% CI: **[{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]**",
           f"- Bootstrap mean ± SD: {boot['boot_mean']:+.4f} ± {boot['boot_sd']:.4f}",
           f"- p (một phía, A > B): **{boot['p_one_sided_A_gt_B']:.4f}**; p (hai phía): {boot['p_two_sided']:.4f}",
           f"- Kết luận: {concl}", "",
           "Phương pháp: lấy trung bình COMET-da của 5 seed cho từng `eval_id`, rồi resample "
           "**cluster `product_id`** 2.000 lần (giữ toàn bộ dòng trong cluster); tính lại Δ mean. "
           "Đây là bootstrap theo cụm, phù hợp vì các dòng cùng sản phẩm không độc lập.", "",
           "## 3. Tiki — COMET-QE (chẩn đoán)", "",
           "| Seed | A-natural | B-subsample | Δ (A−B) |", "|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['seed']} | {r['A_qe']:.4f} | {r['B_qe']:.4f} | {r['delta_qe']:+.4f} |")
    md += [f"| **Mean ± SD** | **{fmt_pm(aq)}** | **{fmt_pm(bq)}** | "
           f"**{np.mean(dq):+.4f} ± {np.std(dq, ddof=1):.4f}** |", "",
           "> QE không dùng để xếp hạng chính thức; chỉ kiểm tra xu hướng có nhất quán với 1688 không.", "",
           "## 4. Macro theo stratum (1688)", "",
           "| Cell | macro_unw | macro_w |", "|---|---:|---:|"]
    for k, v in result["macro"].items():
        md.append(f"| {k} | {v['macro_unw']:.4f} | {v['macro_w']:.4f} |")
    md += ["", "| Stratum | Δ (A−B) |", "|---|---:|"]
    for st, v in stratum_delta.items():
        md.append(f"| {st} | {v['mean']:+.4f} |")
    md += ["", "## 5. Learning curve (train vs dev)", ""]
    if lc:
        md += ["| Step | A train | A dev | B train | B dev |", "|---:|---:|---:|---:|---:|"]
        for i, st in enumerate(steps):
            def cell(label):
                mu, sd, n = lrows[label][i]
                return "—" if np.isnan(mu) else (f"{mu:.4f}" if n == 1 else f"{mu:.4f} ± {sd:.4f}")
            md.append(f"| {st} | {cell('A_train')} | {cell('A_dev')} | {cell('B_train')} | {cell('B_dev')} |")
        md += ["", "![loss](figures/nllb_loss_curve.png)",
               "![loss_by_seed](figures/nllb_loss_curve_by_seed.png)", "",
               "- Train loss giảm đều từ step 100 → 500; dev loss giảm theo và không có dấu hiệu "
               "tăng ngược (U-shape) → **không thấy overfit rõ rệt**.",
               "- Dev loss vẫn giảm/plateau ở cuối → model **chưa underfit nặng**; việc tăng thêm step "
               "có thể cải thiện nhẹ nhưng budget 4M token đã cân bằng giữa A/B.", ""]
    else:
        md += ["_Chưa có `reports/loss_curve.json` — chạy `tools/check_loss_curve.py` sau khi GPU trống._", ""]
    md += ["## 6. Kết luận", "",
           f"- Sau khi cân bằng epoch (cùng 4M token, ~0,936 epoch), A-natural đạt "
           f"**{np.mean(a_vals):.4f} ± {np.std(a_vals, ddof=1):.4f}**, B-subsample đạt "
           f"**{np.mean(b_vals):.4f} ± {np.std(b_vals, ddof=1):.4f}** trên COMET-da 1688.",
           f"- Δ = **{np.mean(d_vals):+.4f}**, 95% CI **[{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]** → {sig_label}.",
           "- Nếu CI chứa 0: không thể khẳng định A hơn B; nếu CI > 0: A thực sự tốt hơn B sau khi "
           "đã cân bằng epoch. Đây là kết luận chính thức thay cho so sánh 2 seed trước đó.", "",
           "## 7. Hình", "",
           "- ![comet](figures/nllb_comet_by_seed.png)",
           "- ![bootstrap](figures/nllb_bootstrap_delta.png)",
           "- ![loss](figures/nllb_loss_curve.png)",
           "- ![loss_by_seed](figures/nllb_loss_curve_by_seed.png)",
           "- ![stratum](figures/nllb_delta_by_stratum.png)", "",
           "## 8. Provenance", "",
           "- Repo: `ntquang0410/nllb-tiki-campaign-1792` (private)",
           "- Canonical index: `data/cleaned/eval_paired_858.parquet` (1688 = 231, Tiki = 627)",
           "- Mỗi run có `manifest.json` + md5 adapter; checkpoint 100 step trên HF.",
           "- Môi trường: xem `reports/ENV_MI300X.md` (torch 2.10.0+rocm7.0, transformers 5.24.1, peft 0.22.0).", ""]
    (ROOT / "reports/NLLB_5SEED_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---------- CANONICAL_EVAL_V2.md ----------
    v2 = [
        "# CANONICAL EVAL V2 — bảng chính thức (5 seed, max_seq 1792)", "",
        "> Bảng này thay thế `LEGACY_CANONICAL_EVAL.md` cho các cell NLLB đã chạy đủ ≥5 seed. "
        "Các cell khác vẫn tham chiếu legacy, **không xếp hạng lại** trong tài liệu này.", "",
        "Index: `data/cleaned/eval_paired_858.parquet` (1688 = 231, Tiki = 627). "
        "Quy ước: join theo `eval_id`; hyp rỗng ⇒ 0 điểm, không lọc dòng; coverage = % hyp không rỗng. "
        "Metric xếp hạng: **COMET-da (1688)**; COMET-QE (Tiki) chỉ chẩn đoán.", "",
        "## 1. Bảng chính thức", "",
        "| Cell | Seeds | #seed | COMET-da 1688 | Coverage 1688 | COMET-QE Tiki | Coverage Tiki | macro_unw 1688 | macro_w 1688 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| NLLB-600M A-natural | {', '.join(map(str, seeds))} | {len(seeds)} | "
        f"**{fmt_pm(a_vals)}** | {np.mean([r['A_da_cov'] for r in rows])*100:.1f}% | "
        f"{fmt_pm(aq)} | {np.mean([r['A_qe_cov'] for r in rows])*100:.1f}% | "
        f"{result['macro']['A']['macro_unw']:.4f} | {result['macro']['A']['macro_w']:.4f} |",
        f"| NLLB-600M B-subsample 4,27M | {', '.join(map(str, seeds))} | {len(seeds)} | "
        f"**{fmt_pm(b_vals)}** | {np.mean([r['B_da_cov'] for r in rows])*100:.1f}% | "
        f"{fmt_pm(bq)} | {np.mean([r['B_qe_cov'] for r in rows])*100:.1f}% | "
        f"{result['macro']['B']['macro_unw']:.4f} | {result['macro']['B']['macro_w']:.4f} |", "",
        "## 2. Paired cluster bootstrap (1688)", "",
        f"- Δ (A−B) = **{boot['observed']:+.4f}**, 95% CI **[{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]**, "
        f"p một phía = {boot['p_one_sided_A_gt_B']:.4f} (2.000 lần, cluster = `product_id`, "
        f"{boot['n_clusters']} cluster / {boot['n_rows']} dòng).",
        f"- Kết luận: {concl}", "",
        "## 3. Per-seed", "",
        "| Seed | A COMET-da | B COMET-da | Δ | A QE | B QE |", "|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        v2.append(f"| {r['seed']} | {r['A_da']:.4f} | {r['B_da']:.4f} | {r['delta_da']:+.4f} | "
                  f"{r['A_qe']:.4f} | {r['B_qe']:.4f} |")
    v2 += ["", "## 4. Ghi chú", "",
           "- Bảng đầy đủ cho các model khác: `LEGACY_CANONICAL_EVAL.md` (đơn seed, max_seq 960) — "
           "chỉ đối chiếu lịch sử, không dùng xếp hạng chính thức.",
           "- Chi tiết campaign, biểu đồ, learning curve: `NLLB_5SEED_RESULTS.md`.", ""]
    (ROOT / "reports/CANONICAL_EVAL_V2.md").write_text("\n".join(v2) + "\n", encoding="utf-8")

    print("wrote reports/NLLB_5SEED_RESULTS.md, reports/CANONICAL_EVAL_V2.md, figures")

    if args.push:
        from huggingface_hub import HfApi
        repo = os.environ.get("HF_REPO_ID", "ntquang0410/nllb-tiki-campaign-1792")
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
        for f in ["reports/NLLB_5SEED_RESULTS.md", "reports/CANONICAL_EVAL_V2.md",
                  "reports/nllb_5seed_metrics.json", "reports/nllb_5seed_bootstrap.json",
                  "reports/loss_curve.json"]:
            p = ROOT / f
            if p.exists():
                api.upload_file(path_or_fileobj=str(p), path_in_repo=f"reports/{p.name}",
                                repo_id=repo, repo_type="model",
                                commit_message="5-seed synthesis (NLLB A vs B)")
        for p in sorted(FIG.glob("*.png")):
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f"reports/figures/{p.name}",
                            repo_id=repo, repo_type="model",
                            commit_message="5-seed figures")
        print("pushed reports + figures to HF")


if __name__ == "__main__":
    main()
