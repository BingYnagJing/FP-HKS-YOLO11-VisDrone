"""Generate publication-quality matplotlib figures for the Deep Learning Course Report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "baseline": "#4C72B0",
    "p2_naive": "#C44E52",
    "p2_smart": "#55A868",
    "p234_smart": "#8172B3",
    "p2_dysample": "#DD8452",
    "p2_resca": "#64B5CD",
    "p2_rescbam": "#CCB974",
    "p2_bifpn": "#937860",
    "p2_pro": "#DA8BC3",
    "yolo26n": "#2E4053",
}


def fig_training_curves(proj: Path, runs: list[str], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for r in runs:
        csv_path = proj / r / "results.csv"
        if not csv_path.is_file():
            continue
        with csv_path.open(encoding="utf-8-sig") as f:
            rows = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)]
        ep = [row["epoch"] for row in rows]
        m50 = [row["metrics/mAP50(B)"] * 100 for row in rows]
        m5095 = [row["metrics/mAP50-95(B)"] * 100 for row in rows]
        color = PALETTE.get(r, None)
        ls = "--" if "naive" in r else "-"
        lw = 2.0 if r in ("baseline", "p2_smart", "p2_pro", "p234_smart", "yolo26n") else 1.4
        ax1.plot(ep, m50, label=r, color=color, linestyle=ls, linewidth=lw, alpha=0.9)
        ax2.plot(ep, m5095, label=r, color=color, linestyle=ls, linewidth=lw, alpha=0.9)

    ax1.set_title("Validation mAP@50 (%)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("mAP@50 (%)")
    ax1.legend(ncol=2, loc="lower right", frameon=True)

    ax2.set_title("Validation mAP@50-95 (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mAP@50-95 (%)")
    ax2.legend(ncol=2, loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_training_curves.png")
    plt.close(fig)


def fig_ablation_and_pareto(summary_json: Path, out_dir: Path, split_label: str = "test-dev") -> None:
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    rows = data["rows"]
    if not rows:
        return

    names = [r["run"] for r in rows]
    m50 = [r["mAP50"] * 100 for r in rows]
    m5095 = [r["mAP50-95"] * 100 for r in rows]
    prec = [r["precision"] * 100 for r in rows]
    rec = [r["recall"] * 100 for r in rows]

    # Figure 3: Grouped bars
    fig, ax = plt.subplots(figsize=(max(9, len(names) * 1.35), 4.6))
    x = np.arange(len(names))
    w = 0.2
    b1 = ax.bar(x - 1.5 * w, m50, w, label="mAP@50", color="#4C72B0", edgecolor="#222", linewidth=0.4)
    b2 = ax.bar(x - 0.5 * w, m5095, w, label="mAP@50-95", color="#55A868", edgecolor="#222", linewidth=0.4)
    b3 = ax.bar(x + 0.5 * w, prec, w, label="Precision", color="#DD8452", edgecolor="#222", linewidth=0.4)
    b4 = ax.bar(x + 1.5 * w, rec, w, label="Recall", color="#8172B3", edgecolor="#222", linewidth=0.4)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, fontsize=9)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, max(prec + m50) + 10)
    ax.set_title(f"VisDrone2019-DET ({split_label}) — Controlled Ablation Comparison")
    ax.legend(ncol=4, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_ablation_bar.png")
    plt.close(fig)

    # Figure 4: Pareto Efficiency (mAP50-95 vs GFLOPs and Latency)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    for r in rows:
        c = PALETTE.get(r["run"], "#333333")
        sz = max(60, r["params_M"] * 85)
        ax1.scatter(r["GFLOPs"], r["mAP50-95"] * 100, s=sz, color=c, edgecolor="#222", linewidth=0.8, alpha=0.85, zorder=4)
        ax1.annotate(r["run"], (r["GFLOPs"], r["mAP50-95"] * 100), xytext=(6, 4), textcoords="offset points", fontsize=8)
        ax2.scatter(r["lat_p50_ms"], r["mAP50-95"] * 100, s=sz, color=c, edgecolor="#222", linewidth=0.8, alpha=0.85, zorder=4)
        ax2.annotate(r["run"], (r["lat_p50_ms"], r["mAP50-95"] * 100), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax1.set_xlabel("GFLOPs (@640×640)")
    ax1.set_ylabel("mAP@50-95 (%)")
    ax1.set_title("A. Accuracy vs. Compute (bubble = Params)")
    ax2.set_xlabel("Batch=1 Latency p50 (ms, RTX 4060)")
    ax2.set_ylabel("mAP@50-95 (%)")
    ax2.set_title("B. Accuracy vs. Latency (bubble = Params)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_pareto_efficiency.png")
    plt.close(fig)

    # Figure 5: Per-class AP50
    per_cls = data.get("per_class", {})
    pick = [r["run"] for r in rows if r["run"] in per_cls]
    if len(pick) >= 2:
        # Take up to 5 representative runs for clarity
        rep = []
        for pref in ("baseline", "p2_naive", "p2_smart", "p234_smart", "p2_resca", "p2_dysample", "p2_pro", "yolo26n"):
            if pref in pick and pref not in rep:
                rep.append(pref)
        if len(rep) > 5:
            # Keep baseline, p2_smart, p234_smart, and top-2 by mAP50-95
            by_score = sorted(rows, key=lambda r: r["mAP50-95"], reverse=True)
            keep = []
            for k in ["baseline", "p2_smart", "p234_smart"] + [r["run"] for r in by_score]:
                if k in pick and k not in keep:
                    keep.append(k)
                if len(keep) == 5:
                    break
            rep = keep
        cls_names = list(per_cls[rep[0]].keys())
        fig, ax = plt.subplots(figsize=(12, 4.6))
        xc = np.arange(len(cls_names))
        wc = 0.82 / len(rep)
        for idx, rn in enumerate(rep):
            vals = [per_cls[rn][c]["ap50"] * 100 for c in cls_names]
            ax.bar(xc + (idx - (len(rep) - 1) / 2) * wc, vals, wc, label=rn, color=PALETTE.get(rn), edgecolor="#222", linewidth=0.3)
        ax.set_xticks(xc)
        ax.set_xticklabels(cls_names, rotation=20, fontsize=8.5)
        ax.set_ylabel("AP@50 (%)")
        ax.set_title(f"Per-Class AP@50 Comparison ({split_label})")
        ax.legend(ncol=len(rep), loc="upper right", frameon=True)
        fig.tight_layout()
        fig.savefig(out_dir / "fig5_per_class_ap.png")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--split-label", default="test-dev")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_training_curves(Path(args.project), args.runs, out)
    sj = Path(args.eval_dir) / "summary.json"
    if sj.is_file():
        fig_ablation_and_pareto(sj, out, split_label=args.split_label)
    print("Saved figures to", out)


if __name__ == "__main__":
    main()
