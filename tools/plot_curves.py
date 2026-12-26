"""从本仓库 results/ 目录中的真实逐轮记录 results.csv 与 test_summary.csv 重绘训练曲线与精度图。

纯 CPU、纯 matplotlib（不依赖 scipy、GPU 或数据集图片），在仓库根目录运行：
    python tools/plot_curves.py

所有输出写入 figures/curves/，并生成 results/all_test_metrics_combined.csv，不修改任何原始实验文件。
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures" / "curves"


def read_results_csv(path: Path) -> dict[str, list[float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [{ (k or "").strip(): (v or "").strip() for k, v in r.items() } for r in csv.DictReader(f)]
    if not rows:
        return {}
    out: dict[str, list[float]] = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (ValueError, TypeError):
                vals.append(np.nan)
        out[k] = vals
    return out


def read_summary_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [{ (k or "").strip(): (v or "").strip() for k, v in r.items() } for r in csv.DictReader(f)]


def plot_2x2(suite: str, group_names: list[str], title: str, out_png: Path, fourth: str) -> bool:
    available = [(g, RESULTS / suite / g / "results.csv") for g in group_names]
    available = [(label, p) for label, p in available if p.is_file()]
    if not available:
        return False
    fourth_label = "Train box loss" if fourth == "train/box_loss" else "Learning rate (lr/pg0)"
    panels = [
        ("metrics/mAP50(B)", "Validation mAP50"),
        ("metrics/mAP50-95(B)", "Validation mAP50-95"),
        ("val/box_loss", "Validation box loss"),
        (fourth, fourth_label),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, (key, ylabel) in zip(axes.flat, panels):
        for label, p in available:
            d = read_results_csv(p)
            if key not in d or "epoch" not in d:
                continue
            if key == "lr/pg0":
                ax.plot(d["epoch"], d[key], linewidth=1.6, alpha=0.85, label=f"{label} (lr)")
            else:
                ax.plot(d["epoch"], d[key], marker="o", markersize=2.2, linewidth=1.3, label=label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs. Epoch")
        ax.grid(True, alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8.5)
    fig.suptitle(title, fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_png.relative_to(ROOT)}")
    return True


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    plot_2x2(
        "fphks_640", ["baseline", "scale_s", "hks_bb4", "s_hks_bb4", "hks_bb3"],
        "FP-HKS suite @640 (40 epochs, batch=16, AdamW, seed=42)",
        OUT / "curves_fphks_640.png", "train/box_loss",
    )
    plot_2x2(
        "fphks_1280", ["baseline", "hks_bb4", "scale_s"],
        "FP-HKS suite @1280 (40 epochs, batch=8, AdamW, seed=42)",
        OUT / "curves_fphks_1280_lr.png", "lr/pg0",
    )
    plot_2x2(
        "early_640", ["baseline", "p2_naive", "p2_smart", "p2_pro", "p234_smart"],
        "Early P2 / custom-loader exploration @640 (40 epochs)",
        OUT / "curves_early_640.png", "train/box_loss",
    )
    plot_2x2(
        "early_1280", ["baseline", "p2_naive"],
        "Early baseline vs. P2-naive @1280 (40 epochs)",
        OUT / "curves_early_1280.png", "train/box_loss",
    )

    sources = [
        ("FP-HKS@640 (batch16)", "fphks_640"),
        ("FP-HKS@1280 (batch8)", "fphks_1280"),
        ("Early@640 (p234_smart final batch=32, others batch=16)", "early_640"),
        ("Early@1280 (baseline batch8; p2_naive had OOM history)", "early_1280"),
    ]
    combined: list[dict] = []
    for proto, suite in sources:
        for r in read_summary_csv(RESULTS / suite / "test_summary.csv"):
            combined.append({"protocol": proto, **r})
    if combined:
        keys = list(dict.fromkeys(k for r in combined for k in r.keys()))
        csv_out = RESULTS / "all_test_metrics_combined.csv"
        with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(combined)
        print(f"[saved] {csv_out.relative_to(ROOT)}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, suite, title in [(axes[0], "fphks_640", "FP-HKS @640"), (axes[1], "fphks_1280", "FP-HKS @1280")]:
        rows = read_summary_csv(RESULTS / suite / "test_summary.csv")
        if not rows:
            continue
        names = [r["run"] for r in rows]
        m50 = [float(r["mAP50"]) for r in rows]
        m95 = [float(r["mAP50-95"]) for r in rows]
        x = np.arange(len(names))
        w = 0.36
        b1 = ax.bar(x - w / 2, m50, w, label="mAP50", color="#4C72B0")
        b2 = ax.bar(x + w / 2, m95, w, label="mAP50-95", color="#DD8452")
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.003, f"{b.get_height():.4f}",
                        ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylim(0, max(m50) * 1.28)
        ax.set_ylabel("test-dev mAP")
        ax.set_title(f"{title} test-dev precision")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "test_map_bar_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {(OUT / 'test_map_bar_summary.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
