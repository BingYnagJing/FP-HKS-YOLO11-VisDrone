"""Generate report-ready PNG figures (300 dpi, English labels -> zero CJK font issues on Linux).

Pure matplotlib + numpy only (no scipy/seaborn dependency).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import os as _os
ROOT_DIR = Path(__file__).resolve().parent
_os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / ".cache" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Offline bundled Chinese font (survives instance recreation without apt/font download)
_simhei = ROOT_DIR / "fonts" / "simhei.ttf"
if _simhei.is_file():
    try:
        font_manager.fontManager.addfont(str(_simhei))
        _zh_name = font_manager.FontProperties(fname=str(_simhei)).get_name()
        plt.rcParams["font.family"] = [_zh_name, "DejaVu Sans"]
        plt.rcParams["font.sans-serif"] = [_zh_name, "DejaVu Sans"]
    except Exception:
        pass

plt.rcParams.update({
    "font.size": 10,
    "axes.unicode_minus": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] saved {path}", flush=True)


def draw_box(ax, xy, w, h, text, fc="#E8F0FE", ec="#3367D6", fontsize=9, bold=False):
    box = FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.02", linewidth=1.4, edgecolor=ec, facecolor=fc)
    ax.add_patch(box)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight="bold" if bold else "normal")
    return box


def draw_arrow(ax, p1, p2, color="#444444", style="-|>"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=13, linewidth=1.4, color=color))


def method_diagram(out: Path):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.2))
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.grid(False)

    # Panel A: why P2 / module stacking failed
    ax = axes[0]
    ax.text(0.01, 0.92, "(a) Prior neck insertion (P2 / smart loader): topology shift & initialization mismatch", fontsize=11, fontweight="bold")
    draw_box(ax, (0.03, 0.38), 0.18, 0.28, "Backbone\nC3k2 (frozen logic,\npretrained weights)", fc="#F1F3F4", ec="#5F6368")
    draw_box(ax, (0.29, 0.48), 0.20, 0.26, "Native PAN\nP3/P4/P5", fc="#F1F3F4", ec="#5F6368")
    draw_box(ax, (0.29, 0.12), 0.20, 0.24, "New P2 branch\n(random init)\nindex shift", fc="#FCE8E6", ec="#D93025", fontsize=9)
    draw_box(ax, (0.58, 0.32), 0.17, 0.30, "Detect head\n4 scales, indices shift\n(neck+head re-init)", fc="#FCE8E6", ec="#D93025", fontsize=8.5)
    draw_box(ax, (0.81, 0.32), 0.17, 0.30, "Anchors x4.05\nTiny recall +, precision -\nnet mAP <= 0", fc="#FCE8E6", ec="#D93025", fontsize=8.5)
    draw_arrow(ax, (0.21, 0.52), (0.29, 0.58))
    draw_arrow(ax, (0.21, 0.42), (0.29, 0.25), color="#D93025")
    draw_arrow(ax, (0.49, 0.56), (0.58, 0.5), color="#D93025")
    draw_arrow(ax, (0.49, 0.25), (0.58, 0.4), color="#D93025")
    draw_arrow(ax, (0.75, 0.47), (0.81, 0.47), color="#D93025")

    # Panel B: FP-HKS in-place residual wrap
    ax = axes[1]
    ax.text(0.01, 0.92, "(b) Proposed FP-HKS: function-preserving in-place C3k2 wrap (topology & anchors unchanged)", fontsize=11, fontweight="bold")
    draw_box(ax, (0.03, 0.38), 0.15, 0.26, "Input x\nto C3k2 layer i\n(index unchanged)", fc="#F1F3F4", ec="#5F6368")
    draw_box(ax, (0.27, 0.48), 0.22, 0.28, "Original C3k2\n(cv1, cv2, m intact)\nweights 100% kept", fc="#E8F0FE", ec="#3367D6")
    draw_box(ax, (0.27, 0.08), 0.22, 0.28, "Parallel MS branch\nin_conv 1x1 -> 3 splits\n[Identity, DWk+PW1, DWk+PW1]\nHKS kernel k by stage", fc="#E6F4EA", ec="#188038", fontsize=8)
    draw_box(ax, (0.56, 0.08), 0.16, 0.28, "Zero-init 1x1 conv\nNO BN after it\noutput = 0 at step 0", fc="#FEF7E0", ec="#F9AB00", fontsize=8.5)
    draw_box(ax, (0.79, 0.38), 0.18, 0.26, "y_new = y_base + d\nStep 0: d = 0\nmax diff = 0.0\nAnchors unchanged", fc="#E6F4EA", ec="#188038", fontsize=8.5, bold=True)

    # plus node
    circ = plt.Circle((0.75, 0.51), 0.025, color="#188038", fill=False, linewidth=2)
    ax.add_patch(circ)
    ax.text(0.75, 0.51, "+", ha="center", va="center", fontsize=15, fontweight="bold", color="#188038")

    draw_arrow(ax, (0.18, 0.53), (0.27, 0.62), color="#3367D6")
    draw_arrow(ax, (0.18, 0.49), (0.27, 0.22), color="#188038")
    draw_arrow(ax, (0.49, 0.62), (0.72, 0.53), color="#3367D6")
    draw_arrow(ax, (0.49, 0.22), (0.56, 0.22), color="#188038")
    draw_arrow(ax, (0.72, 0.25), (0.75, 0.485), color="#188038")
    draw_arrow(ax, (0.775, 0.51), (0.79, 0.51), color="#188038")
    save(fig, out / "fig0_method_diagram.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    proj = Path(args.project)
    out = Path(args.out) if args.out else proj.parent.parent / "figures"
    out.mkdir(parents=True, exist_ok=True)

    method_diagram(out)

    val_p = proj / "eval_val" / "summary.json"
    test_p = proj / "eval_test" / "summary.json"
    val_d = json.loads(val_p.read_text(encoding="utf-8")) if val_p.is_file() else {"rows": [], "per_class": {}}
    test_d = json.loads(test_p.read_text(encoding="utf-8")) if test_p.is_file() else {"rows": [], "per_class": {}}

    val_rows = {r["run"]: r for r in val_d["rows"]}
    test_rows = {r["run"]: r for r in test_d["rows"]}
    common = [k for k in test_rows if k in val_rows]
    if not common:
        print("[fig] no common eval rows yet, skip performance charts.")
        return

    # Fig 1: mAP comparison on val and test-dev
    x = np.arange(len(common))
    width = 0.2
    fig, ax = plt.subplots(figsize=(max(9, 2.1 * len(common)), 5.2))
    series = [
        ("Val mAP50", [val_rows[k]["mAP50"] for k in common], "#93C5FD"),
        ("Val mAP50-95", [val_rows[k]["mAP50-95"] for k in common], "#1D4ED8"),
        ("Test mAP50", [test_rows[k]["mAP50"] for k in common], "#FCA5A5"),
        ("Test mAP50-95", [test_rows[k]["mAP50-95"] for k in common], "#B91C1C"),
    ]
    for i, (label, vals, color) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(common)
    ax.set_ylabel("mAP")
    ax.set_title("Structural experiments on VisDrone2019-DET (identical input resolution & training budget)")
    ax.legend(ncol=4, loc="upper left")
    ax.set_ylim(0, max(max(s[1]) for s in series) * 1.25)
    save(fig, out / "fig1_map_comparison.png")

    # Fig 2: efficiency-accuracy tradeoff (test mAP50-95 vs params and GFLOPs)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, metric, xlabel in [(axes[0], "params_M", "Parameters (M)"), (axes[1], "GFLOPs", "GFLOPs @ imgsz")]:
        for k in common:
            r = test_rows[k]
            ax.scatter(r[metric], r["mAP50-95"], s=80, color="#1D4ED8" if k == "baseline" else "#D97706")
            ax.annotate(k, (r[metric], r["mAP50-95"]), xytext=(5, 5), textcoords="offset points", fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test-dev mAP50-95")
        ax.set_title(f"Accuracy vs {metric}")
    save(fig, out / "fig2_efficiency_accuracy.png")

    # Fig 3: size buckets
    bpath = proj / "size_buckets_test.json"
    if bpath.is_file():
        bd = json.loads(bpath.read_text(encoding="utf-8"))
        keys_b = ["tiny_<16", "small_16-32", "medium_32-96", "large_>=96"]
        labels_b = ["<16px", "16-32px", "32-96px", ">=96px"]
        runs_b = [k for k in common if k in bd]
        if runs_b:
            xb = np.arange(len(keys_b))
            w = 0.8 / len(runs_b)
            fig, ax = plt.subplots(figsize=(9, 4.8))
            for i, rn in enumerate(runs_b):
                vals = [bd[rn][kk]["recall_pct"] for kk in keys_b]
                ax.bar(xb + (i - (len(runs_b) - 1) / 2) * w, vals, w, label=rn)
            ax.set_xticks(xb)
            ax.set_xticklabels(labels_b)
            ax.set_ylabel("GT hit recall @IoU=0.5 (%)")
            ax.set_title("Size-bucket recall on test-dev (conf=0.25, measured at common imgsz)")
            ax.legend()
            save(fig, out / "fig3_size_buckets.png")

    # Fig 4: per-class delta AP50 vs baseline on test-dev
    if "baseline" in test_rows and "baseline" in test_d["per_class"]:
        base_pc = test_d["per_class"]["baseline"]
        other_runs = [k for k in common if k != "baseline"]
        if other_runs:
            classes = list(base_pc.keys())
            y = np.arange(len(classes))
            fig, ax = plt.subplots(figsize=(9.5, 5.8))
            h = 0.8 / max(len(other_runs), 1)
            for i, rn in enumerate(other_runs):
                if rn not in test_d["per_class"]:
                    continue
                deltas = [(test_d["per_class"][rn][c]["ap50"] - base_pc[c]["ap50"]) * 100 for c in classes]
                ax.barh(y + (i - (len(other_runs) - 1) / 2) * h, deltas, h, label=rn)
            ax.set_yticks(y)
            ax.set_yticklabels(classes)
            ax.axvline(0, color="black", linewidth=0.9)
            ax.set_xlabel("Delta AP50 vs baseline (percentage points)")
            ax.set_title("Per-class AP50 change vs baseline (test-dev)")
            ax.legend()
            save(fig, out / "fig4_perclass_delta_ap50.png")

    # Fig 5: training curves
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False
    for k in common:
        rc = proj / k / "results.csv"
        if rc.is_file():
            rows = list(csv.DictReader(rc.open(encoding="utf-8-sig")))
            eps = [int(float(r["epoch"])) for r in rows]
            vals = [float(r["metrics/mAP50-95(B)"]) for r in rows]
            ax.plot(eps, vals, marker="o", markersize=3, label=k)
            plotted = True
    if plotted:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Val mAP50-95")
        ax.set_title("Validation mAP50-95 training curves (identical epochs/optimizer/seed)")
        ax.legend()
        save(fig, out / "fig5_training_curves.png")
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
