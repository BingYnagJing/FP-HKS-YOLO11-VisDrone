"""Autonomous end-to-end runner for the VisDrone2019-DET YOLO11 ablation suite.

Designed to run completely independently of chat sessions and preserve every
single artifact incrementally on disk:
- Skips any run that already has a completed run_meta.json + weights/best.pt
- Logs live status to runs/visdrone/PROGRESS.md after every run
- Evaluates on val and test-dev immediately after training finishes
- Computes size-bucketed recall (tiny <16, small 16-32, medium 32-96, large >=96)
- Generates all report figures (fig1..fig5)
- Writes complete Markdown summary tables to REPORT_RESULTS.md
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "datasets" / "VisDrone" / "visdrone.yaml"
DEFAULT_PROJECT = ROOT / "runs" / "visdrone"

DEFAULT_RUNS = [
    "baseline",
    "p2_naive",
    "p2_smart",
    "p234_smart",
    "p2_dysample",
    "p2_resca",
    "p2_pro",
]


def log_progress(proj: Path, msg: str) -> None:
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    pfile = proj / "PROGRESS.md"
    with pfile.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cmd(cmd: list[str], log_file: Path | None = None) -> int:
    print(">>>", " ".join(cmd), flush=True)
    if log_file is None:
        return subprocess.run(cmd, cwd=str(ROOT)).returncode
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
    return proc.returncode


def write_results_report(proj: Path, eval_val: Path, eval_test: Path, buckets_path: Path) -> None:
    out = ROOT / "REPORT_RESULTS.md"
    lines = [
        "# VisDrone2019-DET 消融实验结果汇总",
        "",
        f"更新时间：{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    for label, d in (("Test-dev (1,610 imgs / 75,101 boxes)", eval_test), ("Val (548 imgs / 38,759 boxes)", eval_val)):
        md = d / "summary.md"
        if md.is_file():
            lines += [f"## {label}", "", md.read_text(encoding="utf-8").strip(), ""]
    if buckets_path.is_file():
        b = json.loads(buckets_path.read_text(encoding="utf-8"))
        lines += [
            "## 尺寸分档召回率 Recall@IoU=0.5 (640px, conf=0.25, test-dev)",
            "",
            "| run | tiny (<16px) | small (16-32px) | medium (32-96px) | large (>=96px) |",
            "| --- | --- | --- | --- | --- |",
        ]
        for rn, d in b.items():
            lines.append(
                f"| {rn} | {d['tiny_<16']['recall_pct']}% | {d['small_16-32']['recall_pct']}% | "
                f"{d['medium_32-96']['recall_pct']}% | {d['large_>=96']['recall_pct']}% |"
            )
        lines.append("")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project", default=str(DEFAULT_PROJECT))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--optimizer", choices=["SGD", "AdamW"], default="SGD")
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    p.add_argument("--skip-buckets", action="store_true")
    args = p.parse_args()

    proj = Path(args.project)
    proj.mkdir(parents=True, exist_ok=True)
    log_dir = proj / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    log_progress(proj, f"START suite: runs={args.runs}, epochs={args.epochs}, batch={args.batch}, imgsz={args.imgsz}, opt={args.optimizer}")

    eval_val = proj / "eval_val"
    eval_test = proj / "eval_test"
    buckets_path = proj / "size_buckets_test.json"
    fig_dir = ROOT / "figures"

    def post_process(runs_done, tag):
        """Evaluate + bucket analysis + figures + REPORT for every run finished so far.

        Called after EACH training run so a session that dies mid-suite still leaves
        complete eval tables/figures for whatever finished.
        """
        log_progress(proj, f"EVAL val on {runs_done}")
        run_cmd([
            py, str(ROOT / "evaluate_suite.py"),
            "--project", str(proj), "--data", str(DATA_YAML), "--split", "val",
            "--runs", *runs_done, "--imgsz", str(args.imgsz), "--batch", str(args.batch),
            "--out", str(eval_val),
        ], log_dir / f"eval_val_{tag}.log")

        log_progress(proj, f"EVAL test-dev on {runs_done}")
        run_cmd([
            py, str(ROOT / "evaluate_suite.py"),
            "--project", str(proj), "--data", str(DATA_YAML), "--split", "test",
            "--runs", *runs_done, "--imgsz", str(args.imgsz), "--batch", str(args.batch),
            "--out", str(eval_test),
        ], log_dir / f"eval_test_{tag}.log")

        if not args.skip_buckets:
            log_progress(proj, "SIZE BUCKET recall analysis on test-dev")
            run_cmd([
                py, str(ROOT / "analyze_size_buckets.py"),
                "--project", str(proj),
                "--img-dir", str(ROOT / "datasets" / "VisDrone" / "images" / "test"),
                "--lbl-dir", str(ROOT / "datasets" / "VisDrone" / "labels" / "test"),
                "--runs", *runs_done, "--out", str(buckets_path), "--conf", "0.25",
            ], log_dir / f"size_buckets_{tag}.log")

        log_progress(proj, "GENERATING report figures")
        run_cmd([
            py, str(ROOT / "make_report_figures.py"),
            "--project", str(proj), "--eval-dir", str(eval_test), "--out", str(fig_dir),
            "--runs", *runs_done, "--split-label", "test-dev",
        ], log_dir / f"make_figures_{tag}.log")

        write_results_report(proj, eval_val, eval_test, buckets_path)
        log_progress(proj, f"REPORT UPDATED after {tag} ({len(runs_done)} run(s))")

    completed = []
    for exp in args.runs:
        run_dir = proj / exp
        meta = run_dir / "run_meta.json"
        best_pt = run_dir / "weights" / "best.pt"
        if meta.is_file() and best_pt.is_file():
            log_progress(proj, f"SKIP {exp} (already completed)")
            completed.append(exp)
            continue

        log_progress(proj, f"TRAIN START {exp}")
        cmd = [
            py, str(ROOT / "train_experiment.py"),
            "--experiment", exp,
            "--data", str(DATA_YAML),
            "--project", str(proj),
            "--name", exp,
            "--epochs", str(args.epochs),
            "--batch", str(args.batch),
            "--imgsz", str(args.imgsz),
            "--workers", str(args.workers),
            "--optimizer", args.optimizer,
            "--patience", str(args.patience),
            "--exist-ok",
        ]
        if (run_dir / "weights" / "last.pt").is_file() and not meta.is_file():
            cmd.append("--resume")

        rc = run_cmd(cmd, log_dir / f"{exp}.log")
        if rc != 0:
            log_progress(proj, f"TRAIN FAILED {exp} (rc={rc}), see logs/{exp}.log")
            continue
        log_progress(proj, f"TRAIN DONE {exp}")
        completed.append(exp)

        # Incremental quick val snapshot in PROGRESS.md
        rcsv = run_dir / "results.csv"
        if rcsv.is_file():
            with rcsv.open(encoding="utf-8-sig") as f:
                rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(f)]
            if rows:
                best = max(rows, key=lambda r: r["metrics/mAP50-95(B)"])
                log_progress(
                    proj,
                    f"  BEST {exp} @ep{int(best['epoch'])}: "
                    f"P={best['metrics/precision(B)']:.4f} R={best['metrics/recall(B)']:.4f} "
                    f"mAP50={best['metrics/mAP50(B)']:.4f} mAP50-95={best['metrics/mAP50-95(B)']:.4f}",
                )

        # Evaluate this run immediately (don't wait for the whole suite to finish)
        try:
            post_process(completed, exp)
        except Exception as e:  # never let reporting kill the training queue
            log_progress(proj, f"POST-PROCESS WARNING {exp}: {e}")

    if not completed:
        log_progress(proj, "No completed runs to evaluate.")
        return
    log_progress(proj, f"ALL DONE! See {ROOT / 'REPORT_RESULTS.md'} and {fig_dir}")


if __name__ == "__main__":
    main()
