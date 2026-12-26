"""Autonomous end-to-end runner for the VisDrone2019-DET YOLO11 **v2 (1280)** suite.

What changed vs the 640 suite (data-driven, see docs/PLAN_V2_1280_2026-12-23.md):
- Default project is runs/vr1280 (the old 640 results in runs/visdrone are untouched).
- Default protocol: epochs=40, batch=8, imgsz=1280, AdamW, workers=8, patience=15.
- DEFAULT_RUNS = [baseline, p2_naive, p2_bifpn]  (see train_experiment.py)
- Bucket analysis is chunked-batched (no more CUDA OOM) and uses the SAME imgsz as training.
- If a run dies with CUDA OOM, it is automatically retried with batch//2 (up to 2 times).
- Every finished run is evaluated (val+test) + bucketed + figured + reported immediately.

Preservation guarantees:
- Skips any run that already has a completed run_meta.json + weights/best.pt
- Logs live status to <project>/PROGRESS.md after every step
- Resumes an interrupted run from weights/last.pt via --resume
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "datasets" / "VisDrone" / "visdrone.yaml"
DEFAULT_PROJECT = ROOT / "runs" / "vr1280"

DEFAULT_RUNS = [
    "baseline",
    "p2_naive",
    "p2_bifpn",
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


def write_results_report(proj: Path, eval_val: Path, eval_test: Path, buckets_path: Path, imgsz: int) -> None:
    out = ROOT / "REPORT_RESULTS.md"
    lines = [
        "# VisDrone2019-DET 实验结果汇总（v2 · 1280 协议）",
        "",
        f"更新时间：{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"协议：imgsz={imgsz}，epochs/batch/opt 见 PROGRESS.md 首行；旧 640 结果在 runs/visdrone。",
        "",
    ]
    for label, d in (("Test-dev (1,610 imgs / 75,101 boxes)", eval_test), ("Val (548 imgs / 38,759 boxes)", eval_val)):
        md = d / "summary.md"
        if md.is_file():
            lines += [f"## {label}", "", md.read_text(encoding="utf-8").strip(), ""]
    if buckets_path.is_file():
        b = json.loads(buckets_path.read_text(encoding="utf-8"))
        lines += [
            f"## 尺寸分档召回率 Recall@IoU=0.5 (imgsz={imgsz}, conf=0.25, test-dev)",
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
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--optimizer", choices=["SGD", "AdamW"], default="AdamW")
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
        """Evaluate + bucket analysis + figures + REPORT for every run finished so far."""
        log_progress(proj, f"EVAL val on {runs_done}")
        run_cmd([
            py, str(ROOT / "evaluate_suite.py"),
            "--project", str(proj), "--data", str(DATA_YAML), "--split", "val",
            "--runs", *runs_done, "--imgsz", str(args.imgsz), "--batch", "8",
            "--out", str(eval_val),
        ], log_dir / f"eval_val_{tag}.log")

        log_progress(proj, f"EVAL test-dev on {runs_done}")
        run_cmd([
            py, str(ROOT / "evaluate_suite.py"),
            "--project", str(proj), "--data", str(DATA_YAML), "--split", "test",
            "--runs", *runs_done, "--imgsz", str(args.imgsz), "--batch", "8",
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
                "--imgsz", str(args.imgsz),
            ], log_dir / f"size_buckets_{tag}.log")

        log_progress(proj, "GENERATING report figures")
        run_cmd([
            py, str(ROOT / "make_report_figures.py"),
            "--project", str(proj), "--eval-dir", str(eval_test), "--out", str(fig_dir),
            "--runs", *runs_done, "--split-label", f"test-dev@{args.imgsz}",
        ], log_dir / f"make_figures_{tag}.log")

        write_results_report(proj, eval_val, eval_test, buckets_path, args.imgsz)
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

        batch = args.batch
        rc = 1
        for attempt in range(3):
            log_progress(proj, f"TRAIN START {exp} (batch={batch}, attempt={attempt + 1})")
            cmd = [
                py, str(ROOT / "train_experiment.py"),
                "--experiment", exp,
                "--data", str(DATA_YAML),
                "--project", str(proj),
                "--name", exp,
                "--epochs", str(args.epochs),
                "--batch", str(batch),
                "--imgsz", str(args.imgsz),
                "--workers", str(args.workers),
                "--optimizer", args.optimizer,
                "--patience", str(args.patience),
                "--exist-ok",
            ]
            if (run_dir / "weights" / "last.pt").is_file() and not meta.is_file():
                cmd.append("--resume")
            rc = run_cmd(cmd, log_dir / f"{exp}.log")
            if rc == 0:
                break
            txt = (log_dir / f"{exp}.log").read_text(encoding="utf-8", errors="ignore")[-6000:].lower()
            if ("out of memory" in txt or "outofmemory" in txt) and batch > 2:
                log_progress(proj, f"OOM on {exp} (batch={batch}) -> retry with batch={max(2, batch // 2)}")
                batch = max(2, batch // 2)
                shutil.rmtree(run_dir, ignore_errors=True)  # clean partial state before retry
                continue
            break
        if rc != 0:
            log_progress(proj, f"TRAIN FAILED {exp} (rc={rc}), see logs/{exp}.log")
            continue
        log_progress(proj, f"TRAIN DONE {exp}")
        completed.append(exp)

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

        try:
            post_process(completed, exp)
        except Exception as e:  # never let reporting kill the training queue
            log_progress(proj, f"POST-PROCESS WARNING {exp}: {e}")

    if not completed:
        log_progress(proj, "No completed runs to evaluate.")
        return
    # Always refresh eval/report for all completed runs at the end, so a session that died
    # inside the last run's post-processing is healed on the next start (all-SKIP pass).
    try:
        post_process(completed, "final")
    except Exception as e:
        log_progress(proj, f"FINAL POST-PROCESS WARNING: {e}")
    log_progress(proj, f"ALL DONE! See {ROOT / 'REPORT_RESULTS.md'} and {fig_dir}")


if __name__ == "__main__":
    main()
