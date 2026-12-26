"""Self-healing sequential runner: baseline import -> structure runs -> immediate report after each run.

- Skips finished runs (done.flag + weights/best.pt).
- Resumes interrupted runs from weights/last.pt on rerun.
- If OOM occurs, restarts that run cleanly from scratch with smaller batch (never mixes batch mid-run).
- Each run has a wall-time safety valve (default max_hours=1.75 -> stops after finishing the current
  epoch, saves best.pt/last.pt and runs final val; never touches cosine schedule horizon).
- Every finished run immediately refreshes val/test tables, size-bucket recall, figures and REPORT_RESULTS.md.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from experiments import DEFAULT_RUNS, EXPERIMENTS


def log(proj: Path, msg: str):
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with (proj / "PROGRESS.md").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_and_capture(cmd: list[str], log_file: Path, proj: Path, tag: str, monitor_interval: int = 60) -> int:
    """Stream subprocess output to log_file, print concise progress lines to console every 60s."""
    print(">>> " + " ".join(cmd), flush=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(monitor_interval)
            tail = log_file.read_text(encoding="utf-8", errors="ignore").replace("\r", "\n").splitlines()
            recent = [l.strip() for l in tail if l.strip()]
            progress_lines = [l for l in recent if "100%" in l or "%|" in l or "[budget]" in l]
            summary_lines = [l for l in recent if l.strip().startswith("all ") and "instances" not in l.lower()]
            msg = f"[monitor:{tag}] alive | last='{recent[-1][:140] if recent else ''}'"
            if summary_lines:
                msg += f" | val='{summary_lines[-1].strip()[:120]}'"
            print(msg, flush=True)
        return proc.returncode


def load_summary_rows(path: Path) -> dict:
    if path.is_file():
        d = json.loads(path.read_text(encoding="utf-8"))
        return {r["run"]: r for r in d.get("rows", [])}
    return {}


def write_report(proj: Path, imgsz: int, runs_order: list[str]) -> Path:
    val_rows = load_summary_rows(proj / "eval_val" / "summary.json")
    test_rows = load_summary_rows(proj / "eval_test" / "summary.json")
    bpath = proj / "size_buckets_test.json"
    bdata = json.loads(bpath.read_text(encoding="utf-8")) if bpath.is_file() else {}
    comp = {}
    base_v = val_rows.get("baseline")
    base_t = test_rows.get("baseline")

    lines = [
        "# FP-HKS 结构改进实验结果汇总（VisDrone2019-DET）",
        "",
        f"更新时间：{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"统一协议：imgsz={imgsz}（训练与评测一致）、40 epochs（默认不限时）、AdamW(lr0=1e-3, nbs=64, cos_lr)、seed=42、原生 model.load；各组实际 batch 见详细表（若 OOM 降 batch 会如实标出）。",
        "主判据：`val mAP50-95`（验证集选结构），`test-dev` 作为最终确认同时如实报告。",
        "",
        "## 1. 核心指标与相对基线增量",
        "",
    ]
    if base_v and base_t:
        header = "| run | batch | val mAP50 | val mAP50-95 | Δval50 (pt) | Δval50-95 (pt) | test mAP50 | test mAP50-95 | Δtest50 (pt) | Δtest50-95 (pt) | val&test 双正 | 训练时长(min) | 限时停止 |"
        lines += [header, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
        for rn in runs_order:
            if rn not in test_rows or rn not in val_rows:
                continue
            v, t = val_rows[rn], test_rows[rn]
            dv50 = (v["mAP50"] - base_v["mAP50"]) * 100
            dv95 = (v["mAP50-95"] - base_v["mAP50-95"]) * 100
            dt50 = (t["mAP50"] - base_t["mAP50"]) * 100
            dt95 = (t["mAP50-95"] - base_t["mAP50-95"]) * 100
            both_pos = (dv95 > 0 and dt95 > 0)
            comp[rn] = {
                "d_val_mAP50_pt": round(dv50, 3), "d_val_mAP50_95_pt": round(dv95, 3),
                "d_test_mAP50_pt": round(dt50, 3), "d_test_mAP50_95_pt": round(dt95, 3),
                "both_val_and_test_mAP5095_positive": both_pos,
                "batch": t.get("batch"), "train_min": t.get("train_min"), "time_budget_stopped": t.get("time_budget_stopped"),
            }
            lines.append(
                f"| {rn} | {t.get('batch')} | {v['mAP50']:.4f} | {v['mAP50-95']:.4f} | {dv50:+.2f} | {dv95:+.2f} | "
                f"{t['mAP50']:.4f} | {t['mAP50-95']:.4f} | {dt50:+.2f} | {dt95:+.2f} | {'YES' if both_pos else '—'} | "
                f"{t.get('train_min')} | {t.get('time_budget_stopped')} |"
            )
        winners = [k for k, v in comp.items() if k != "baseline" and v["both_val_and_test_mAP5095_positive"]]
        lines += ["", f"**双口径（val & test-dev）mAP50-95 同时正增长的组别：{winners if winners else '（当前已完成组暂未出现双正组，继续等后续队列）'}**", ""]

    # Detailed summary.md tables already written by evaluate_suite.py
    for label, md in (("Val 详细表（P/R/mAP/参数/GFLOPs/延迟/FPS）", proj / "eval_val" / "summary.md"),
                      ("Test-dev 详细表", proj / "eval_test" / "summary.md")):
        if md.is_file():
            lines += [f"## 2. {label}", "", md.read_text(encoding="utf-8").strip(), ""]

    if bdata:
        lines += [
            f"## 3. 尺寸分档 GT 命中召回（conf=0.25, IoU=0.5, imgsz={imgsz}）与误检负担",
            "",
            "| run | tiny <16px | small 16-32px | medium 32-96px | large ≥96px | 平均每图预测框数 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for rn in runs_order:
            if rn in bdata:
                d = bdata[rn]
                lines.append(
                    f"| {rn} | {d['tiny_<16']['recall_pct']}% | {d['small_16-32']['recall_pct']}% | "
                    f"{d['medium_32-96']['recall_pct']}% | {d['large_>=96']['recall_pct']}% | {d['_summary']['preds_per_img']} |"
                )
        lines.append("")

    # Initial-state and structural equivalence evidence
    iv = ROOT / "init_val_summary.json"
    vr = ROOT / "verify_report.json"
    if iv.is_file() or vr.is_file():
        lines += ["## 4. 初始化与拓扑保持自检（零训练证据）", ""]
        if vr.is_file():
            vd = json.loads(vr.read_text(encoding="utf-8"))
            lines += ["| run | 拓扑 f 索引不变 | 与基线精确相等张量 | 原生迁移张量数 | 初始前向最大误差 | 参数量 M | GFLOPs |",
                      "|---|---|---|---|---:|---:|---:|"]
            for k, d in vd.items():
                lines.append(
                    f"| {k} | {d['topology_f_indices_identical']} | {d['state_dict_keys_exact_equal']} | "
                    f"{d['native_pretrained_items_matched']} | {d['init_forward_max_abs_diff']} | {d['params_M']} | {d['GFLOPs']} |"
                )
            lines.append("")
        if iv.is_file():
            idata = json.loads(iv.read_text(encoding="utf-8"))
            lines += ["| run | 同尺度参照基线 | 零训练 val mAP50 | 零训练 val mAP50-95 | 与同尺度基线初始输出误差 |", "|---|---|---:|---:|---:|"]
            for k, d in idata.items():
                lines.append(f"| {k} | {d.get('reference_baseline','baseline')} | {d['init_val_mAP50']:.6f} | {d['init_val_mAP50-95']:.6f} | {d.get('init_max_abs_diff_vs_ref', d.get('init_max_abs_diff_vs_baseline'))} |")
            lines.append("")

    out = proj / "REPORT_RESULTS.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (proj / "comparison_summary.json").write_text(json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", default=None, help="Default: runs/fphks_{imgsz} (isolated per resolution)")
    p.add_argument("--data", required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--max-hours", type=float, default=0.0, help="0 = unlimited (default); >0 soft cap in hours")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    p.add_argument("--train-baseline", action="store_true")
    p.add_argument("--skip-buckets", action="store_true")
    args = p.parse_args()
    if args.batch is None:
        args.batch = 8 if args.imgsz == 1280 else 16

    proj = Path(args.project).resolve() if args.project else (ROOT / "runs" / f"fphks_{args.imgsz}").resolve()
    proj.mkdir(parents=True, exist_ok=True)
    log_dir = proj / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    def is_done(rn: str) -> bool:
        d = proj / rn
        return (d / "done.flag").is_file() and (d / "weights" / "best.pt").is_file() and (d / "run_meta.json").is_file()

    def post_process(completed, tag):
        log(proj, f"POST-PROCESS refresh tables/figures for {completed} ({tag})")
        eval_batch = 8 if args.imgsz >= 1280 else min(16, args.batch)
        for split, outname in (("val", "eval_val"), ("test", "eval_test")):
            subprocess.run([
                py, str(ROOT / "evaluate_suite.py"),
                "--project", str(proj), "--data", args.data, "--split", split,
                "--runs", *completed, "--imgsz", str(args.imgsz), "--batch", str(eval_batch), "--out", str(proj / outname),
            ], cwd=str(ROOT), check=False)
        if not args.skip_buckets:
            # Find dataset root from pointer yaml
            import yaml
            yc = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
            ds_root = Path(yc["path"])
            sub = "test"
            subprocess.run([
                py, str(ROOT / "analyze_size_buckets.py"),
                "--project", str(proj), "--img-dir", str(ds_root / "images" / sub),
                "--lbl-dir", str(ds_root / "labels" / sub), "--runs", *completed,
                "--out", str(proj / "size_buckets_test.json"), "--imgsz", str(args.imgsz),
            ], cwd=str(ROOT), check=False)
        subprocess.run([py, str(ROOT / "make_figures.py"), "--project", str(proj), "--out", str(proj / "figures")], cwd=str(ROOT), check=False)
        write_report(proj, args.imgsz, args.runs)
        log(proj, f"REPORT_RESULTS.md updated after {tag}")

    log(proj, f"SUITE START runs={args.runs} epochs={args.epochs} imgsz={args.imgsz} batch={args.batch} max_hours={args.max_hours}")
    completed = [rn for rn in args.runs if is_done(rn)]
    if completed:
        log(proj, f"Already completed (will SKIP): {completed}")

    for exp in args.runs:
        if exp not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment {exp}, choose from {list(EXPERIMENTS)}")
        if exp == "baseline" and not args.train_baseline:
            if not is_done("baseline"):
                log(proj, f"Try importing authentic bundled baseline (imgsz={args.imgsz}, batch={args.batch})")
                rc_imp = subprocess.run([
                    py, str(ROOT / "import_baseline.py"), "--project", str(proj),
                    "--imgsz", str(args.imgsz), "--batch", str(args.batch),
                ], check=False).returncode
                if rc_imp != 0:
                    log(proj, "No matching bundled baseline for this (imgsz, batch) -> train baseline from scratch for strict fairness.")
            if is_done("baseline"):
                if "baseline" not in completed:
                    completed.append("baseline")
                try:
                    post_process(completed, "import_baseline")
                except Exception as e:
                    log(proj, f"post-process warning: {e}")
                continue
            log(proj, "Proceeding to TRAIN baseline from scratch with current protocol.")

        if is_done(exp):
            log(proj, f"SKIP {exp} (already completed)")
            continue

        run_dir = proj / exp
        batch = args.batch
        rc = 1
        for attempt in range(3):
            log(proj, f"TRAIN START {exp} (batch={batch}, attempt={attempt+1})")
            cmd = [
                py, str(ROOT / "train_experiment.py"),
                "--experiment", exp, "--data", args.data, "--project", str(proj), "--name", exp,
                "--epochs", str(args.epochs), "--batch", str(batch), "--imgsz", str(args.imgsz),
                "--workers", str(args.workers), "--patience", str(args.patience),
                "--max-hours", str(args.max_hours), "--seed", str(args.seed), "--exist-ok",
            ]
            last_pt = run_dir / "weights" / "last.pt"
            if last_pt.is_file() and not is_done(exp):
                cmd.append("--resume")
                log(proj, f"  -> resume from existing last.pt for {exp}")
            rc = run_and_capture(cmd, log_dir / f"{exp}.log", proj, exp)
            if rc == 0 and (run_dir / "done.flag").is_file():
                break
            tail = (log_dir / f"{exp}.log").read_text(encoding="utf-8", errors="ignore")[-8000:].lower()
            if "out of memory" in tail and batch > 4:
                new_batch = max(4, batch // 2)
                log(proj, f"OOM in {exp} at batch={batch} -> clean restart from scratch at batch={new_batch} (no mixed-batch run)")
                shutil.rmtree(run_dir, ignore_errors=True)
                batch = new_batch
                continue
            log(proj, f"TRAIN FAILED {exp} rc={rc}; rerun `bash run_server.sh` to resume.")
            break

        if rc == 0 and is_done(exp):
            log(proj, f"TRAIN DONE {exp}")
            if exp not in completed:
                completed.append(exp)
            rcsv = run_dir / "results.csv"
            if rcsv.is_file():
                rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(rcsv.open(encoding="utf-8-sig"))]
                if rows:
                    best = max(rows, key=lambda r: r["metrics/mAP50-95(B)"])
                    log(proj, f"  BEST {exp} @ep{int(best['epoch'])}: P={best['metrics/precision(B)']:.4f} R={best['metrics/recall(B)']:.4f} mAP50={best['metrics/mAP50(B)']:.4f} mAP50-95={best['metrics/mAP50-95(B)']:.4f}")
            try:
                post_process(completed, exp)
            except Exception as e:
                log(proj, f"POST-PROCESS WARNING {exp}: {e}")
        else:
            log(proj, f"SKIP post-process for failed {exp}; moving to next queued run.")

    if completed:
        try:
            post_process(completed, "final")
        except Exception as e:
            log(proj, f"FINAL POST-PROCESS WARNING: {e}")
    log(proj, f"ALL QUEUE FINISHED -> {proj / 'REPORT_RESULTS.md'}")


if __name__ == "__main__":
    main()
