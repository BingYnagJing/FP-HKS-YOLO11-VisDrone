"""Locate or download+convert VisDrone2019-DET (10 classes) for FP-HKS experiments.

Priority order (first complete dataset wins, zero download when already on cloud):
  1. env VISDRONE_DIR
  2. <this_pkg>/datasets/VisDrone
  3. /mnt/workspace/VisDrone_YOLO11/datasets/VisDrone (user's previous cloud dataset)
  4. /mnt/workspace/*/datasets/VisDrone
  5. /mnt/workspace/datasets/VisDrone

If not found locally, downloads the 3 official zips with `curl -L -C -` from hf-mirror
(fallback: huggingface.co), verifies zip CRC integrity via ZipFile.testzip() BEFORE
extraction (prevents the corrupt .incomplete file issue), converts labels with the
exact same rules as the project's verified script, and checks official image counts.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
LOCAL_DS = ROOT / "datasets" / "VisDrone"
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
ZIPS = [
    ("VisDrone2019-DET-train.zip", "train", 6471),
    ("VisDrone2019-DET-val.zip", "val", 548),
    ("VisDrone2019-DET-test-dev.zip", "test", 1610),
]


def write_pointer_yaml(ds_root: Path) -> Path:
    out_dir = ROOT / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    yml = out_dir / "visdrone_data.yaml"
    lines = [
        f"path: {ds_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for i, n in enumerate(NAMES):
        lines.append(f"  {i}: {n}")
    yml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yml


def split_ok(ds_root: Path, split: str, min_imgs: int) -> bool:
    im = ds_root / "images" / split
    lb = ds_root / "labels" / split
    if not im.is_dir() or not lb.is_dir():
        return False
    n_im = sum(1 for p in im.glob("*.jpg"))
    n_lb = sum(1 for p in lb.glob("*.txt"))
    return n_im >= min_imgs and n_lb >= min_imgs


def dataset_complete(ds_root: Path, strict_official=True) -> bool:
    mins = (6471, 548, 1610) if strict_official else (6000, 500, 1500)
    return all(split_ok(ds_root, s, m) for (_, s, _), m in zip(ZIPS, mins))


def find_existing() -> Path | None:
    cands = []
    if os.environ.get("VISDRONE_DIR"):
        cands.append(Path(os.environ["VISDRONE_DIR"]))
    cands.extend([
        LOCAL_DS,
        Path("/mnt/workspace/VisDrone_YOLO11/datasets/VisDrone"),
        Path("/mnt/workspace/datasets/VisDrone"),
    ])
    for pat in ("*/datasets/VisDrone", "*VisDrone*"):
        p = Path("/mnt/workspace")
        if p.is_dir():
            cands.extend(sorted(p.glob(pat)))
    for c in cands:
        if dataset_complete(c):
            return c.resolve()
    return None


def download_zip(zname: str, dst: Path) -> Path:
    urls = [
        f"https://hf-mirror.com/datasets/myn0908/Visdrone2019DET/resolve/main/{zname}",
        f"https://huggingface.co/datasets/myn0908/Visdrone2019DET/resolve/main/{zname}",
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in urls:
        for attempt in range(1, 4):
            print(f"Downloading {zname} from {url} (attempt {attempt}/3)...", flush=True)
            t0 = time.time()
            cmd = [
                "curl", "-fL", "-C", "-", "--connect-timeout", "20", "--retry", "5", "--retry-delay", "5",
                "--retry-all-errors", "-o", str(dst), url,
            ]
            rc = subprocess.run(cmd).returncode
            if rc != 0 or not dst.is_file() or dst.stat().st_size < 1_000_000:
                last_err = RuntimeError(f"curl rc={rc}")
                continue
            try:
                with zipfile.ZipFile(dst, "r") as zf:
                    bad = zf.testzip()
                if bad is not None:
                    raise zipfile.BadZipFile(f"CRC failed at {bad}")
                print(f"  OK in {time.time()-t0:.1f}s ({dst.stat().st_size/1e6:.1f} MB), CRC verified.", flush=True)
                return dst
            except Exception as e:
                last_err = e
                print(f"  Corrupt zip ({e}); deleting and re-downloading fresh.", flush=True)
                dst.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {zname}: {last_err}")


def find_split_src(extract_dir: Path) -> Path:
    if (extract_dir / "images").is_dir() and (extract_dir / "annotations").is_dir():
        return extract_dir
    for ann in extract_dir.rglob("annotations"):
        if ann.is_dir() and (ann.parent / "images").is_dir():
            return ann.parent
    raise FileNotFoundError(f"Could not find images/ + annotations/ inside {extract_dir}")


def convert(src: Path, split: str) -> dict:
    dst_img = LOCAL_DS / "images" / split
    dst_lbl = LOCAL_DS / "labels" / split
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)
    imgs = sorted((src / "images").glob("*.jpg"))
    cls_cnt: Counter = Counter()
    total_boxes = 0
    for ip in imgs:
        out_ip = dst_img / ip.name
        if not out_ip.exists():
            shutil.move(str(ip), str(out_ip))
        wi, hi = Image.open(out_ip).size
        dw, dh = 1.0 / wi, 1.0 / hi
        lines = []
        ap = src / "annotations" / ip.with_suffix(".txt").name
        if ap.is_file():
            for raw in ap.read_text(encoding="utf-8").splitlines():
                parts = raw.strip().split(",")
                if len(parts) < 6 or parts[4].strip() == "0":
                    continue
                rc = int(parts[5].strip())
                if rc < 1 or rc > 10:
                    continue
                x, y, bw, bh = map(float, parts[:4])
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(wi), x + bw), min(float(hi), y + bh)
                bc, hc = x2 - x1, y2 - y1
                if bc <= 1.0 or hc <= 1.0:
                    continue
                c = rc - 1
                lines.append(f"{c} {(x1+x2)*0.5*dw:.6f} {(y1+y2)*0.5*dh:.6f} {bc*dw:.6f} {hc*dh:.6f}\n")
                cls_cnt[c] += 1
                total_boxes += 1
        (dst_lbl / ip.with_suffix(".txt").name).write_text("".join(lines), encoding="utf-8")
    st = {"images": len(imgs), "boxes": total_boxes, "classes": {NAMES[i]: int(cls_cnt[i]) for i in range(10)}}
    print(f"[{split}] converted {st['images']} imgs / {st['boxes']} boxes", flush=True)
    return st


def main():
    found = find_existing()
    if found is not None:
        print(f"[DATA] Found existing complete VisDrone2019-DET at: {found} (zero download)", flush=True)
        yml = write_pointer_yaml(found)
        print(f"[DATA] Pointer yaml written: {yml}")
        print(str(yml))
        return

    print(f"[DATA] No existing dataset found; downloading into {LOCAL_DS} ...", flush=True)
    zip_dir = ROOT / "datasets" / "_zips"
    stats = {}
    for zname, split, expected in ZIPS:
        if split_ok(LOCAL_DS, split, expected - 5):
            print(f"[{split}] already converted locally, skipping download.")
            continue
        zp = download_zip(zname, zip_dir / zname)
        tmp = LOCAL_DS / f"_tmp_{split}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(tmp)
        src = find_split_src(tmp)
        stats[split] = convert(src, split)
        shutil.rmtree(tmp, ignore_errors=True)
        zp.unlink(missing_ok=True)

    if not dataset_complete(LOCAL_DS):
        raise RuntimeError("Converted dataset failed official image-count check (6471/548/1610).")
    if stats:
        (LOCAL_DS / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(zip_dir, ignore_errors=True)
    yml = write_pointer_yaml(LOCAL_DS)
    print(f"[DATA] Ready: {yml}")
    print(str(yml))


if __name__ == "__main__":
    main()
