"""Server-ready one-shot downloader & converter for VisDrone2019-DET.

Downloads the 3 official zips directly from HuggingFace (myn0908/Visdrone2019DET),
handles BOTH nested-folder (train/val) and flat-folder (test-dev) zip layouts,
converts labels to YOLO format (10 classes, skipping ignored regions), writes
a portable relative-path visdrone.yaml, removes raw zips, and prints stats.
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parent / "datasets" / "VisDrone"
REPO = "myn0908/Visdrone2019DET"
NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]
ZIPS = [
    ("VisDrone2019-DET-train.zip", "train"),
    ("VisDrone2019-DET-val.zip", "val"),
    ("VisDrone2019-DET-test-dev.zip", "test"),
]


def find_split_src(extract_dir: Path) -> Path:
    if (extract_dir / "images").is_dir() and (extract_dir / "annotations").is_dir():
        return extract_dir
    for ann in extract_dir.rglob("annotations"):
        if ann.is_dir() and (ann.parent / "images").is_dir():
            return ann.parent
    raise FileNotFoundError(f"Could not find images/ + annotations/ inside {extract_dir}")


def convert(src: Path, split: str) -> dict:
    dst_img = ROOT / "images" / split
    dst_lbl = ROOT / "labels" / split
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    imgs = sorted((src / "images").glob("*.jpg"))
    cls_cnt: Counter = Counter()
    total_boxes = bg_imgs = orig_lt32 = s640_lt32 = s640_lt16 = 0
    sides_640, rel_areas = [], []

    for ip in imgs:
        out_ip = dst_img / ip.name
        if not out_ip.exists():
            shutil.move(str(ip), str(out_ip))
        wi, hi = Image.open(out_ip).size
        dw, dh = 1.0 / wi, 1.0 / hi
        sc = 640.0 / max(wi, hi)

        ap = src / "annotations" / ip.with_suffix(".txt").name
        lines = []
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
                if bc * hc < 1024:
                    orig_lt32 += 1
                sw, sh = bc * sc, hc * sc
                sides_640.append((sw * sh) ** 0.5)
                rel_areas.append((bc * hc) / (wi * hi))
                if sw * sh < 1024:
                    s640_lt32 += 1
                if sw * sh < 256:
                    s640_lt16 += 1
        if not lines:
            bg_imgs += 1
        (dst_lbl / ip.with_suffix(".txt").name).write_text("".join(lines), encoding="utf-8")

    stats = {
        "images": len(imgs),
        "background_images": bg_imgs,
        "boxes": total_boxes,
        "boxes_per_image": round(total_boxes / max(len(imgs), 1), 2),
        "orig_lt32_pct": round(100.0 * orig_lt32 / max(total_boxes, 1), 2),
        "s640_lt32_pct": round(100.0 * s640_lt32 / max(total_boxes, 1), 2),
        "s640_lt16_pct": round(100.0 * s640_lt16 / max(total_boxes, 1), 2),
        "s640_side_p10_p50_p90": [round(float(x), 1) for x in np.percentile(sides_640, [10, 50, 90])] if sides_640 else [],
        "rel_area_pct_p10_p50_p90": [round(float(x) * 100, 4) for x in np.percentile(rel_areas, [10, 50, 90])] if rel_areas else [],
        "classes": {NAMES[i]: int(cls_cnt[i]) for i in range(len(NAMES))},
    }
    print(f"[{split}] {stats['images']} imgs, {stats['boxes']} boxes ({stats['boxes_per_image']}/img), "
          f"s640<32px={stats['s640_lt32_pct']}%, s640<16px={stats['s640_lt16_pct']}%")
    return stats


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    all_stats = {}
    for zname, split in ZIPS:
        if (ROOT / "images" / split).is_dir() and any((ROOT / "images" / split).glob("*.jpg")):
            print(f"[{split}] already exists, skipping.")
            continue
        t0 = time.time()
        print(f"Downloading {zname} from {REPO} ...")
        zpath = Path(hf_hub_download(repo_id=REPO, filename=zname, repo_type="dataset", local_dir=str(ROOT)))
        print(f"  done in {time.time()-t0:.1f}s ({zpath.stat().st_size/1e6:.1f} MB)")

        tmp = ROOT / f"_tmp_{split}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(tmp)
        src = find_split_src(tmp)
        all_stats[split] = convert(src, split)
        shutil.rmtree(tmp, ignore_errors=True)
        zpath.unlink(missing_ok=True)

    yaml_lines = [
        f"path: {ROOT.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for i, name in enumerate(NAMES):
        yaml_lines.append(f"  {i}: {name}")
    (ROOT / "visdrone.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    if all_stats:
        (ROOT / "dataset_stats.json").write_text(json.dumps(all_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Ready:", ROOT / "visdrone.yaml")


if __name__ == "__main__":
    main()
