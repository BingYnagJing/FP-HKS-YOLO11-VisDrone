"""Convert official VisDrone2019-DET zips into Ultralytics YOLO format.

Follows exact Ultralytics VisDrone.yaml conversion rules:
- Skips ignored regions (row[4] == '0') and 'others' (cls outside 1..10)
- Maps VisDrone class ids 1..10 -> YOLO class ids 0..9
- Writes images/{train,val,test}, labels/{train,val,test}, and visdrone.yaml
- Prints comprehensive dataset statistics (images, boxes, class distribution,
  and box-size percentiles at 640px) for direct inclusion in the report.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent / "datasets" / "VisDrone"

NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]

SPLITS = {
    "VisDrone2019-DET-train": "train",
    "VisDrone2019-DET-val": "val",
    "VisDrone2019-DET-test-dev": "test",
}


def extract_if_needed(zip_name: str, folder_name: str) -> Path:
    zpath = ROOT / zip_name
    target = ROOT / folder_name
    if (target / "images").is_dir() and (target / "annotations").is_dir():
        return target
    if not zpath.is_file():
        raise FileNotFoundError(f"Missing {zpath}")
    print(f"Extracting {zpath.name}...")
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(ROOT)
    # Handle nested folder edge case
    if not (target / "images").is_dir():
        candidates = list(ROOT.rglob("annotations"))
        for c in candidates:
            if folder_name in str(c):
                return c.parent
    return target


def convert_split(source_dir: Path, split: str) -> dict:
    images_dir = ROOT / "images" / split
    labels_dir = ROOT / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    src_imgs = sorted((source_dir / "images").glob("*.jpg"))
    src_anns = source_dir / "annotations"

    cls_cnt: Counter = Counter()
    total_boxes = 0
    bg_imgs = 0
    sides_640 = []
    rel_areas = []
    orig_lt32 = 0
    s640_lt32 = 0
    s640_lt16 = 0

    for img_path in src_imgs:
        dst_img = images_dir / img_path.name
        if not dst_img.exists():
            shutil.move(str(img_path), str(dst_img))
        w_img, h_img = Image.open(dst_img).size
        dw, dh = 1.0 / w_img, 1.0 / h_img
        scale = 640.0 / max(w_img, h_img)

        ann_path = src_anns / img_path.with_suffix(".txt").name
        lines = []
        if ann_path.is_file():
            for raw in ann_path.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                parts = raw.split(",")
                if len(parts) < 6:
                    continue
                score = parts[4].strip()
                raw_cls = int(parts[5].strip())
                if score == "0" or raw_cls < 1 or raw_cls > 10:
                    continue
                x, y, bw, bh = map(float, parts[:4])
                # Clip to image boundaries
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(w_img), x + bw), min(float(h_img), y + bh)
                bw_c, bh_c = x2 - x1, y2 - y1
                if bw_c <= 1.0 or bh_c <= 1.0:
                    continue
                cls = raw_cls - 1
                cx = (x1 + x2) * 0.5 * dw
                cy = (y1 + y2) * 0.5 * dh
                wn = bw_c * dw
                hn = bh_c * dh
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}\n")
                cls_cnt[cls] += 1
                total_boxes += 1
                if bw_c * bh_c < 32 * 32:
                    orig_lt32 += 1
                sw, sh = bw_c * scale, bh_c * scale
                sides_640.append((sw * sh) ** 0.5)
                rel_areas.append((bw_c * bh_c) / (w_img * h_img))
                if sw * sh < 32 * 32:
                    s640_lt32 += 1
                if sw * sh < 16 * 16:
                    s640_lt16 += 1

        if not lines:
            bg_imgs += 1
        (labels_dir / img_path.with_suffix(".txt").name).write_text("".join(lines), encoding="utf-8")

    # Save disk space after moving images & converting labels
    shutil.rmtree(source_dir, ignore_errors=True)

    stats = {
        "images": len(src_imgs),
        "background_images": bg_imgs,
        "boxes": total_boxes,
        "boxes_per_image": round(total_boxes / max(len(src_imgs), 1), 2),
        "orig_lt32_pct": round(100.0 * orig_lt32 / max(total_boxes, 1), 2),
        "s640_lt32_pct": round(100.0 * s640_lt32 / max(total_boxes, 1), 2),
        "s640_lt16_pct": round(100.0 * s640_lt16 / max(total_boxes, 1), 2),
        "s640_side_p10_p50_p90": [round(float(x), 1) for x in np.percentile(sides_640, [10, 50, 90])] if sides_640 else [],
        "rel_area_pct_p10_p50_p90": [round(float(x) * 100, 4) for x in np.percentile(rel_areas, [10, 50, 90])] if rel_areas else [],
        "classes": {NAMES[i]: int(cls_cnt[i]) for i in range(len(NAMES))},
    }
    print(f"[{split}] {stats['images']} imgs, {stats['boxes']} boxes ({stats['boxes_per_image']}/img), "
          f"bg={bg_imgs}, s640<32px={stats['s640_lt32_pct']}%, s640<16px={stats['s640_lt16_pct']}%")
    return stats


def main():
    all_stats = {}
    for folder, split in SPLITS.items():
        zname = f"{folder}.zip"
        if (ROOT / "images" / split).is_dir() and any((ROOT / "images" / split).glob("*.jpg")):
            print(f"[{split}] already converted, skipping.")
            continue
        if not (ROOT / zname).is_file() and not (ROOT / folder / "images").is_dir():
            print(f"[{split}] zip not present yet ({zname}), skipping.")
            continue
        src = extract_if_needed(zname, folder)
        all_stats[split] = convert_split(src, split)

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
        (ROOT / "dataset_stats.json").write_text(
            json.dumps(all_stats, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print("Wrote", ROOT / "visdrone.yaml")


if __name__ == "__main__":
    main()
