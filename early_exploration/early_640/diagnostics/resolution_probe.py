import json, sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ultralytics import YOLO
data = str(ROOT / "datasets/VisDrone/visdrone.yaml")
B = str(ROOT / "runs/visdrone/baseline/weights/best.pt")
N = str(ROOT / "runs/visdrone/p2_naive/weights/best.pt")
def run(tag, ck, split, imgsz, aug=False, batch=8):
    y = YOLO(ck)
    r = y.val(data=data, split=split, imgsz=imgsz, batch=batch, workers=0, device="0", augment=aug, plots=False, verbose=False)
    d = {k: round(float(v), 4) for k, v in r.results_dict.items()
         if k in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")}
    print("RES", tag, split, imgsz, "aug" if aug else "plain", d, flush=True)
    torch.cuda.empty_cache()
    return d
def main():
    out = {}
    for sz in (960, 1024, 1280):
        out[f"baseline_val_{sz}"] = run("baseline", B, "val", sz, batch=4 if sz >= 1024 else 8)
    out["p2_naive_val_800"] = run("p2_naive", N, "val", 800)
    for sz in (800, 960):
        out[f"baseline_test_{sz}"] = run("baseline", B, "test", sz, batch=8)
    (Path(__file__).resolve().parent / "rerun_res_probe.json").write_text(json.dumps(out, indent=2))
if __name__ == "__main__":
    main()
