import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ultralytics import YOLO
data = str(ROOT / "datasets/VisDrone/visdrone.yaml")
CK = {"baseline": str(ROOT / "runs/visdrone/baseline/weights/best.pt"),
      "p2_naive": str(ROOT / "runs/visdrone/p2_naive/weights/best.pt")}
CASES = [(640, False), (640, True), (800, False), (800, True), (960, True)]
def main():
    out = {}
    for name, ck in CK.items():
        y = YOLO(ck)
        res = {}
        for imgsz, aug in (CASES if name == "baseline" else [(640, False), (640, True), (800, True)]):
            r = y.val(data=data, split="val", imgsz=imgsz, batch=8, workers=0, device="0",
                      augment=aug, plots=False, verbose=False)
            d = {k: round(float(v), 4) for k, v in r.results_dict.items()
                 if k in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")}
            res[f"imgsz{imgsz}_aug{int(aug)}"] = d
            print("TTA", name, imgsz, aug, d, flush=True)
        out[name] = res
    (Path(__file__).resolve().parent / "rerun_tta_probe.json").write_text(json.dumps(out, indent=2))
if __name__ == "__main__":
    main()
