import sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ultralytics import YOLO
data = str(ROOT / "datasets/VisDrone/visdrone.yaml")
B = str(ROOT / "runs/visdrone/baseline/weights/best.pt")
def main():
    for sz in (1024, 1280):
        y = YOLO(B)
        r = y.val(data=data, split="test", imgsz=sz, batch=4, workers=0, device="0", plots=False, verbose=False)
        d = {k: round(float(v), 4) for k, v in r.results_dict.items()
             if k in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")}
        print("RESTEST", sz, d, flush=True)
        torch.cuda.empty_cache()
if __name__ == "__main__":
    main()
