import sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ultralytics import YOLO
from smart_loader import smart_load_pretrained
data = str(ROOT / "datasets/VisDrone/visdrone.yaml")
ckpt = str(ROOT / "weights/yolo11n.pt")

def main():
    # 1) which layers does naive transfer cover?
    yn = YOLO(str(ROOT / "configs/yolo11n-p2.yaml")); yn.load(ckpt)
    src = torch.load(ckpt, map_location="cpu", weights_only=False)["model"].float().state_dict()
    dst = yn.model.state_dict()
    matched = [k for k, v in src.items() if k in dst and dst[k].shape == v.shape]
    from collections import Counter
    print("naive matched by layer:", sorted(Counter(k.split(".")[1] for k in matched).items(), key=lambda x: int(x[0])), flush=True)

    # 2) variant: transfer backbone + topdown + Detect head, but NOT PAN (23/25/26/28)
    BB = {i: i for i in range(11)}
    yv = YOLO(str(ROOT / "configs/yolo11n-p2.yaml"))
    st = smart_load_pretrained(yv, ckpt, layer_map={**BB, 13: 13, 16: 16}, head_scale_map={1: 0, 2: 1, 3: 2}, verbose=True)
    r = yv.val(data=data, split="val", imgsz=640, batch=16, workers=0, device="0", plots=False, verbose=False)
    print("INIT_VAL smart_noPAN", {k: round(float(v), 4) for k, v in r.results_dict.items()}, flush=True)

if __name__ == "__main__":
    main()
