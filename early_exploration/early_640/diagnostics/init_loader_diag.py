import sys, torch, yaml as yamlmod
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import ultralytics
from ultralytics import YOLO
data = str(ROOT / "datasets/VisDrone/visdrone.yaml")
ckpt = str(ROOT / "weights/yolo11n.pt")

def eval_model(y, tag):
    r = y.val(data=data, split="val", imgsz=640, batch=16, workers=0, device="0", plots=False, verbose=False)
    d = {k: round(float(v), 4) for k, v in r.results_dict.items()}
    print("INIT_VAL", tag, d, flush=True)

def main():
    # baseline-style init: yolo11n built for nc=10, then name+shape intersect load from COCO ckpt
    cfg_path = Path(ultralytics.__file__).parent / "cfg/models/11/yolo11.yaml"
    d = yamlmod.safe_load(open(cfg_path, encoding="utf-8")); d["nc"] = 10
    tmpy = Path(__file__).resolve().parent / "_tmp_yolo11n_nc10.yaml"; tmpy.write_text(yamlmod.safe_dump(d))
    yb = YOLO(str(tmpy))
    csd = torch.load(ckpt, map_location="cpu", weights_only=False)["model"].float().state_dict()
    dst = yb.model.state_dict()
    matched = {k: v for k, v in csd.items() if k in dst and dst[k].shape == v.shape}
    yb.model.load_state_dict(matched, strict=False)
    print("baseline-init matched", len(matched), "of", len(dst), flush=True)

    yn = YOLO(str(ROOT / "configs/yolo11n-p2.yaml")); yn.load(ckpt)
    from smart_loader import smart_load_pretrained
    BB = {i: i for i in range(11)}
    ys = YOLO(str(ROOT / "configs/yolo11n-p2.yaml"))
    smart_load_pretrained(ys, ckpt, layer_map={**BB, 13: 13, 16: 16, 23: 17, 25: 19, 26: 20, 28: 22}, head_scale_map={1: 0, 2: 1, 3: 2})

    eval_model(yb, "baseline")
    eval_model(yn, "p2_naive")
    eval_model(ys, "p2_smart")

if __name__ == "__main__":
    main()
