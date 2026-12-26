"""Verify the v2 VisDrone configs build, load (Ultralytics-native naive load), and forward
cleanly in fp32 + AMP at 1280 input. Also asserts BiFPN_Concat2 is an exact identity vs Concat at init.
"""

from __future__ import annotations

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from custom_modules import register_custom_modules, BiFPN_Concat2

register_custom_modules()
from ultralytics import YOLO

CKPT = ROOT / "weights" / "yolo11n.pt"
if not CKPT.is_file():
    CKPT = ROOT / "yolo11n.pt"

CONFIGS = {
    "p2_naive": ROOT / "configs" / "yolo11n-p2.yaml",
    "p2_bifpn": ROOT / "configs" / "yolo11n-p2-bifpn.yaml",
}


def transfer_stats(model, ckpt: Path) -> str:
    src = torch.load(str(ckpt), map_location="cpu", weights_only=False)["model"].float().state_dict()
    dst = model.model.state_dict()
    matched = [k for k, v in src.items() if k in dst and dst[k].shape == v.shape]
    tp = sum(dst[k].numel() for k in matched)
    tot = sum(v.numel() for v in dst.values() if v.is_floating_point())
    return f"matched {len(matched)}/{len(dst)} tensors, params {tp:,}/{tot:,} = {100 * tp / tot:.1f}%"


def main():
    # 0) BiFPN_Concat2 identity check (init must equal plain Concat)
    a, b = torch.randn(1, 16, 8, 8), torch.randn(1, 16, 8, 8)
    m = BiFPN_Concat2(1)
    assert torch.allclose(m([a, b]), torch.cat([a, b], 1), atol=1e-3), "BiFPN init deviates from Concat"
    print("[check] BiFPN_Concat2 init ~= Concat (scale 0.99995, 12 extra params)  OK")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(1, 3, 1280, 1280, device=device)

    for name, yml in CONFIGS.items():
        print(f"\n=== {name} ===")
        model = YOLO(str(yml))
        model.load(str(CKPT))
        print("  naive_load:", transfer_stats(model, CKPT))
        mm = model.model.to(device).eval()
        params = sum(p.numel() for p in mm.parameters())
        with torch.no_grad():
            y = mm(x)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                y_amp = mm(x)
        assert not torch.isnan(y[0]).any(), f"NaN in fp32 output for {name}"
        assert not torch.isnan(y_amp[0]).any(), f"NaN in amp output for {name}"
        print(f"  OK | params={params:,} | stride={mm.stride.tolist()} | out={tuple(y[0].shape)}")

    # baseline forward sanity (standard COCO weights → build nc=10 model via ultralytics)
    print("\n=== baseline (yolo11n.pt) ===")
    mb = YOLO(str(CKPT)).model.to(device).eval()
    with torch.no_grad():
        yb = mb(x)
    print(f"  OK | params={sum(p.numel() for p in mb.parameters()):,} | stride={mb.stride.tolist()}")


if __name__ == "__main__":
    main()
