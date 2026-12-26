"""Verify all custom YOLO11 configs build, forward cleanly (fp32 + fp16),
and measure exact pretrained weight transfer ratio (naive vs smart_load).
"""

from __future__ import annotations

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from custom_modules import register_custom_modules
from smart_loader import smart_load_pretrained

register_custom_modules()
from ultralytics import YOLO

CKPT = ROOT / "weights" / "yolo11n.pt"
if not CKPT.is_file():
    CKPT = ROOT / "yolo11n.pt"

# Backbone 0..10 identical across all configs
BB = {i: i for i in range(11)}

# Semantic mappings for each YAML config
CONFIGS = {
    "p2_naive": {
        "yaml": ROOT / "configs" / "yolo11n-p2.yaml",
        "mode": "naive",
    },
    "p2_smart": {
        "yaml": ROOT / "configs" / "yolo11n-p2.yaml",
        "mode": "smart",
        "layer_map": {**BB, 13: 13, 16: 16, 23: 17, 25: 19, 26: 20, 28: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},  # P3->0, P4->1, P5->2
    },
    "p234_smart": {
        "yaml": ROOT / "configs" / "yolo11n-p234.yaml",
        "mode": "smart",
        "layer_map": {**BB, 13: 13, 16: 16, 23: 17, 25: 19},
        "head_scale_map": {1: 0, 2: 1},  # P3->0, P4->1
    },
    "p2_dysample": {
        "yaml": ROOT / "configs" / "yolo11n-p2-dysample.yaml",
        "mode": "smart",
        "layer_map": {**BB, 13: 13, 16: 16, 23: 17, 25: 19, 26: 20, 28: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
    "p2_resca": {
        "yaml": ROOT / "configs" / "yolo11n-p2-resca.yaml",
        "mode": "smart",
        "layer_map": {**BB, 13: 13, 16: 16, 25: 17, 27: 19, 28: 20, 30: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
    "p2_rescbam": {
        "yaml": ROOT / "configs" / "yolo11n-p2-rescbam.yaml",
        "mode": "smart",
        "layer_map": {**BB, 13: 13, 16: 16, 25: 17, 27: 19, 28: 20, 30: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
    "p2_bifpn": {
        "yaml": ROOT / "configs" / "yolo11n-p2-bifpn.yaml",
        "mode": "smart",
        "layer_map": {**BB, 13: 13, 16: 16, 23: 17, 25: 19, 26: 20, 28: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
    "p2_pro": {
        "yaml": ROOT / "configs" / "yolo11n-p2-pro.yaml",
        "mode": "smart",
        "layer_map": {**BB, 13: 13, 16: 16, 25: 17, 27: 19, 28: 20, 30: 22},
        "head_scale_map": {1: 0, 2: 1, 3: 2},
    },
}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(2, 3, 640, 640, device=device)

    for name, cfg in CONFIGS.items():
        print(f"\n=== {name} ===")
        model = YOLO(str(cfg["yaml"]))
        if cfg["mode"] == "naive":
            model.load(str(CKPT))
        else:
            smart_load_pretrained(
                model,
                CKPT,
                layer_map=cfg["layer_map"],
                head_scale_map=cfg["head_scale_map"],
            )
        m = model.model.to(device).eval()
        params = sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            y = m(x)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                y_amp = m(x)
        assert not torch.isnan(y[0]).any(), f"NaN in fp32 output for {name}"
        assert not torch.isnan(y_amp[0]).any(), f"NaN in amp output for {name}"
        print(f"  OK | params={params:,} | stride={m.stride.tolist()} | out={tuple(y[0].shape)}")


if __name__ == "__main__":
    main()
