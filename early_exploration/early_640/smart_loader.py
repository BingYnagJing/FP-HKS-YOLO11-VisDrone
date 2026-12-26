"""Semantic pretrained weight loader for modified YOLO11 architectures.

Addresses the weight-transfer failure mode where inserting a P2 branch or attention
modules shifted neck layer indices and changed the Detect head from 3 -> 4 scales,
causing Ultralytics' naive model.load() to drop ~50% of pretrained weights
(1.1M+ parameters in bottom-up PAN + Detect box/DFL head started random!).
"""

from __future__ import annotations

from pathlib import Path
import torch


def smart_load_pretrained(
    model,
    ckpt_path: str | Path,
    layer_map: dict[int, int] | None = None,
    head_scale_map: dict[int, int] | None = None,
    verbose: bool = True,
) -> dict[str, int | float]:
    """Load pretrained YOLO11n weights using semantic layer & Detect-scale mapping.

    Args:
        model: Ultralytics YOLO wrapper (after YAML build).
        ckpt_path: Path to pretrained yolo11n.pt.
        layer_map: Mapping {dst_layer_idx: src_layer_idx} for non-Detect layers.
                   If None, falls back to identity mapping where shapes match.
        head_scale_map: Mapping {dst_detect_scale_idx: src_detect_scale_idx} for
                        Detect.cv2 (box regression) and Detect.cv3 (cls convs).
    """
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    src_model = ckpt["model"].float()
    src_sd = src_model.state_dict()
    dst_sd = model.model.state_dict()

    src_head_idx = len(src_model.model) - 1
    dst_head_idx = len(model.model.model) - 1

    new_sd = {}
    transferred = 0
    transferred_params = 0
    total_params = sum(v.numel() for v in dst_sd.values() if v.is_floating_point())

    # 1. Non-Detect layers via semantic layer_map
    if layer_map is None:
        layer_map = {i: i for i in range(min(src_head_idx, dst_head_idx))}

    for dst_k, dst_v in dst_sd.items():
        parts = dst_k.split(".")
        if len(parts) >= 2 and parts[0] == "model" and parts[1].isdigit():
            dst_i = int(parts[1])
            rest = ".".join(parts[2:])
            if dst_i == dst_head_idx:
                # Handle Detect head separately via head_scale_map
                if rest.startswith("dfl."):
                    src_k = f"model.{src_head_idx}.{rest}"
                    if src_k in src_sd and src_sd[src_k].shape == dst_v.shape:
                        new_sd[dst_k] = src_sd[src_k]
                        transferred += 1
                        transferred_params += dst_v.numel()
                elif head_scale_map and (rest.startswith("cv2.") or rest.startswith("cv3.")):
                    sub = rest.split(".")
                    if len(sub) >= 3 and sub[1].isdigit():
                        dst_s = int(sub[1])
                        if dst_s in head_scale_map:
                            src_s = head_scale_map[dst_s]
                            src_k = f"model.{src_head_idx}.{sub[0]}.{src_s}." + ".".join(sub[2:])
                            if src_k in src_sd and src_sd[src_k].shape == dst_v.shape:
                                new_sd[dst_k] = src_sd[src_k]
                                transferred += 1
                                transferred_params += dst_v.numel()
            elif dst_i in layer_map:
                src_i = layer_map[dst_i]
                src_k = f"model.{src_i}.{rest}"
                if src_k in src_sd and src_sd[src_k].shape == dst_v.shape:
                    new_sd[dst_k] = src_sd[src_k]
                    transferred += 1
                    transferred_params += dst_v.numel()

    model.model.load_state_dict(new_sd, strict=False)
    stats = {
        "transferred_tensors": transferred,
        "total_tensors": len(dst_sd),
        "transferred_params": transferred_params,
        "total_params": total_params,
        "param_ratio": transferred_params / max(total_params, 1),
    }
    if verbose:
        print(
            f"[smart_load] Transferred {transferred}/{len(dst_sd)} tensors "
            f"({transferred_params:,}/{total_params:,} params, {100 * stats['param_ratio']:.1f}%)"
        )
    return stats
