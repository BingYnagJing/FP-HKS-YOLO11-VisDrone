"""FP-HKS: Function-Preserving Heterogeneous Kernel Selection for YOLO11.

Motivation (grounded in this project's early VisDrone P2/loader ablations and YOLO-MS):
- Adding a P2 detection head changes layer indices and feature topology: native load
  transfers only ~50% of tensors (297/593), randomizes PAN/Detect, and shifts
  recall toward <16px objects while hurting precision and medium/large AP.
- Smart prefix remapping (95% parameter migration) aligned mismatched features
  and collapsed initial model quality even further.
- Instead of inserting a new branch into the neck topology or adding a detection
  head, FP-HKS wraps existing C3k2 blocks in-place and adds a parallel MSBlock-style
  progressive multi-scale branch (YOLO-MS, TPAMI 2025) with HKS kernels [3,5,7,9]
  increasing from shallow to deep stages.
- The output projection of the MS branch is a zero-initialized 1x1 convolution
  WITHOUT a following BN, so:
    y_new = y_C3k2 + 0 = y_C3k2   (exact identity at step 0, in train and eval mode)
  while gradients w.r.t. the 1x1 projection weights are non-zero from step 1.
- Because layer indices 0..23, channels, strides, and neck/Detect keys are all
  unchanged, Ultralytics native `model.load('yolo11n.pt')` transfers the exact same
  448/499 tensors as the baseline (no custom index remapping needed).

Pure PyTorch + Ultralytics only (no mmcv / mmengine dependency).
"""

from __future__ import annotations

import copy
from typing import Dict, Optional

import torch
import torch.nn as nn

from ultralytics.nn.modules.block import C3k2
from ultralytics.nn.modules.conv import Conv
from ultralytics.models.yolo.detect import DetectionTrainer


class DWMidBlock(nn.Module):
    """MSBlock_kxk_1x1_Layer (compact, expansion=1): DW kxk + PW 1x1, BN+SiLU."""

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.dw = Conv(channels, channels, k=kernel_size, s=1, g=channels, act=True)
        self.pw = Conv(channels, channels, k=1, s=1, act=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class MSBlockLite(nn.Module):
    """YOLO-MS XS style three-branch progressive multi-scale residual block.

    Branch pattern [1, k, k] mirrors arch='C3-K3579*':
      - branch 0: Identity (after shared in_conv 1x1)
      - branch 1 (index 1 < start_branch_id=2): independent DW-k + PW-1x1
      - branch 2 (index 2 >= start_branch_id=2): input = chunk2 + out_branch1, then DW-k + PW-1x1
    This matches the author's XS configuration (`msblock_start_branch_id=2`).
    """

    def __init__(self, channels: int, kernel_size: int, mid_channels: Optional[int] = None, start_branch_id: int = 2):
        super().__init__()
        mid = mid_channels or max(16, (int(channels) // 4) // 8 * 8)
        self.channels = int(channels)
        self.mid_channels = int(mid)
        self.start_branch_id = int(start_branch_id)
        self.in_conv = Conv(channels, 3 * self.mid_channels, k=1, s=1, act=True)
        self.mid_convs = nn.ModuleList(
            [
                nn.Identity(),
                DWMidBlock(self.mid_channels, kernel_size),
                DWMidBlock(self.mid_channels, kernel_size),
            ]
        )
        # Zero-initialized linear residual projection, deliberately NO BN after it
        # (BN after zero-init conv kills gradients to pre-BN weights at step 0).
        self.out_conv = nn.Conv2d(3 * self.mid_channels, self.channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.in_conv(x)
        a, b, c = z.chunk(3, dim=1)
        ya = self.mid_convs[0](a)
        # progressive cascade from start_branch_id (0-indexed), matching official MSBlock
        yb = self.mid_convs[1](b + ya if 1 >= self.start_branch_id else b)
        yc = self.mid_convs[2](c + yb if 2 >= self.start_branch_id else c)
        return self.out_conv(torch.cat([ya, yb, yc], dim=1))


class C3k2HKS(C3k2):
    """In-place wrapper around an existing C3k2 that preserves all original keys."""

    @classmethod
    def from_c3k2(cls, old: C3k2, kernel_size: int, mid_channels: Optional[int] = None, start_branch_id: int = 2):
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        # Copy module references and plain attributes, then detach container dicts
        # so wrapping never mutates the source module's registries.
        obj.__dict__.update(old.__dict__)
        obj._parameters = old._parameters.copy()
        obj._buffers = old._buffers.copy()
        obj._modules = old._modules.copy()
        out_ch = int(old.cv2.conv.out_channels)
        obj.ms_block = MSBlockLite(out_ch, kernel_size, mid_channels=mid_channels, start_branch_id=start_branch_id)
        return obj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        return y + self.ms_block(y)


def inject_hks(det_model: nn.Module, plan: Dict[int, int], start_branch_id: int = 2) -> nn.Module:
    """Wrap selected C3k2 layers in `det_model` (DetectionModel or YOLO) with FP-HKS.

    `plan` maps module index in `model.model` (Sequential) to HKS spatial kernel size,
    e.g. {2: 3, 4: 5, 6: 7, 8: 9} for HKS [3,5,7,9] on the four backbone C3k2 stages.
    """
    seq = det_model.model if hasattr(det_model, "model") and isinstance(det_model.model, nn.Sequential) else det_model
    assert isinstance(seq, nn.Sequential), "Expected Ultralytics Sequential container"
    for idx, k in sorted(plan.items()):
        old = seq[int(idx)]
        if isinstance(old, C3k2HKS):
            continue
        if not isinstance(old, C3k2):
            raise TypeError(f"Layer {idx} is {type(old).__name__}, expected C3k2 for FP-HKS wrapping")
        wrapped = C3k2HKS.from_c3k2(old, kernel_size=int(k), start_branch_id=start_branch_id)
        wrapped.i = old.i
        wrapped.f = old.f
        wrapped.type = f"{type(old).__name__}+FP-HKS(k={k})"
        wrapped.np = sum(p.numel() for p in wrapped.parameters())
        seq[int(idx)] = wrapped
    return det_model


def make_trainer_cls(plan: Optional[Dict[int, int]] = None, start_branch_id: int = 2):
    """Build a DetectionTrainer subclass that injects FP-HKS AFTER official weight loading.

    Ultralytics `Model.train()` calls `trainer.get_model(cfg, weights)` which builds a
    fresh DetectionModel from cfg and calls `model.load(weights)`. Hooking here keeps
    the native load (448/499 items for YOLO11n, and ~89-90% for YOLO11s) and wraps
    C3k2 modules in-place without shifting any layer index or losing a single tensor.
    """
    plan_copy = copy.deepcopy(plan) if plan else None

    class HKSDetectionTrainer(DetectionTrainer):
        HKS_PLAN = plan_copy
        START_BRANCH_ID = int(start_branch_id)

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if self.HKS_PLAN:
                model = inject_hks(model, self.HKS_PLAN, start_branch_id=self.START_BRANCH_ID)
            return model

    HKSDetectionTrainer.__name__ = f"HKSDetectionTrainer_{abs(hash(str(plan_copy))) % 100000}"
    return HKSDetectionTrainer
