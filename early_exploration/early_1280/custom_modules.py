"""Improved, properly-initialized custom modules for YOLO11 ablation experiments.

Custom modules for early P2 / attention / upsampling ablations:
1. DySample: Official-style LP point-sampling dynamic upsampler with near-zero
   offset initialization (normal(0, 0.001) + static/dynamic scope), plus fp32
   grid_sample for AMP stability. Starts as exact bilinear upsampling at step 0.
2. ResCoordAtt: Coordinate Attention (Hou et al., CVPR 2021) wrapped with a
   learnable residual gate alpha initialized to 0.0, so at step 0 it is an
   exact identity map and never disrupts pretrained backbone/neck features.
3. ResCBAM: Fixed CBAM with reduction=8 (avoiding extreme hidden=2 bottleneck
   at 32ch P2) and a zero-initialized residual gate alpha for safe transfer.
4. BiFPN_Concat2: Fast normalized weighted concatenation (EfficientDet-style)
   with learnable non-negative branch weights initialized equally.
5. SPDConv: Space-to-Depth non-strided convolution for small-object downsampling.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DySample(nn.Module):
    """Lightweight dynamic point-sampling upsampler (LP style, zero-centered init).

    Inspired by Liu et al., 'Learning to Upsample by Learning to Sample' (ICCV 2023).
    At initialization, offsets are ~0, so output matches bilinear interpolation.
    """

    def __init__(
        self,
        in_channels: int,
        scale: int = 2,
        groups: int = 4,
        dyscope: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.scale = int(scale)
        # Ensure groups divides in_channels cleanly
        g = int(groups)
        while self.in_channels % g != 0 and g > 1:
            g -= 1
        self.groups = g
        self.dyscope = dyscope

        out_channels = 2 * self.groups * (self.scale ** 2)
        self.offset = nn.Conv2d(self.in_channels, out_channels, kernel_size=1)
        # Near-zero init -> start from clean bilinear grid
        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.offset.bias)

        if self.dyscope:
            self.scope = nn.Conv2d(self.in_channels, out_channels, kernel_size=1)
            nn.init.zeros_(self.scope.weight)
            nn.init.zeros_(self.scope.bias)

        # Fixed sub-pixel initial offset grid (scale^2 positions inside each cell)
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        init_pos = torch.stack(torch.meshgrid(h, h, indexing="ij")).transpose(1, 2).repeat(1, self.groups, 1)
        init_pos = init_pos.reshape(1, -1, 1, 1)
        self.register_buffer("init_pos", init_pos)

    def _sample(self, x: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        scale = self.scale
        g = self.groups
        # offset: (B, 2*g*s^2, H, W) -> (B*g, 2, s*H, s*W)
        offset = offset.view(b, 2, -1, h, w)
        # pixel-shuffle each (dx, dy) group
        coords_h = torch.arange(h, device=x.device, dtype=torch.float32) + 0.5
        coords_w = torch.arange(w, device=x.device, dtype=torch.float32) + 0.5
        coords = torch.stack(torch.meshgrid(coords_w, coords_h, indexing="xy"), dim=0)  # (2, H, W)
        coords = coords.view(1, 2, 1, h, w)

        normalizer = torch.tensor([w, h], device=x.device, dtype=torch.float32).view(1, 2, 1, 1, 1)
        offset_f = offset.float()
        # Offset is in pixel units; init_pos shifts sub-pixel sampling locations
        sample_coords = 2.0 * (coords + offset_f) / normalizer - 1.0  # (B, 2, g*s^2, H, W)
        sample_coords = F.pixel_shuffle(sample_coords.view(b, -1, h, w), scale)  # (B, 2*g, s*H, s*W)
        sample_coords = sample_coords.view(b, 2, g, scale * h, scale * w).permute(0, 2, 3, 4, 1).contiguous()
        sample_coords = sample_coords.view(b * g, scale * h, scale * w, 2)

        x_f = x.float().contiguous().view(b * g, c // g, h, w)
        out = F.grid_sample(
            x_f,
            sample_coords,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return out.view(b, c, scale * h, scale * w).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dyscope:
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        return self._sample(x, offset)


class ResCoordAtt(nn.Module):
    """Residual-gated Coordinate Attention (identity at step 0).

    Encodes long-range directional context along H and W axes separately,
    preserving precise positional cues crucial for small/dense object detection.
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        channels = int(channels)
        mid = max(8, channels // int(reduction))
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1)
        # Learnable residual gate: exact identity at initialization
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)  # (B, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # (B, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)  # (B, C, H+W, 1)
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(y_h).sigmoid()
        a_w = self.conv_w(y_w).sigmoid()
        out = x * a_h * a_w
        return x + self.alpha * (out - x)


class ResCBAM(nn.Module):
    """Fixed CBAM with reduction=8 and zero-initialized residual gate alpha."""

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7):
        super().__init__()
        channels = int(channels)
        hidden = max(channels // int(reduction), 8)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        c_gate = torch.sigmoid(self.channel_mlp(avg) + self.channel_mlp(mx))
        feat = x * c_gate

        avg_map = torch.mean(feat, dim=1, keepdim=True)
        max_map = torch.amax(feat, dim=1, keepdim=True)
        s_gate = torch.sigmoid(self.spatial_conv(torch.cat((avg_map, max_map), dim=1)))
        out = feat * s_gate
        return x + self.alpha * (out - x)


class BiFPN_Concat2(nn.Module):
    """Fast normalized weighted concatenation of 2 feature maps (EfficientDet-style)."""

    def __init__(self, dimension: int = 1):
        super().__init__()
        self.d = int(dimension)
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.epsilon = 1e-4

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        w = F.relu(self.w)
        weight = w / (torch.sum(w, dim=0) + self.epsilon)
        # Scale by 2 so at init (weight=[0.5, 0.5]) magnitudes match standard Concat!
        return torch.cat([weight[0] * 2.0 * x[0], weight[1] * 2.0 * x[1]], dim=self.d)


class SPDConv(nn.Module):
    """Space-to-Depth non-strided downsampling convolution (Sunkara & Luo, ECML 2022)."""

    def __init__(self, c1: int, c2: int, k: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c1 * 4, c2, kernel_size=k, stride=1, padding=k // 2, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_spd = torch.cat(
            [
                x[..., ::2, ::2],
                x[..., 1::2, ::2],
                x[..., ::2, 1::2],
                x[..., 1::2, 1::2],
            ],
            dim=1,
        )
        return self.conv(x_spd)


def register_custom_modules() -> None:
    """Register all custom modules into Ultralytics YAML parser namespace.

    Also patches parse_model so BiFPN_Concat2 computes output channels as
    sum(ch[x] for x in f), matching built-in Concat.
    """
    import ultralytics.nn.tasks as tasks

    for cls in (DySample, ResCoordAtt, ResCBAM, BiFPN_Concat2, SPDConv):
        setattr(tasks, cls.__name__, cls)

    # Guard against double-patching
    if getattr(tasks, "_detection_ablation_patched", False):
        return

    _orig_parse_model = tasks.parse_model

    def _patched_parse_model(d, ch, verbose=True):
        # Temporarily swap BiFPN_Concat2 -> Concat during YAML parsing so c2 = sum(ch[x]),
        # then replace those Concat instances back with BiFPN_Concat2 modules.
        import copy

        d_copy = copy.deepcopy(d)
        swap_indices = []
        n_backbone = len(d_copy.get("backbone", []))
        for section, offset in (("backbone", 0), ("head", n_backbone)):
            for i, layer in enumerate(d_copy.get(section, [])):
                if layer[2] == "BiFPN_Concat2":
                    layer[2] = "Concat"
                    swap_indices.append(offset + i)

        model, save = _orig_parse_model(d_copy, ch, verbose=verbose)
        for idx in swap_indices:
            old = model[idx]
            new = BiFPN_Concat2(dimension=getattr(old, "d", 1))
            new.i, new.f, new.type, new.np = old.i, old.f, "BiFPN_Concat2", sum(p.numel() for p in new.parameters())
            model[idx] = new
        return model, save

    tasks.parse_model = _patched_parse_model
    tasks._detection_ablation_patched = True
