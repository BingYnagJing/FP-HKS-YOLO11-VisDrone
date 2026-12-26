"""Single source of truth for all structural experiments in the FP-HKS suite."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"

EXPERIMENTS = {
    "baseline": {
        "ckpt": "yolo11n.pt",
        "plan": None,
        "tag": "B0",
        "desc": "YOLO11n 原生基线（P3/P4/P5 三尺度，原生 model.load 448/499）",
        "family": "baseline",
    },
    "scale_s": {
        "ckpt": "yolo11s.pt",
        "plan": None,
        "tag": "C1",
        "desc": "YOLO11n→YOLO11s：宽度 width_multiple 0.25→0.50（深度 0.50 不变）的官方容量扩展对照（官方 yolo11s.pt 原生迁移）",
        "family": "capacity_scale",
    },
    "hks_bb4": {
        "ckpt": "yolo11n.pt",
        "plan": {2: 3, 4: 5, 6: 7, 8: 9},
        "tag": "H1",
        "desc": "FP-HKS [3,5,7,9]：四个骨干 C3k2 阶段原位包裹 HKS 残差多尺度分支（零初始化 1x1 投影）",
        "family": "fphks",
    },
    "hks_bb3": {
        "ckpt": "yolo11n.pt",
        "plan": {4: 5, 6: 7, 8: 9},
        "tag": "H2",
        "desc": "FP-HKS [5,7,9]：仅在骨干 P3/P4/P5（stride 8/16/32）阶段注入 HKS 残差分支，规避 stride-4 浅层噪声",
        "family": "fphks",
    },
    "hks_neck": {
        "ckpt": "yolo11n.pt",
        "plan": {13: 7, 16: 5, 19: 7, 22: 9},
        "tag": "H3",
        "desc": "FP-HKS-Neck：在颈部四个 C3k2 融合节点注入 HKS 分支（plan={13:7, 16:5, 19:7, 22:9}，未开展正式训练仅自检）",
        "family": "fphks",
    },
    "s_hks_bb4": {
        "ckpt": "yolo11s.pt",
        "plan": {2: 3, 4: 5, 6: 7, 8: 9},
        "tag": "S_H",
        "desc": "YOLO11s + FP-HKS [3,5,7,9]：容量扩展与 HKS 结构叠加的正交互补验证（可选）",
        "family": "capacity_plus_hks",
    },
}

# Default run queue: capacity-scale anchor first (runs right after baseline import), then custom FP-HKS ablations.
DEFAULT_RUNS = ["baseline", "scale_s", "hks_bb4", "s_hks_bb4", "hks_bb3"]


def resolve_ckpt(exp_key: str) -> Path:
    cfg = EXPERIMENTS[exp_key]
    p = WEIGHTS_DIR / cfg["ckpt"]
    if p.is_file():
        return p
    p2 = ROOT / cfg["ckpt"]
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"Missing bundled checkpoint: {p}")
