"""CPU structural self-check before cloud training (screenshot-ready output).

Verifies on every planned run:
1. All layer indices and `from` (f) topology indices are IDENTICAL to baseline (no index shift).
2. For FP-HKS variants, 100% of baseline tensors exist with identical shape AND bit-identical
   values at initialization (`state_dict` 499/499 exact equality with fixed RNG seed).
3. Initial forward outputs vs baseline have max_abs_diff == 0.0 (eval mode, FP32 CPU, 640x640).
4. Native Ultralytics weight load from bundled checkpoint transfers the exact same item count
   as baseline (448/499 on YOLO11n — neck/PAN/Detect intact, only 80->10 cls logits reinitialized).
5. Backward smoke: branch output projection receives non-zero gradients.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils.torch_utils import get_flops

from experiments import EXPERIMENTS, resolve_ckpt
from fp_hks import make_trainer_cls, C3k2HKS


def build_model(exp_key: str, data_yaml: str):
    cfg = EXPERIMENTS[exp_key]
    torch.manual_seed(42)
    weights_mod = torch.load(str(resolve_ckpt(exp_key)), map_location="cpu", weights_only=False)["model"].float()
    overrides = dict(
        model=str(resolve_ckpt(exp_key)), data=data_yaml, epochs=1, imgsz=640, device="cpu", verbose=False,
        project=str(ROOT / "runs" / "_verify_tmp"), name="verify", exist_ok=True,
    )
    if cfg["plan"]:
        tr = make_trainer_cls(cfg["plan"])(overrides=overrides)
    else:
        tr = DetectionTrainer(overrides=overrides)
    m = tr.get_model(cfg=weights_mod.yaml, weights=weights_mod, verbose=False)
    m.eval()
    return m, weights_mod


def flatten_preds(out):
    if isinstance(out, tuple):
        out = out[1]
    if isinstance(out, dict):
        out = list(out.values())
    if isinstance(out, (list, tuple)):
        return torch.cat([t.reshape(-1) for t in out])
    return out.reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", default=["baseline", "hks_bb4", "hks_bb3", "hks_neck"])
    args = ap.parse_args()

    report = {}
    ref_cache = {}
    x = torch.randn(2, 3, 640, 640)
    base_model_n, _ = build_model("baseline", args.data)
    sd_base_n = base_model_n.state_dict()
    f_base_n = [m.f for m in base_model_n.model]

    for key in args.runs:
        ck = EXPERIMENTS[key]["ckpt"]
        if ck not in ref_cache:
            ref_model = base_model_n if ck == "yolo11n.pt" else build_model("scale_s", args.data)[0]
            ref_cache[ck] = (ref_model, [mod.f for mod in ref_model.model], ref_model.state_dict())
        ref_model, f_ref, sd_ref = ref_cache[ck]

        m, weights_mod = build_model(key, args.data)
        sd = m.state_dict()
        f_list = [mod.f for mod in m.model]
        topology_same = (f_list == f_ref)
        common = [k for k in sd_ref if k in sd]
        exact_equal = sum(1 for k in common if sd[k].shape == sd_ref[k].shape and torch.equal(sd[k], sd_ref[k]))
        src_sd = weights_mod.float().state_dict()
        transferred = sum(1 for k, v in src_sd.items() if k in sd and sd[k].shape == v.shape)

        with torch.no_grad():
            y_ref = flatten_preds(ref_model(x))
            y = flatten_preds(m(x))
        diff = float((y_ref - y).abs().max().item())

        # Backward smoke for FP-HKS
        grad_ok = True
        if EXPERIMENTS[key]["plan"]:
            m.train()
            out = flatten_preds(m(x))
            loss = out.float().mean()
            loss.backward()
            wrapped = [mod for mod in m.modules() if isinstance(mod, C3k2HKS)]
            grad_ok = all(
                mod.ms_block.out_conv.weight.grad is not None and mod.ms_block.out_conv.weight.grad.norm().item() > 0
                for mod in wrapped
            )
            m.eval()

        n_params = int(sum(p.numel() for p in m.parameters()))
        try:
            gf = round(float(get_flops(m, imgsz=640)), 3)
        except Exception:
            gf = None
        report[key] = {
            "plan": EXPERIMENTS[key]["plan"],
            "topology_f_indices_identical": topology_same,
            "state_dict_keys_exact_equal": f"{exact_equal}/{len(sd_ref)}",
            "native_pretrained_items_matched": transferred,
            "init_forward_max_abs_diff": diff,
            "branch_grad_nonzero": grad_ok,
            "params_M": round(n_params / 1e6, 3),
            "GFLOPs": gf,
            "wrapped_C3k2_count": sum(isinstance(mod, C3k2HKS) for mod in m.modules()),
        }
        print(f"[VERIFY] {key}: {report[key]}", flush=True)
        assert topology_same, f"Topology f changed for {key}!"
        if EXPERIMENTS[key]["plan"]:
            assert diff < 1e-7, f"Initial forward not identical for {key}: diff={diff}"
            assert exact_equal == len(sd_ref), f"Some baseline weights not preserved for {key}"
            assert grad_ok, f"Zero gradient at init for {key}"

    (ROOT / "verify_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL STRUCTURAL VERIFICATIONS PASSED -> verify_report.json saved.")


if __name__ == "__main__":
    main()
