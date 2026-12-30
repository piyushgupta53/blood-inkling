#!/usr/bin/env python3
"""
Reproducible PyTorch reference fixture generator for `blood-inkling parity`.

Instantiates the official `transformers.models.inkling2_loop` PyTorch model
(`Inkling2LoopTextConfig` + `Inkling2LoopForCausalLM`) with a deterministic seed,
writes `config.json` and `model.safetensors`, and computes exact FP32 reference
logits for passes = 1, 2, 3 (`ref_logits_p1.bin`, `ref_logits_p2.bin`, `ref_logits_p3.bin`)
plus NVFP4 (layers 0..L-3) + MXFP8 (last 2 layers) quantized-expert reference logits
(`ref_logits_nvfp4_p3.bin`).

Usage:
    # Compact ~260 KiB fixture committed for CI (`tests/fixtures/tiny_parity`)
    python3 scripts/gen_tiny_ref.py --preset ci --out tests/fixtures/tiny_parity

    # Full 8-layer `tiny_ref` fixture (`H=128, V=500, seq=20`, ~9.7 MiB)
    python3 scripts/gen_tiny_ref.py --preset tiny --out /tmp/tiny_ref
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopTextConfig,
)

E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def f32_to_e4m3_roundtrip(x: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-style FP8 E4M3FN roundtrip matching `quant.blood`."""
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)


def nvfp4_roundtrip(w: torch.Tensor) -> torch.Tensor:
    """Exact NVFP4 (block=16, E2M1 + E4M3FN block scale + FP32 per-expert global scale) roundtrip."""
    num_exp = w.shape[0]
    out = torch.empty_like(w, dtype=torch.float32)
    for e in range(num_exp):
        mat = w[e].to(torch.float32)
        g_amax = float(mat.abs().max().item())
        g_scale = g_amax / (448.0 * 6.0) if g_amax > 1e-30 else 1.0
        blocks = mat.reshape(-1, 16)
        b_amax = blocks.abs().amax(dim=-1, keepdim=True)
        raw_s = torch.where(b_amax > 1e-30, b_amax / (6.0 * g_scale), torch.zeros_like(b_amax))
        q_s = f32_to_e4m3_roundtrip(raw_s)
        eff_s = q_s * g_scale
        normed = torch.where(eff_s > 1e-30, blocks / eff_s, torch.zeros_like(blocks))
        idx = (normed.unsqueeze(-1) - E2M1_TABLE).abs().argmin(dim=-1)
        out[e] = (E2M1_TABLE[idx] * eff_s).reshape(mat.shape)
    return out


def mxfp8_roundtrip(w: torch.Tensor) -> torch.Tensor:
    """Exact MXFP8 (block=32, E4M3FN weights + E8M0 power-of-2 block scale) roundtrip."""
    blocks = w.to(torch.float32).reshape(-1, 32)
    b_amax = blocks.abs().amax(dim=-1, keepdim=True)
    safe_ratio = (b_amax / 448.0).clamp(min=2.0**-126)
    exp = torch.ceil(torch.log2(safe_ratio)).clamp(-126.0, 127.0)
    scale = torch.where(b_amax > 1e-30, torch.pow(2.0, exp), torch.zeros_like(b_amax))
    normed = torch.where(scale > 1e-30, blocks / scale, torch.zeros_like(blocks))
    return (f32_to_e4m3_roundtrip(normed) * scale).reshape(w.shape)


def build_config_dict(preset: str) -> dict:
    if preset == "ci":
        return {
            "vocab_size": 64,
            "unpadded_vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 6,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "d_rel": 8,
            "rel_extent": 8,
            "sliding_window_size": 4,
            "log_scaling_n_floor": 4,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": [0, 1, 2, 4],
            "sconv_kernel_size": 4,
            "n_layers_per_attn_res_block": 2,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "intermediate_size": 32,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "final_logit_softcapping": 30.0,
            "eos_token_id": 1,
            "loop_config": {
                "core_start": 2,
                "core_end": 4,
                "num_passes": 3,
                "gate_rank": 16,
                "is_varloop": True,
            },
            "test_ids": [3, 17, 42, 7, 29, 11, 55, 2, 38, 19, 61, 8],
        }
    return {
        "vocab_size": 512,
        "unpadded_vocab_size": 500,
        "hidden_size": 128,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "d_rel": 8,
        "rel_extent": 16,
        "sliding_window_size": 8,
        "log_scaling_n_floor": 4,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-6,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": [0, 2, 4, 5, 6],
        "sconv_kernel_size": 4,
        "n_layers_per_attn_res_block": 2,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "intermediate_size": 64,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "final_logit_softcapping": 30.0,
        "eos_token_id": 1,
        "loop_config": {
            "core_start": 2,
            "core_end": 6,
            "num_passes": 3,
            "gate_rank": 16,
            "is_varloop": True,
        },
        "test_ids": [12, 45, 7, 301, 88, 19, 412, 3, 256, 99, 101, 202, 55, 77, 14, 28, 333, 444, 15, 62],
    }


def main():
    ap = argparse.ArgumentParser(description="Generate reproducible PyTorch reference tensors for blood-inkling.")
    ap.add_argument("--preset", choices=["ci", "tiny"], default="ci")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_config_dict(args.preset)
    lc = cfg["loop_config"]
    local_set = set(cfg["local_layer_ids"])

    torch.manual_seed(args.seed)
    tcfg = Inkling2LoopTextConfig(
        vocab_size=cfg["vocab_size"],
        unpadded_vocab_size=cfg["unpadded_vocab_size"],
        hidden_size=cfg["hidden_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"],
        swa_num_attention_heads=cfg["num_attention_heads"],
        swa_num_key_value_heads=cfg["num_key_value_heads"],
        swa_head_dim=cfg["head_dim"],
        sliding_window_size=cfg["sliding_window_size"],
        d_rel=cfg["d_rel"],
        rel_extent=cfg["rel_extent"],
        log_scaling_n_floor=cfg["log_scaling_n_floor"],
        log_scaling_alpha=cfg["log_scaling_alpha"],
        layer_types=[
            "hybrid_sliding" if i in local_set else "hybrid"
            for i in range(cfg["num_hidden_layers"])
        ],
        rms_norm_eps=cfg["rms_norm_eps"],
        conv_kernel_size=cfg["sconv_kernel_size"],
        moe_intermediate_size=cfg["intermediate_size"],
        n_routed_experts=cfg["n_routed_experts"],
        num_experts_per_tok=cfg["num_experts_per_tok"],
        route_scale=cfg["route_scale"],
        qk_l2_clip_threshold=cfg["qk_l2_clip_threshold"],
        rel_l2_clip_threshold=cfg["rel_l2_clip_threshold"],
        n_layers_per_attn_res_block=cfg["n_layers_per_attn_res_block"],
        mlp_gate_softcap=cfg["mlp_gate_softcap"],
        mlp_up_softcap=cfg["mlp_up_softcap"],
        final_logit_softcapping=cfg["final_logit_softcapping"],
        loop_layer_index_start=lc["core_start"],
        loop_layer_index_end=lc["core_end"],
        loop_num_passes=lc["num_passes"],
        loop_gate_rank=lc["gate_rank"],
        eos_token_id=cfg["eos_token_id"],
        dtype="float32",
    )

    model = Inkling2LoopForCausalLM(tcfg).to(torch.float32).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "e_score_correction_bias" in name:
                # Non-degenerate router margins so quantized-activation diagnostics don't flip on 1e-4 ties
                margins = torch.linspace(-0.8, 0.8, p.numel(), dtype=torch.float32)
                p.copy_(margins.reshape(p.shape))
            elif p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.05)
            elif "query" in name or "bias" in name or "conv1d" in name:
                torch.nn.init.normal_(p, mean=0.0, std=0.05)

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    sd = {k: v.detach().cpu().contiguous().to(torch.float32) for k, v in model.state_dict().items()}
    save_file(sd, str(out_dir / "model.safetensors"))

    input_ids = torch.tensor([cfg["test_ids"]], dtype=torch.long)
    v_unpad = cfg["unpadded_vocab_size"]

    saved_logits = {}
    with torch.no_grad():
        for passes in (1, 2, 3):
            model.config.loop_num_passes = passes
            model.model.config.loop_num_passes = passes
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[0, :, :v_unpad].contiguous().to(torch.float32).cpu().numpy()
            logits.tofile(str(out_dir / f"ref_logits_p{passes}.bin"))
            saved_logits[passes] = logits
            print(f"Wrote ref_logits_p{passes}.bin shape={logits.shape}")

        # Sanity-verify that passes=1, 2, 3 produced genuinely distinct logits!
        d12 = float(abs(saved_logits[1] - saved_logits[2]).max())
        d23 = float(abs(saved_logits[2] - saved_logits[3]).max())
        assert d12 > 1e-3 and d23 > 1e-3, f"Expected distinct pass logits, got d12={d12}, d23={d23}"
        print(f"Verified distinct pass outputs: max|p1-p2|={d12:.4f}, max|p2-p3|={d23:.4f}")

        model.config.loop_num_passes = 3
        model.model.config.loop_num_passes = 3
        n_layers = cfg["num_hidden_layers"]
        for l_idx, layer in enumerate(model.model.layers):
            is_mx = l_idx + 2 >= n_layers
            fn = mxfp8_roundtrip if is_mx else nvfp4_roundtrip
            layer.mlp.experts.gate_up_proj.copy_(fn(layer.mlp.experts.gate_up_proj))
            layer.mlp.experts.down_proj.copy_(fn(layer.mlp.experts.down_proj))
        out_nv = model(input_ids=input_ids, use_cache=False)
        logits_nv = out_nv.logits[0, :, :v_unpad].contiguous().to(torch.float32).cpu().numpy()
        logits_nv.tofile(str(out_dir / "ref_logits_nvfp4_p3.bin"))
        print(f"Wrote ref_logits_nvfp4_p3.bin shape={logits_nv.shape}")

    total_kb = sum(p.stat().st_size for p in out_dir.iterdir()) / 1024.0
    print(f"Done! Fixture directory {out_dir} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    main()
