#!/usr/bin/env python3
"""Independent validation of Blood-Inkling's real 26.4B BF16 reference against
official Hugging Face `transformers` PyTorch `Inkling2LoopForCausalLM`.

Streams only active routed NVFP4 (layers 0..19) and MXFP8 (layers 20..23) experts
from the official 19.53 GB safetensors checkpoint so peak RAM stays ~4.5 GiB,
runs official PyTorch forward pass on a real WikiText-2 prefix, writes a standard
llama-perplexity `_logits_` file, and compares Blood-Inkling against PyTorch!
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopTextConfig,
)


def _build_e4m3_table() -> np.ndarray:
    codes = np.arange(256, dtype=np.uint8)
    exponent = ((codes & 0x7F) >> 3).astype(np.int32)
    mantissa = (codes & 7).astype(np.float32)
    values = np.where(
        exponent == 0,
        np.ldexp(mantissa, -9),
        np.ldexp(1.0 + mantissa / 8.0, exponent - 7),
    )
    values = np.where(codes & 0x80, -values, values)
    values[(codes & 0x7F) == 0x7F] = np.nan
    return values.astype(np.float32)


_E4M3 = _build_e4m3_table()
_E2M1 = np.array(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=np.float32,
)


class StreamingSafetensorsExperts(nn.Module):
    """Drop-in replacement for Inkling2LoopExperts that dequantizes only routed
    experts on demand from the official safetensors file in exact FP32."""

    def __init__(self, st_handle, layer_idx: int, orig_experts: nn.Module):
        super().__init__()
        self.st = st_handle
        self.layer_idx = layer_idx
        self.num_experts = orig_experts.num_experts
        self.hidden_dim = orig_experts.hidden_dim
        self.intermediate_dim = orig_experts.intermediate_dim
        self.act_fn = orig_experts.act_fn

        p = f"model.llm.layers.{layer_idx}.mlp.experts"
        keys = set(st_handle.keys())
        self.is_nvfp4 = f"{p}.w13_weight_amax" in keys
        self.w13_sl = st_handle.get_slice(f"{p}.w13_weight")
        self.w13_sc_sl = st_handle.get_slice(f"{p}.w13_weight_scale")
        self.w2_sl = st_handle.get_slice(f"{p}.w2_weight")
        self.w2_sc_sl = st_handle.get_slice(f"{p}.w2_weight_scale")
        if self.is_nvfp4:
            self.w13_amax = st_handle.get_tensor(f"{p}.w13_weight_amax").float().numpy()
            self.w13_den = float(st_handle.get_tensor(f"{p}.w13_weight_outer_scale_denominator").float().item())
            self.w2_amax = st_handle.get_tensor(f"{p}.w2_weight_amax").float().numpy()
            self.w2_den = float(st_handle.get_tensor(f"{p}.w2_weight_outer_scale_denominator").float().item())

    def _dequant_nvfp4(self, packed_t: torch.Tensor, scale_t: torch.Tensor, amax: float, den: float) -> np.ndarray:
        packed = packed_t.view(torch.uint8).numpy()
        scales = scale_t.view(torch.uint8).numpy()
        block_scale = _E4M3[scales]
        vals = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.float32)
        vals[:, 0::2] = _E2M1[packed & 15]
        vals[:, 1::2] = _E2M1[packed >> 4]
        vals.reshape(vals.shape[0], -1, 16)[:] *= block_scale[:, :, None]
        vals *= np.float32(amax) / np.float32(den)
        return vals

    def _dequant_mxfp8(self, packed_t: torch.Tensor, scale_t: torch.Tensor) -> np.ndarray:
        packed = packed_t.view(torch.uint8).numpy()
        scales = scale_t.view(torch.uint8).numpy()
        vals = _E4M3[packed].copy()
        block_scale = np.ldexp(np.ones(scales.shape, dtype=np.float32), scales.astype(np.int32) - 127)
        vals.reshape(vals.shape[0], -1, 32)[:] *= block_scale[:, :, None]
        return vals

    def _load_expert(self, e: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_nvfp4:
            w13 = self._dequant_nvfp4(self.w13_sl[e], self.w13_sc_sl[e], float(self.w13_amax[e]), self.w13_den)
            w2 = self._dequant_nvfp4(self.w2_sl[e], self.w2_sc_sl[e], float(self.w2_amax[e]), self.w2_den)
        else:
            w13 = self._dequant_mxfp8(self.w13_sl[e], self.w13_sc_sl[e])
            w2 = self._dequant_mxfp8(self.w2_sl[e], self.w2_sc_sl[e])
        # Official checkpoint stores w13 rows interleaved [gate0, up0, gate1, up1, ...];
        # transformers Inkling2LoopExperts._apply_gate uses chunk(2, dim=-1) -> [gate_all, up_all].
        w13 = w13.reshape(self.intermediate_dim, 2, self.hidden_dim).transpose(1, 0, 2).reshape(2 * self.intermediate_dim, self.hidden_dim)
        t13 = torch.from_numpy(np.ascontiguousarray(w13)).to(dtype=dtype)
        t2 = torch.from_numpy(np.ascontiguousarray(w2)).to(dtype=dtype)
        return t13, t2

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            e = int(expert_idx_t[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            w13, w2 = self._load_expert(e, hidden_states.dtype)
            current_state = hidden_states[token_idx]
            gate_up = F.linear(current_state, w13)
            gate, up = gate_up.chunk(2, dim=-1)
            act = self.act_fn(gate, up)
            cur_out = F.linear(act, w2)
            cur_out = cur_out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur_out.to(final_hidden_states.dtype))

        return final_hidden_states.to(hidden_states.dtype)


def load_official_pytorch_streaming(model_dir: Path, compute_dtype: torch.dtype = torch.bfloat16):
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = Inkling2LoopTextConfig(**cfg_raw["text_config"])
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(cfg)

    st_path = model_dir / "model-00001-of-00001.safetensors"
    st = safe_open(str(st_path), framework="pt", device="cpu")

    def get_t(key: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        t = st.get_tensor(key)
        if dtype is not None:
            t = t.to(dtype=dtype)
        return t

    # Build state dict for all non-expert tensors
    sd: dict[str, torch.Tensor] = {}
    sd["model.embed_tokens.weight"] = get_t("model.llm.embed.weight", compute_dtype)
    sd["model.embed_tokens.embed_norm.weight"] = get_t("model.llm.embed_norm.weight", compute_dtype)
    sd["model.norm.weight"] = get_t("model.llm.norm.weight", compute_dtype)
    sd["model.final_input.query"] = get_t("model.llm.attn_res.output_query", torch.float32)
    sd["lm_head.weight"] = get_t("model.llm.unembed.weight", compute_dtype)[: cfg.unpadded_vocab_size].contiguous()

    # Cross-pass message queries: stack [q[2i], kv[2i], kv[2i+1], q[2i+1]] -> (12, 4, 2304)
    cq = get_t("model.llm.middle_cycle_cross_pass_queries", torch.float32)
    ckv = get_t("model.llm.middle_cycle_cross_pass_kv_queries", torch.float32)
    n_core = cfg.loop_config["core_end"] - cfg.loop_config["core_start"]
    msg_q = torch.stack(
        [torch.stack([cq[2 * i], ckv[2 * i], ckv[2 * i + 1], cq[2 * i + 1]], dim=0) for i in range(n_core)],
        dim=0,
    )
    sd["model.message_input.query"] = msg_q

    st_keys = set(st.keys())
    for i in range(cfg.num_hidden_layers):
        p = f"model.llm.layers.{i}"
        dst = f"model.layers.{i}"
        if i > 0:
            sd[f"{dst}.attention_input.query"] = get_t(f"model.llm.attn_res.attn_queries.{i - 1}", torch.float32)
        sd[f"{dst}.mlp_input.query"] = get_t(f"model.llm.attn_res.mlp_queries.{i}", torch.float32)
        if f"{p}.attn_norm.weight" in st_keys:
            sd[f"{dst}.input_layernorm.weight"] = get_t(f"{p}.attn_norm.weight", compute_dtype)
        else:
            sd[f"{dst}.q_input_layernorm.weight"] = get_t(f"{p}.q_input_norm.weight", compute_dtype)
            sd[f"{dst}.k_input_layernorm.weight"] = get_t(f"{p}.k_input_norm.weight", compute_dtype)
            sd[f"{dst}.v_input_layernorm.weight"] = get_t(f"{p}.v_input_norm.weight", compute_dtype)
        sd[f"{dst}.post_attention_layernorm.weight"] = get_t(f"{p}.mlp_norm.weight", compute_dtype)
        sd[f"{dst}.post_attention_convolution.conv1d.weight"] = get_t(f"{p}.attn_sconv.weight", compute_dtype)
        sd[f"{dst}.post_mlp_convolution.conv1d.weight"] = get_t(f"{p}.mlp_sconv.weight", compute_dtype)

        sd[f"{dst}.self_attn.q_proj.linear.weight"] = get_t(f"{p}.attn.wq_du.weight", compute_dtype)
        sd[f"{dst}.self_attn.q_proj.norm.scale"] = get_t(f"{p}.attn.q_l2_clip.scale", compute_dtype)
        sd[f"{dst}.self_attn.k_proj.linear.weight"] = get_t(f"{p}.attn.wk_dv.weight", compute_dtype)
        sd[f"{dst}.self_attn.v_proj.linear.weight"] = get_t(f"{p}.attn.wv_dv.weight", compute_dtype)
        if f"{p}.attn.k_sconv.weight" in st_keys:
            sd[f"{dst}.self_attn.k_proj.sconv.conv1d.weight"] = get_t(f"{p}.attn.k_sconv.weight", compute_dtype)
            sd[f"{dst}.self_attn.v_proj.sconv.conv1d.weight"] = get_t(f"{p}.attn.v_sconv.weight", compute_dtype)
        else:
            sd[f"{dst}.self_attn.k_proj.sconv.static_weight"] = get_t(f"{p}.attn.k_sconv.static_w", compute_dtype)
            sd[f"{dst}.self_attn.k_proj.sconv.weight_proj.weight"] = get_t(f"{p}.attn.k_sconv.weight_proj", compute_dtype)
            sd[f"{dst}.self_attn.v_proj.sconv.static_weight"] = get_t(f"{p}.attn.v_sconv.static_w", compute_dtype)
            sd[f"{dst}.self_attn.v_proj.sconv.weight_proj.weight"] = get_t(f"{p}.attn.v_sconv.weight_proj", compute_dtype)
        sd[f"{dst}.self_attn.o_proj.gate_proj.weight"] = get_t(f"{p}.attn.gate_attn.weight", compute_dtype)
        sd[f"{dst}.self_attn.o_proj.linear.weight"] = get_t(f"{p}.attn.wo_ud.weight", compute_dtype)
        sd[f"{dst}.self_attn.sink_proj.weight"] = get_t(f"{p}.attn.attn_sink_proj.weight", compute_dtype)
        sd[f"{dst}.self_attn.relative_position_bias.proj"] = get_t(f"{p}.attn.rel_logits_proj.proj", compute_dtype)
        sd[f"{dst}.self_attn.relative_position_bias.linear.weight"] = get_t(f"{p}.attn.wr_du.weight", compute_dtype)
        sd[f"{dst}.self_attn.relative_position_bias.norm.scale"] = get_t(f"{p}.attn.rel_l2_clip.scale", compute_dtype)

        sd[f"{dst}.mlp.gate.weight"] = get_t(f"{p}.mlp.gate.weight", torch.float32)
        sd[f"{dst}.mlp.gate.e_score_correction_bias"] = get_t(f"{p}.mlp.gate.bias", torch.float32)

        if cfg.loop_config["core_start"] <= i < cfg.loop_config["core_end"]:
            for cname, mname in (("attn", "q_message_gate"), ("k", "k_message_gate"), ("v", "v_message_gate"), ("mlp", "mlp_message_gate")):
                sd[f"{dst}.{mname}.down_proj.weight"] = get_t(f"{p}.controllers.{cname}.down_weight", compute_dtype)
                sd[f"{dst}.{mname}.forget_gate_proj.weight"] = get_t(f"{p}.controllers.{cname}.forget_weight", compute_dtype)
                sd[f"{dst}.{mname}.message_gate_proj.weight"] = get_t(f"{p}.controllers.{cname}.gain_weight", compute_dtype)

    # Replace meta experts with streaming safetensors experts BEFORE loading state dict
    for i in range(cfg.num_hidden_layers):
        layer = model.model.layers[i]
        layer.mlp.experts = StreamingSafetensorsExperts(st, i, layer.mlp.experts)

    res = model.load_state_dict(sd, strict=False, assign=True)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"State dict mismatch: missing={res.missing_keys}, unexpected={res.unexpected_keys}")
    model.eval()
    return model, cfg, st


def save_llama_logits(path: Path, tokens: list[int], logits_np: np.ndarray, n_ctx: int) -> float:
    """Save [n_scored, n_vocab] FP32 logits in exact llama-perplexity `_logits_` format."""
    first = n_ctx // 2
    n_scored, n_vocab = logits_np.shape
    assert n_scored == n_ctx - 1 - first
    nv = 2 * ((n_vocab + 1) // 2) + 4
    nll_sum = 0.0
    with path.open("wb") as fh:
        fh.write(b"_logits_")
        fh.write(struct.pack("<III", n_ctx, n_vocab, 1))
        fh.write(struct.pack(f"<{n_ctx}I", *tokens[:n_ctx]))
        for si in range(n_scored):
            row = logits_np[si].astype(np.float32)
            max_l = float(row.max())
            min_l = max(float(row.min()), max_l - 16.0)
            sum_exp = float(np.exp((row - max_l).astype(np.float64)).sum())
            lse = float(np.log(sum_exp))
            min_lp = np.float32(min_l - max_l - lse)
            scale = np.float32((max_l - min_l) / 65535.0)
            target = tokens[first + si + 1]
            nll_sum += max_l + lse - float(row[target])
            q = np.zeros(nv - 4, dtype=np.uint16)
            if float(scale) > 0.0:
                scaled = np.round((row - min_l) / float(scale))
                q[:n_vocab] = np.clip(scaled, 0.0, 65535.0).astype(np.uint16)
            fh.write(struct.pack("<ff", float(scale), float(min_lp)))
            fh.write(q.tobytes())
    return float(np.exp(nll_sum / n_scored))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/antigravity/models/Inkling-2-Mini")
    ap.add_argument("--token-ids", default="/home/antigravity/eval_data/wiki_llama_ids.txt")
    ap.add_argument("--n-ctx", type=int, default=32)
    ap.add_argument("--out-logits", default="/home/antigravity/eval_data/pytorch_bf16_n32.logits")
    ap.add_argument("--blood-bin", default="/home/antigravity/blood-inkling/target/inkling")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = ap.parse_args()

    torch.set_num_threads(4)
    tokens = json.loads(Path(args.token_ids).read_text(encoding="utf-8"))[: args.n_ctx]
    compute_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    t0 = time.perf_counter()
    print(f"Loading official transformers Inkling2LoopForCausalLM ({args.dtype}, streaming experts) ...", flush=True)
    model, cfg, _st = load_official_pytorch_streaming(Path(args.model_dir), compute_dtype=compute_dtype)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s (unpadded_vocab={cfg.unpadded_vocab_size})", flush=True)

    first = args.n_ctx // 2
    t1 = time.perf_counter()
    with torch.no_grad():
        inp = torch.tensor([tokens[: args.n_ctx - 1]], dtype=torch.long)
        out = model(input_ids=inp, use_cache=False)
        logits_scored = out.logits[0, first:, : cfg.unpadded_vocab_size].float().numpy()
    print(f"PyTorch forward ({args.n_ctx - 1} tokens, 3 passes) completed in {time.perf_counter() - t1:.1f}s | shape={logits_scored.shape}", flush=True)

    out_p = Path(args.out_logits)
    ppl = save_llama_logits(out_p, tokens, logits_scored, args.n_ctx)
    print(f"Saved official PyTorch {args.dtype.upper()} reference to {out_p} | PPL={ppl:.4f} (scored={logits_scored.shape[0]} pos)", flush=True)

    # Free PyTorch model RAM before invoking Blood-Inkling!
    del model, out, logits_scored

    configs = [
        ("Blood Exact BF16 (--exact-moe)", ["--dense", "bf16", "--lm-head", "bf16", "--gate-quant", "f32", "--kv", "f32", "--exact-moe"]),
        ("Blood BF16 Ref (fast_sdot=true, used for 4-chunk KL)", ["--dense", "bf16", "--lm-head", "bf16", "--gate-quant", "f32", "--kv", "f32"]),
        ("Blood Config A (Q8 + FP32 ctrl + Q8 KV)", ["--dense", "q8", "--lm-head", "q8", "--gate-quant", "f32", "--kv", "q8"]),
        ("Blood Config B (Q4 + Q8 ctrl + Q4 KV)", ["--dense", "q4", "--lm-head", "q4", "--gate-quant", "q8", "--kv", "q4"]),
    ]
    for label, extra in configs:
        print(f"\n=== Comparing [{label}] vs Official PyTorch {args.dtype.upper()} ===", flush=True)
        cmd = [
            args.blood_bin, "eval-kl",
            "--model", args.model_dir,
            "--ref-logits", str(out_p),
            "--chunks", "1",
            "--ctx", str(args.n_ctx),
            "--batch", str(args.n_ctx),
            "--expert-cache-mb", "4096",
            "--cache-policy", "class-lru",
        ] + extra
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("ERROR:", r.stderr, flush=True)
            return r.returncode
        for line in r.stdout.splitlines():
            if any(k in line for k in ("Scored positions", "Token ID hash", "PPL (test/base)", "Mean KLD", "Same top token", "Δp RMS")):
                print(" ", line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
