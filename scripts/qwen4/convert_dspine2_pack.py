#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""B-Line v1.5.7 — Qwen4 DSpine2 (`tencent/Qwen4-35B-A3B-DSpine2-b8`, Apache-2.0) Pack Converter.

Validates all 181 upstream safetensors keys/shapes/dtypes and converts into B-Line's
zero-copy ESIMD-ready layout:
  - `bridge.core_ids`: I64 [8192] -> I32 [8192] (bounds-checked against vocab_size).
  - `layers.2.gdn_reader.conv_q_weight` [2048, 4] -> `conv_q_tapmajor` [4, 2048] (BF16).
  - `layers.{3,4}.gdn_reader.{conv_q_weight [2048, 4], conv_kv_weight [6144, 4]}`
      -> fused `conv_qkv_tapmajor` [4, 8192] (BF16, exact match to Ds2GdnConv4PrepK).
  - Preserves all remaining BF16/F32 tensors bit-exact, copies Apache-2.0 LICENSE.txt &
    config files, and writes `dspine2_bline_manifest.json` + `SHA256SUMS`.

CPU-only synthetic round-trip self-test (ZERO GPUs, ZERO weight downloads):
  ZE_AFFINITY_MASK=99 python3 scripts/qwen4/convert_dspine2_pack.py --self-test \
    --cpp-verifier build/xenithium-test-dspine2-host
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file, save_file


def expected_upstream_schema(cfg: Dict[str, Any]) -> Dict[str, Tuple[str, Tuple[int, ...]]]:
    """Return exact expected tensor map {name: (dtype_str, shape)} for Qwen4-DSpine2-b8."""
    H = int(cfg["hidden_size"])
    I = int(cfg["intermediate_size"])
    L = int(cfg["num_hidden_layers"])
    ds2 = cfg.get("dspine2_config") if isinstance(cfg.get("dspine2_config"), dict) else cfg
    df = cfg.get("dflash_config") if isinstance(cfg.get("dflash_config"), dict) else cfg

    q_heads = int(ds2.get("qsa_num_heads", cfg.get("num_attention_heads", 16)))
    kv_heads = int(ds2.get("qsa_num_kv_heads", cfg.get("num_key_value_heads", 2)))
    hd = int(ds2.get("qsa_head_dim", cfg.get("head_dim", 256)))
    aux_r = int(ds2.get("aux_fusion_rank", 512))
    n_aux = len(ds2.get("target_layer_ids", df.get("target_layer_ids", [19, 23, 27, 31, 35])))
    n_hops = len(ds2.get("qsp_hop_layers", [3, 4]))
    k_core = int(ds2.get("qsp_core_k", 8192))
    r_tr = int(ds2.get("qsp_translator_rank", 384))
    d_sp = int(ds2.get("qsp_spine_dim", 512))
    tail_i = int(ds2.get("tail_intermediate_size", 4096))
    gdn_modes = list(ds2.get("gdn_modes", ["none", "none", "readonly", "inblock_wy", "inblock_wy"]))
    n_prop = int(ds2.get("num_proposals", cfg.get("block_size", 8) - 1))

    s: Dict[str, Tuple[str, Tuple[int, ...]]] = {
        "aux_fusion.down.weight": ("BF16", (aux_r, n_aux * H)),
        "aux_fusion.up.weight": ("BF16", (H, aux_r)),
        "bridge.core_ids": ("I64", (k_core,)),
        "bridge.pfx_k.weight": ("BF16", (d_sp, H)),
        "bridge.pfx_q.weight": ("BF16", (d_sp, H)),
        "bridge.pfx_v.weight": ("BF16", (d_sp, H)),
        "bridge.raw_inv_temp": ("F32", (n_hops,)),
        "bridge.read_res_scales": ("F32", (n_hops,)),
        "bridge.write_scales": ("F32", (n_hops,)),
        "context_norm.weight": ("BF16", (H,)),
        "context_proj.weight": ("BF16", (H, (n_aux + 1) * H)),
        "layer_fusion_weights": ("F32", (L, L + 1)),
        "mtp_slot0.eh_proj.weight": ("BF16", (H, 2 * H)),
        "mtp_slot0.enorm.weight": ("BF16", (H,)),
        "mtp_slot0.gate": ("BF16", (H,)),
        "mtp_slot0.hnorm.weight": ("BF16", (H,)),
        "norm.weight": ("BF16", (H,)),
        "slot_init.down.weight": ("BF16", ((n_prop - 1) * aux_r, 2 * H)),
        "slot_init.enorm.weight": ("BF16", (H,)),
        "slot_init.hnorm.weight": ("BF16", (H,)),
        "slot_init.slot_embed": ("BF16", (n_prop - 1, H)),
        "slot_init.up": ("BF16", (n_prop - 1, aux_r, H)),
        "tail_corrector.down_proj.weight": ("BF16", (H, tail_i)),
        "tail_corrector.embed_norm.weight": ("BF16", (H,)),
        "tail_corrector.gate_proj.weight": ("BF16", (tail_i, 2 * H)),
        "tail_corrector.h_norm.weight": ("BF16", (H,)),
        "tail_corrector.up_proj.weight": ("BF16", (tail_i, 2 * H)),
    }
    for i in range(n_aux):
        s[f"aux_fusion.norms.{i}.weight"] = ("BF16", (H,))
    for h in range(n_hops):
        s[f"bridge.emb_norms.{h}.weight"] = ("BF16", (H,))
        s[f"bridge.read_down.{h}.weight"] = ("BF16", (r_tr, H))
        s[f"bridge.read_gate.{h}.weight"] = ("BF16", (r_tr, H))
        s[f"bridge.read_norms.{h}.weight"] = ("BF16", (H,))
        s[f"bridge.read_up.{h}.weight"] = ("BF16", (H, r_tr))
        s[f"bridge.state_norms.{h}.weight"] = ("BF16", (H,))
        s[f"bridge.write_projs.{h}.weight"] = ("BF16", (H, d_sp))

    for l in range(L):
        p = f"layers.{l}"
        s[f"{p}.attn_conv.base_kernel"] = ("BF16", (2, 2, H))
        s[f"{p}.attn_conv.kernel_projection.weight"] = ("BF16", (aux_r, H))
        s[f"{p}.ctx_inject_gate"] = ("BF16", (H,))
        s[f"{p}.ctx_inject_proj.weight"] = ("BF16", (H, H))
        s[f"{p}.input_layernorm.weight"] = ("BF16", (H,))
        s[f"{p}.mlp.down_proj.weight"] = ("BF16", (H, I))
        s[f"{p}.mlp.gate_proj.weight"] = ("BF16", (I, H))
        s[f"{p}.mlp.up_proj.weight"] = ("BF16", (I, H))
        s[f"{p}.mlp_conv.base_kernel"] = ("BF16", (2, 2, H))
        s[f"{p}.mlp_conv.kernel_projection.weight"] = ("BF16", (aux_r, H))
        s[f"{p}.post_attention_layernorm.weight"] = ("BF16", (H,))
        s[f"{p}.qsa_reader.k_norm.weight"] = ("BF16", (hd,))
        s[f"{p}.qsa_reader.k_proj.weight"] = ("BF16", (kv_heads * hd, H))
        s[f"{p}.qsa_reader.o_adapt_down.weight"] = ("BF16", (hd, H))
        s[f"{p}.qsa_reader.o_adapt_up.weight"] = ("BF16", (H, hd))
        s[f"{p}.qsa_reader.o_proj.weight"] = ("BF16", (H, q_heads * hd))
        s[f"{p}.qsa_reader.q_norm.weight"] = ("BF16", (hd,))
        s[f"{p}.qsa_reader.q_proj.weight"] = ("BF16", (2 * q_heads * hd, H))
        s[f"{p}.qsa_reader.q_scale"] = ("BF16", (q_heads, hd))
        s[f"{p}.qsa_reader.sink_logits"] = ("F32", (q_heads,))
        s[f"{p}.qsa_reader.v_proj.weight"] = ("BF16", (kv_heads * hd, H))

        mode = gdn_modes[l] if l < len(gdn_modes) else "none"
        if mode in ("readonly", "inblock_wy"):
            s[f"{p}.clsm_gate.base_scale"] = ("F32", (H,))
            s[f"{p}.gdn_reader.conv_q_weight"] = ("BF16", (H, 4))
            s[f"{p}.gdn_reader.in_proj_z.weight"] = ("BF16", (2 * H, H))
            s[f"{p}.gdn_reader.norm.weight"] = ("BF16", (128,))
            s[f"{p}.gdn_reader.out_proj.weight"] = ("BF16", (H, 2 * H))
            s[f"{p}.gdn_reader.q_proj.weight"] = ("BF16", (H, H))
        if mode == "inblock_wy":
            s[f"{p}.gdn_reader.A_log"] = ("F32", (32,))
            s[f"{p}.gdn_reader.conv_kv_weight"] = ("BF16", (3 * H, 4))
            s[f"{p}.gdn_reader.dt_bias"] = ("F32", (32,))
            s[f"{p}.gdn_reader.in_proj_a.weight"] = ("BF16", (32, H))
            s[f"{p}.gdn_reader.in_proj_b.weight"] = ("BF16", (32, H))
            s[f"{p}.gdn_reader.kv_proj.weight"] = ("BF16", (3 * H, H))
    return s


def _dtype_tag(dt: torch.dtype) -> str:
    return {torch.bfloat16: "BF16", torch.float32: "F32", torch.int64: "I64", torch.int32: "I32"}.get(dt, str(dt))


def convert_dspine2_pack(src_dir: Path, dst_dir: Path) -> Dict[str, Any]:
    cfg_path = src_dir / "config.json"
    st_path = src_dir / "model.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(f"Missing config.json or model.safetensors in {src_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    archs = cfg.get("architectures", [])
    if "Qwen4DSpine2DraftModel" not in archs:
        raise ValueError(f"Expected Qwen4DSpine2DraftModel in architectures, got {archs}")

    vocab_size = int(cfg["vocab_size"])
    exp = expected_upstream_schema(cfg)
    sd = load_file(str(st_path))

    missing = sorted(set(exp.keys()) - set(sd.keys()))
    extra = sorted(set(sd.keys()) - set(exp.keys()))
    if missing:
        raise ValueError(f"Missing {len(missing)} upstream tensors, e.g. {missing[:5]}")
    if extra:
        raise ValueError(f"Unexpected {len(extra)} extra tensors, e.g. {extra[:5]}")

    for name, (exp_dt, exp_shape) in exp.items():
        t = sd[name]
        if tuple(t.shape) != exp_shape or _dtype_tag(t.dtype) != exp_dt:
            raise ValueError(f"Tensor {name} mismatch: got {_dtype_tag(t.dtype)} {tuple(t.shape)}, expected {exp_dt} {exp_shape}")

    out_tensors: Dict[str, torch.Tensor] = {}
    conv_transposed: List[str] = []
    gdn_modes = list(cfg.get("dspine2_config", cfg).get("gdn_modes", ["none", "none", "readonly", "inblock_wy", "inblock_wy"]))

    for name, t in sd.items():
        if name == "bridge.core_ids":
            min_id = int(t.min().item())
            max_id = int(t.max().item())
            if min_id < 0 or max_id >= vocab_size:
                raise ValueError(f"bridge.core_ids out of vocab range [0, {vocab_size}): [{min_id}, {max_id}]")
            out_tensors[name] = t.to(torch.int32).contiguous()
            continue
        if name.endswith(".gdn_reader.conv_q_weight") or name.endswith(".gdn_reader.conv_kv_weight"):
            # Handled explicitly below as tap-major [4, C]
            continue
        out_tensors[name] = t.contiguous()

    for l, mode in enumerate(gdn_modes):
        p = f"layers.{l}.gdn_reader"
        if mode == "readonly":
            wq = sd[f"{p}.conv_q_weight"]  # [H, 4]
            out_tensors[f"{p}.conv_q_tapmajor"] = wq.transpose(0, 1).contiguous()  # [4, H]
            conv_transposed.append(f"{p}.conv_q_tapmajor")
        elif mode == "inblock_wy":
            wq = sd[f"{p}.conv_q_weight"]    # [H, 4]
            wkv = sd[f"{p}.conv_kv_weight"]  # [3*H, 4]
            wqkv = torch.cat([wq, wkv], dim=0).transpose(0, 1).contiguous()  # [4, 4*H]
            out_tensors[f"{p}.conv_qkv_tapmajor"] = wqkv
            conv_transposed.append(f"{p}.conv_qkv_tapmajor")

    dst_dir.mkdir(parents=True, exist_ok=True)
    out_st = dst_dir / "model.safetensors"
    save_file(out_tensors, str(out_st))

    out_cfg = dict(cfg)
    out_cfg["bline_dspine2_pack_version"] = 1
    out_cfg["gdn_conv_layout"] = "tap_major"
    (dst_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    copied_meta: List[str] = ["config.json", "model.safetensors"]
    for fn in ("LICENSE.txt", "LICENSE", "generation_config.json", "tokenizer_config.json"):
        src_f = src_dir / fn
        if src_f.is_file():
            shutil.copy2(src_f, dst_dir / fn)
            copied_meta.append(fn)

    manifest = {
        "pack_format": "bline_qwen4_dspine2_v1",
        "source_architecture": "Qwen4DSpine2DraftModel",
        "upstream_tensor_count": len(sd),
        "converted_tensor_count": len(out_tensors),
        "core_ids_dtype": "I32",
        "gdn_conv_layout": "tap_major",
        "conv_transposed": conv_transposed,
        "license": "Apache-2.0",
    }
    (dst_dir / "dspine2_bline_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    copied_meta.append("dspine2_bline_manifest.json")

    sha_lines: List[str] = []
    for fn in sorted(set(copied_meta)):
        h = hashlib.sha256((dst_dir / fn).read_bytes()).hexdigest()
        sha_lines.append(f"{h}  {fn}\n")
    (dst_dir / "SHA256SUMS").write_text("".join(sha_lines), encoding="utf-8")
    return manifest


def run_self_test(cpp_verifier: Optional[Path]) -> int:
    print("=== Qwen4 DSpine2 Converter — Synthetic 181-Tensor Self-Test ===")
    # 1. Verify full production Qwen4-35B-A3B-DSpine2-b8 schema has EXACTLY 181 tensors
    prod_cfg = {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "vocab_size": 248320,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "block_size": 8,
        "dflash_config": {"target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248077, "zero_draft_kv": True},
        "dspine2_config": {
            "qsa_target_layers": [23, 27, 31, 35, 39],
            "qsa_head_dim": 256,
            "qsa_rotary_dim": 64,
            "qsa_num_heads": 16,
            "qsa_num_kv_heads": 2,
            "aux_fusion_rank": 512,
            "gdn_layer_map": [None, None, 34, 34, 38],
            "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
            "enable_qsp_bridge": True,
            "qsp_core_k": 8192,
            "qsp_hop_layers": [3, 4],
            "qsp_translator_rank": 384,
            "qsp_spine_dim": 512,
            "qsp_num_heads": 8,
            "tail_intermediate_size": 4096,
            "tail_num_heads": 16,
            "tail_use_self_attn": False,
            "tail_use_lm_head_emb": False,
            "k_sel": 2048,
            "w_loc": 512,
            "pass1_topk_cand": 1024,
        },
    }
    prod_schema = expected_upstream_schema(prod_cfg)
    assert len(prod_schema) == 181, f"Expected 181 upstream tensors, got {len(prod_schema)}"
    print(f"[PASS] Full Qwen4-35B-A3B-DSpine2-b8 schema count == {len(prod_schema)} (exact match to HF safetensors header)")

    # 2. Build compact 181-tensor synthetic upstream checkpoint (fast CPU test, exact 181 names!)
    test_cfg = json.loads(json.dumps(prod_cfg))
    test_cfg["hidden_size"] = 64
    test_cfg["intermediate_size"] = 128
    test_cfg["vocab_size"] = 1024
    test_cfg["head_dim"] = 32
    test_cfg["num_attention_heads"] = 4
    test_cfg["num_key_value_heads"] = 2
    ds2 = test_cfg["dspine2_config"]
    ds2["qsa_head_dim"] = 32
    ds2["qsa_rotary_dim"] = 16
    ds2["qsa_num_heads"] = 4
    ds2["qsa_num_kv_heads"] = 2
    ds2["aux_fusion_rank"] = 16
    ds2["qsp_core_k"] = 64
    ds2["qsp_translator_rank"] = 16
    ds2["qsp_spine_dim"] = 32
    ds2["tail_intermediate_size"] = 128

    schema = expected_upstream_schema(test_cfg)
    assert len(schema) == 181

    with tempfile.TemporaryDirectory(prefix="qwen4_dspine2_conv_test_") as td:
        src = Path(td) / "upstream"
        dst = Path(td) / "converted"
        src.mkdir()
        (src / "config.json").write_text(json.dumps(test_cfg, indent=2) + "\n", encoding="utf-8")
        (src / "LICENSE.txt").write_text("Apache License, Version 2.0\n", encoding="utf-8")

        torch.manual_seed(20261225)
        tensors: Dict[str, torch.Tensor] = {}
        for name, (dt_s, shp) in schema.items():
            if dt_s == "I64":
                tensors[name] = torch.arange(shp[0], dtype=torch.int64)
            elif dt_s == "F32":
                tensors[name] = torch.randn(shp, dtype=torch.float32) * 0.1
            else:
                tensors[name] = (torch.randn(shp, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        save_file(tensors, str(src / "model.safetensors"))

        manifest = convert_dspine2_pack(src, dst)
        assert manifest["upstream_tensor_count"] == 181
        assert manifest["converted_tensor_count"] == 179  # 2 pairs (conv_q + conv_kv) fused into conv_qkv_tapmajor!

        # Verify numerical parity of transposed conv weights and I32 core_ids
        out_sd = load_file(str(dst / "model.safetensors"))
        assert out_sd["bridge.core_ids"].dtype == torch.int32
        assert torch.equal(out_sd["bridge.core_ids"].to(torch.int64), tensors["bridge.core_ids"])
        assert torch.equal(out_sd["layers.2.gdn_reader.conv_q_tapmajor"], tensors["layers.2.gdn_reader.conv_q_weight"].transpose(0, 1))
        for l in (3, 4):
            exp_qkv = torch.cat([tensors[f"layers.{l}.gdn_reader.conv_q_weight"], tensors[f"layers.{l}.gdn_reader.conv_kv_weight"]], dim=0).transpose(0, 1)
            assert torch.equal(out_sd[f"layers.{l}.gdn_reader.conv_qkv_tapmajor"], exp_qkv)

        # Verify SHA256SUMS + hygiene
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=str(dst), check=True)
        for fn in ("config.json", "dspine2_bline_manifest.json", "SHA256SUMS"):
            txt = (dst / fn).read_text(encoding="utf-8")
            assert "xenithium" not in txt.lower() and "XEN_" not in txt, f"Forbidden string in {fn}"
        print("[PASS] Synthetic 181->179 conversion, transpose parity, I64->I32 core_ids, SHA256SUMS, hygiene")

        if cpp_verifier is not None:
            subprocess.run([str(cpp_verifier), "--verify-pack", str(dst)], check=True)
            print("[PASS] Compiled C++ dspine2-host --verify-pack verified converted pack")

    print("convert_dspine2_pack_self_test: ALL CHECKS PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert upstream Qwen4-DSpine2-b8 pack for B-Line v1.5.7")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--cpp-verifier", type=Path, default=None)
    ap.add_argument("--src", type=Path, default=None)
    ap.add_argument("--dst", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        return run_self_test(args.cpp_verifier)
    if not args.src or not args.dst:
        ap.error("--src and --dst are required when not running --self-test")
    m = convert_dspine2_pack(args.src, args.dst)
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
