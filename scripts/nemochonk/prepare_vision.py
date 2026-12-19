#!/usr/bin/env python3
"""Cut the vision encoder out of the Mistral snapshot for the NemoChonk runtime.

    prepare_vision.py SNAPSHOT_DIR OUT_DIR

Writes OUT_DIR/vision.bin (raw tensors, 64-byte aligned) and OUT_DIR/vision.tsv (name, dtype, rows, cols,
offset, bytes). Matrices stay BF16 in the checkpoint's own [out][in] rows; norm weights become FP32.
Three layouts are changed so the runtime can use the encoder kernels it already has:
  * wq / wk: within each head the even dimensions come first, then the odd ones, so a rotary pair
    (2j, 2j + 1) sits at (j, j + head_dim / 2). Attention only sees q . k, which a shared permutation keeps.
  * patch_merger.merging_layer: columns reordered from the reference's channel-major 2 x 2 unfold
    (c * 4 + ky * 2 + kx) to four whole patches one after the other ((ky * 2 + kx) * hidden + c).
  * patch_conv: flattened to [hidden][3 * patch * patch] (channel, then row, then column).
Needs numpy only.
"""
import json, os, struct, sys
import numpy as np


def tensors(snapshot):
    index = json.load(open(os.path.join(snapshot, "consolidated.safetensors.index.json")))["weight_map"]
    keys = [k for k in index if k.split(".")[0] in ("vision_encoder", "vision_language_adapter", "patch_merger", "pre_mm_projector_norm")]
    out = {}
    for name in sorted(set(index[k] for k in keys)):
        path = os.path.join(snapshot, name)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
        for k in keys:
            if index[k] != name:
                continue
            h = header[k]
            assert h["dtype"] == "BF16", (k, h["dtype"])
            a, b = h["data_offsets"]
            out[k] = np.frombuffer(data[a:b], dtype=np.uint16).reshape(h["shape"])
    return out


def bf16_to_f32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def main():
    snapshot, out_dir = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(snapshot, "params.json")))["vision_encoder"]
    hidden, heads, layers = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_hidden_layers"]
    hd, merge = hidden // heads, cfg["spatial_merge_size"]
    t = tensors(snapshot)
    rot = np.concatenate([h * hd + np.concatenate([np.arange(0, hd, 2), np.arange(1, hd, 2)]) for h in range(heads)])
    cols = np.array([c * merge * merge + pos for pos in range(merge * merge) for c in range(hidden)])
    plan = [("patch", t["vision_encoder.patch_conv.weight"].reshape(hidden, -1)), ("ln_pre", t["vision_encoder.ln_pre.weight"])]
    for i in range(layers):
        p = f"vision_encoder.transformer.layers.{i}."
        plan += [(f"l{i}.an", t[p + "attention_norm.weight"]), (f"l{i}.q", t[p + "attention.wq.weight"][rot]),
                 (f"l{i}.k", t[p + "attention.wk.weight"][rot]), (f"l{i}.v", t[p + "attention.wv.weight"]),
                 (f"l{i}.o", t[p + "attention.wo.weight"]), (f"l{i}.fn", t[p + "ffn_norm.weight"]),
                 (f"l{i}.w1", t[p + "feed_forward.w1.weight"]), (f"l{i}.w3", t[p + "feed_forward.w3.weight"]),
                 (f"l{i}.w2", t[p + "feed_forward.w2.weight"])]
    plan += [("pre_norm", t["pre_mm_projector_norm.weight"]), ("merge", t["patch_merger.merging_layer.weight"][:, cols]),
             ("w_in", t["vision_language_adapter.w_in.weight"]), ("w_out", t["vision_language_adapter.w_out.weight"])]
    os.makedirs(out_dir, exist_ok=True)
    offset = 0
    with open(os.path.join(out_dir, "vision.bin"), "wb") as f, open(os.path.join(out_dir, "vision.tsv"), "w") as index:
        index.write(f"#\thidden={hidden}\theads={heads}\tlayers={layers}\tintermediate={cfg['intermediate_size']}"
                    f"\tpatch={cfg['patch_size']}\tmerge={merge}\tmax_image={cfg['max_image_size']}\ttheta={cfg['rope_theta']}"
                    f"\timage_token={cfg['image_token_id']}\tbreak_token={cfg['image_break_token_id']}\tend_token={cfg['image_end_token_id']}\n")
        for name, a in plan:
            if a.ndim == 1:
                a, dtype, rows, width = bf16_to_f32(a), "F32", 1, a.shape[0]
            else:
                a, dtype, rows, width = np.ascontiguousarray(a), "BF16", a.shape[0], a.shape[1]
            raw = a.tobytes()
            index.write(f"{name}\t{dtype}\t{rows}\t{width}\t{offset}\t{len(raw)}\n")
            f.write(raw)
            pad = -len(raw) % 64
            f.write(b"\0" * pad)
            offset += len(raw) + pad
    print(f"{len(plan)} tensors, {offset} bytes")


if __name__ == "__main__":
    main()
