#!/usr/bin/env python3
"""Streaming 1-pass converter: HY41ENG1 Engram-FP8 (mode=1, 100 B/row, 61.5 GiB) -> Engram-NF4-G32 (mode=3, 54 B/row, 33.2 GiB).

Row layout (54 bytes, 96 dims = 3 groups of 32):
  [ 0..47]: 48 packed nibble bytes (lo nibble = even elem 2*i, hi nibble = odd elem 2*i+1)
  [48..53]: 3 x uint16 LE BF16 group scales (amax per 32-element group)

Peak RSS < 512 MiB; supports --max-rows for fast slice testing.
"""
import argparse, hashlib, json, os, shutil, struct, time
import numpy as np

MAGIC = b'HY41ENG1'
HEADER_SIZE = 64
NF4_LUT = np.array([
    -1.0,        -0.69619280, -0.52507305, -0.39491749,
    -0.28444138, -0.18477343, -0.09105004,  0.0,
     0.07958030,  0.16093020,  0.24611230,  0.33791524,
     0.44070983,  0.56261700,  0.72295684,  1.0,
], dtype=np.float32)
# 15 midpoints between adjacent NF4 levels for O(1) vectorized searchsorted quantization!
NF4_MIDS = 0.5 * (NF4_LUT[:-1] + NF4_LUT[1:])


def build_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for i in range(256):
        s = (i >> 7) & 1
        e = (i >> 3) & 0xF
        m = i & 7
        if e == 0:
            v = np.ldexp(float(m), -9)
        elif e == 15 and m == 7:
            v = 0.0
        else:
            v = np.ldexp(1.0 + m / 8.0, e - 7)
        lut[i] = -v if s else v
    return lut


def f32_to_bf16_u16_rne(arr: np.ndarray) -> np.ndarray:
    u = arr.astype(np.float32, copy=False).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u_r = u + np.uint32(0x7FFF) + lsb
    return (u_r >> 16).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def convert_layer_file(src_path: str, dst_path: str, fp8_lut: np.ndarray,
                       chunk_rows: int = 262144, max_rows: int = 0) -> dict:
    t0 = time.perf_counter()
    sha = hashlib.sha256()
    dot_sum = 0.0
    n1_sum = 0.0
    n2_sum = 0.0
    cos_cnt = 0

    with open(src_path, 'rb') as fin, open(dst_path, 'wb') as fout:
        hdr = fin.read(HEADER_SIZE)
        if len(hdr) != HEADER_SIZE or hdr[:8] != MAGIC:
            raise ValueError(f'Bad HY41ENG1 header in {src_path}')
        ver, mode, lid, n_rows, hdim, rbytes = struct.unpack('<IIIQII', hdr[8:36])
        if ver != 1 or mode not in (1, 2) or hdim != 96 or rbytes != 100:
            raise ValueError(f'Unsupported HY41ENG1 header in {src_path}: ver={ver} mode={mode} hdim={hdim} rbytes={rbytes}')
        out_rows = min(n_rows, max_rows) if max_rows > 0 else n_rows
        out_hdr = bytearray(HEADER_SIZE)
        out_hdr[0:8] = MAGIC
        struct.pack_into('<IIIQII', out_hdr, 8, 1, 3, lid, out_rows, 96, 54)
        fout.write(out_hdr)
        sha.update(out_hdr)

        done = 0
        while done < out_rows:
            n = min(chunk_rows, out_rows - done)
            raw = fin.read(n * 100)
            if len(raw) != n * 100:
                raise RuntimeError(f'Short read on {src_path} at row {done}')
            buf = np.frombuffer(raw, dtype=np.uint8).reshape(n, 100)
            scales = np.frombuffer(buf[:, 96:100].tobytes(), dtype='<f4').reshape(n, 1)
            if mode == 1:
                vals = fp8_lut[buf[:, :96]] * scales
            else:
                vals = buf[:, :96].view(np.int8).astype(np.float32) * scales

            v32 = vals.reshape(n, 3, 32)
            amax = np.max(np.abs(v32), axis=2)  # [n, 3]
            sc_u16 = f32_to_bf16_u16_rne(amax)  # [n, 3]
            sc_f32 = bf16_u16_to_f32(sc_u16)    # [n, 3]
            inv = np.where(sc_f32 > 0.0, 1.0 / np.maximum(sc_f32, 1e-30), 0.0)
            norm = v32 * inv[:, :, None]
            q_idx = np.searchsorted(NF4_MIDS, norm, side='right').astype(np.uint8)  # [n, 3, 32] in 0..15
            q_idx = np.where(sc_f32[:, :, None] > 0.0, q_idx, np.uint8(7))

            # Sample cosine on first chunk (up to 4096 rows) for instant fidelity verification!
            if cos_cnt == 0:
                m = min(n, 4096)
                dq = (NF4_LUT[q_idx[:m]] * sc_f32[:m, :, None]).reshape(m, 96)
                ref = vals[:m]
                d = np.sum(ref * dq, axis=1)
                r1 = np.linalg.norm(ref, axis=1) + 1e-12
                r2 = np.linalg.norm(dq, axis=1) + 1e-12
                dot_sum = float(np.mean(d / (r1 * r2)))
                cos_cnt = m

            q_flat = q_idx.reshape(n, 48, 2)
            packed = (q_flat[:, :, 0] | (q_flat[:, :, 1] << 4)).astype(np.uint8)  # [n, 48]
            out_chunk = np.empty((n, 54), dtype=np.uint8)
            out_chunk[:, :48] = packed
            out_chunk[:, 48:54] = sc_u16.astype('<u2').view(np.uint8).reshape(n, 6)
            ob = out_chunk.tobytes()
            fout.write(ob)
            sha.update(ob)
            done += n

    dt = time.perf_counter() - t0
    return {
        'layer_id': lid,
        'n_rows': int(out_rows),
        'bytes': HEADER_SIZE + int(out_rows) * 54,
        'sha256': sha.hexdigest(),
        'sample_cos': round(dot_sum, 6),
        'seconds': round(dt, 2),
    }


def main():
    ap = argparse.ArgumentParser(description='Convert HY41ENG1 Engram-FP8 -> Engram-NF4-G32 (mode=3, 54 B/row)')
    ap.add_argument('--src', required=True, help='Source Engram-FP8 directory')
    ap.add_argument('--dst', required=True, help='Destination Engram-NF4-G32 directory')
    ap.add_argument('--chunk-rows', type=int, default=262144)
    ap.add_argument('--max-rows', type=int, default=0, help='Optional row cap per layer for quick slice testing')
    ap.add_argument('--layers', default='1,11,21,31', help='Comma-separated layer ids to convert')
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    with open(os.path.join(args.src, 'engram_meta.json')) as f:
        meta = json.load(f)

    fp8_lut = build_fp8_e4m3fn_lut()
    wanted = [s.strip() for s in args.layers.split(',') if s.strip()]
    out_meta = dict(meta)
    out_meta['mode'] = 'nf4_g32'
    out_meta['row_bytes'] = 54
    out_meta['layers'] = {}

    sums = []
    for lk in wanted:
        linfo = dict(meta['layers'][lk])
        src_bin = os.path.join(args.src, linfo['file'])
        dst_bin = os.path.join(args.dst, linfo['file'])
        st = convert_layer_file(src_bin, dst_bin, fp8_lut, args.chunk_rows, args.max_rows)
        linfo['n_rows'] = st['n_rows']
        linfo['bytes'] = st['bytes']
        out_meta['layers'][lk] = linfo
        sums.append((st['sha256'], linfo['file']))

        src_lut = os.path.join(args.src, linfo['lookup_table_file'])
        dst_lut = os.path.join(args.dst, linfo['lookup_table_file'])
        shutil.copy2(src_lut, dst_lut)
        h_lut = hashlib.sha256(open(dst_lut, 'rb').read()).hexdigest()
        sums.append((h_lut, linfo['lookup_table_file']))
        print(f"[L{lk}] rows={st['n_rows']:,} bytes={st['bytes']:,} sample_cos={st['sample_cos']:.6f} time={st['seconds']:.2f}s", flush=True)

    meta_p = os.path.join(args.dst, 'engram_meta.json')
    meta_bytes = (json.dumps(out_meta, indent=2) + '\n').encode()
    with open(meta_p, 'wb') as f:
        f.write(meta_bytes)
    sums.append((hashlib.sha256(meta_bytes).hexdigest(), 'engram_meta.json'))

    with open(os.path.join(args.dst, 'SHA256SUMS'), 'w') as f:
        for dig, fn in sums:
            f.write(f'{dig}  {fn}\n')
    print(f'DONE: wrote {args.dst} ({len(sums)} files checksummed)')


if __name__ == '__main__':
    main()
