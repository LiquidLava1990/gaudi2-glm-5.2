#!/usr/bin/env python3
# ==================================================================================================
# quantize_glm52_mtp_head.py  —  fp8 the GLM-5.2 NATIVE MTP head (layer 78) -> glm52-fp8-l78.
#
# Stage "fp8 head" of the GLM-5.2 build. The native MTP head is BETTER than 5.1's (deeper draft, ~+20%
# accept). We fp8 it (per-tensor e4m3, scalar scale) and serve it via the EXISTING, PROVEN
# hpu-moe-ext/hpu_moe_ext/mtp_fp8_graft.py + the deepseek_mtp spec path (reused UNCHANGED — this script
# just produces the graft dir in the exact format mtp_fp8_graft.py consumes).
#
# vs tests/mtp_fp8_quant.py (the 5.1 head quantizer): that one filters to "shards present" (the 5.1
# layer-78-only dir glm51-orig-l78). GLM-5.2's layer-78 is interleaved across the FULL checkpoint's 282
# shards, so we filter by NAME (model.layers.{>=num_hidden_layers}.*) and read from /mnt/data1/GLM-5.2.
# quant_w + the _KEEP set are byte-identical to tests/mtp_fp8_quant.py (the function serving live at ITER-4).
#
# WHAT (per the proven L78 contract):
#   * fp8 (per-tensor scalar scale): the layer-78 big Linears AND its routed experts (the MTP block has
#     its own MoE; served fp8 via fp8_routed_moe, same as 5.1's 833-fp8-weight graft).
#   * KEEP fp16: norms (enorm/hnorm/*_layernorm/.norm), router gate(.weight)+e_score_correction_bias,
#     and the WHOLE DSA indexer (indexer.* — its wk uses a special int4-only loader; generic fp8 fails
#     the weight-loader: graft ITER-3). embed/lm_head are the target's (tied), not stored here.
#
# CARD-FREE: `--plan` lists what will be fp8 vs kept from shard headers (no torch). `--run` is gated on
# the full download + torch.
# ==================================================================================================
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys

SRC_DIR = "/mnt/data1/GLM-5.2"
OUT_DIR = "/mnt/fastmodels/glm52-fp8-l78"
OUT_SHARD = "l78_fp8.safetensors"
FP8_MAX = 448.0   # per-tensor e4m3fn (byte-identical to tests/mtp_fp8_quant.py)

# Kept fp16 (NEVER fp8) — mirrors tests/mtp_fp8_quant._KEEP exactly (incl. the indexer, ITER-3).
_KEEP = ("layernorm", "_norm", ".norm", "enorm", "hnorm", "e_score_correction_bias",
         "gate.weight", "indexer.")


def _is_keep(name: str) -> bool:
    return any(k in name for k in _KEEP)


def _load_config() -> dict:
    with open(os.path.join(SRC_DIR, "config.json")) as f:
        return json.load(f)


def _mtp_layer_ids(cfg: dict) -> list[int]:
    tc = cfg.get("text_config", cfg)
    n = int(tc.get("num_hidden_layers", 0))
    k = int(tc.get("num_nextn_predict_layers", 0))
    if not (n and k):
        raise RuntimeError("config has no nextn/MTP layers (num_hidden_layers/num_nextn_predict_layers)")
    return [n + i for i in range(k)]      # GLM-5.2: [78]


def _is_mtp(name: str, mtp_ids: set[int]) -> bool:
    m = re.match(r"^model\.layers\.(\d+)\.", name)
    return bool(m) and int(m.group(1)) in mtp_ids


def _iter_shard_headers(src: str):
    for path in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            yield k, v.get("dtype", "?"), v.get("shape", [])


def plan() -> int:
    cfg = _load_config()
    mtp_ids = set(_mtp_layer_ids(cfg))
    fp8: dict[str, int] = {}
    keep: dict[str, int] = {}

    def patt(name):
        return re.sub(r"\.\d+\.", ".N.", name)

    seen_mtp = 0
    for name, _dt, shape in _iter_shard_headers(SRC_DIR):
        if not _is_mtp(name, mtp_ids):
            continue
        seen_mtp += 1
        if name.endswith(".weight") and len(shape) == 2 and min(shape) >= 64 and not _is_keep(name):
            fp8[patt(name)] = fp8.get(patt(name), 0) + 1
        else:
            keep[patt(name)] = keep.get(patt(name), 0) + 1

    print("=" * 88)
    print(f"GLM-5.2 MTP-head fp8 PLAN  (MTP layer ids={sorted(mtp_ids)}, src={SRC_DIR})")
    print("=" * 88)
    print(f"\nlayer-{sorted(mtp_ids)} tensors seen in present shards: {seen_mtp}")
    print("\nWILL FP8 (per-tensor):")
    for p in sorted(fp8):
        print(f"  [fp8 ] x{fp8[p]:<5d} {p}")
    print("\nKEEP fp16 (norms / router gate / DSA indexer):")
    for p in sorted(keep):
        print(f"  [keep] x{keep[p]:<5d} {p}")
    leaked = [p for p in fp8 if _is_keep(p)]
    assert not leaked, f"KEEP tensor selected for fp8: {leaked}"
    ind = [p for p in fp8 if "indexer." in p]
    assert not ind, f"indexer leaked into fp8 (must stay fp16, ITER-3): {ind}"
    print("\nCHECK: no keep/indexer tensor selected for fp8 -> OK")
    if seen_mtp == 0:
        print("\nNOTE: no layer-78 tensors in the present shards yet (partial download). The MTP-layer "
              "shards land later; --plan will populate as they arrive. Selection logic is locked.")
    return 0


def quant_w(w):
    """[out,in] bf16 -> (fp8 [out,in], scale [1]) PER-TENSOR e4m3 (byte-identical to mtp_fp8_quant)."""
    import torch
    wf = w.to(torch.float32)
    scale = wf.abs().amax().clamp_min(1e-8) / FP8_MAX
    q = (wf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale.reshape(1).to(torch.float32)


def _assert_can_run():
    errs = []
    idx = os.path.join(SRC_DIR, "model.safetensors.index.json")
    shards = sorted(glob.glob(os.path.join(SRC_DIR, "*.safetensors")))
    m = re.search(r"-of-(\d+)\.safetensors$", shards[-1]) if shards else None
    total = int(m.group(1)) if m else None
    if not (os.path.exists(idx) and total and len(shards) >= total):
        errs.append(f"download INCOMPLETE: {len(shards)}/{total} shards, index={'ok' if os.path.exists(idx) else 'MISSING'}")
    try:
        import torch  # noqa
        import safetensors  # noqa
    except Exception as e:  # noqa: BLE001
        errs.append(f"torch/safetensors not importable: {e!r}")
    if errs:
        print("REFUSING TO RUN -- unmet gates:", file=sys.stderr)
        for e in errs:
            print("  * " + e, file=sys.stderr)
        sys.exit(2)


def real_run() -> int:
    _assert_can_run()
    import torch  # noqa
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg = _load_config()
    mtp_ids = set(_mtp_layer_ids(cfg))
    wm = json.load(open(os.path.join(SRC_DIR, "model.safetensors.index.json")))["weight_map"]
    names = sorted(n for n in wm if _is_mtp(n, mtp_ids))
    if not names:
        raise RuntimeError(f"no MTP-layer ({sorted(mtp_ids)}) tensors found in the index")
    os.makedirs(OUT_DIR, exist_ok=True)

    handles: dict[str, object] = {}

    def _read(name):
        fn = wm[name]
        if fn not in handles:
            handles[fn] = safe_open(os.path.join(SRC_DIR, fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(name)

    tensors: dict[str, object] = {}
    new_map: dict[str, str] = {}
    nq = nk = 0
    for name in names:
        w = _read(name)
        if (not _is_keep(name)) and w.dim() == 2 and min(w.shape) >= 64:
            q, s = quant_w(w)
            tensors[name] = q
            tensors[name + ".weight_scale"] = s            # graft renames .weight.weight_scale -> .weight_scale
            new_map[name] = OUT_SHARD
            new_map[name + ".weight_scale"] = OUT_SHARD
            nq += 1
        else:
            tensors[name] = w.to(torch.float16) if w.dtype == torch.bfloat16 else w
            new_map[name] = OUT_SHARD
            nk += 1
        del w
    save_file(tensors, os.path.join(OUT_DIR, OUT_SHARD), metadata={"format": "pt"})
    json.dump({"weight_map": new_map, "fp8_quantized": True, "fp8_max": FP8_MAX,
               "scheme": "per_tensor_e4m3fn", "mtp_layers": sorted(mtp_ids)},
              open(os.path.join(OUT_DIR, "model.safetensors.index.json"), "w"))
    sz = os.path.getsize(os.path.join(OUT_DIR, OUT_SHARD)) / 1e9
    print(f"[glm52-mtp-head] wrote {OUT_DIR}/{OUT_SHARD} ({sz:.1f} GB): fp8={nq} kept-fp16={nk}. "
          f"Serve via HPU_MTP_FP8_GRAFT={OUT_DIR} + --speculative-config deepseek_mtp (mtp_fp8_graft.py).")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true", help="header-only selection check (card-free, no torch)")
    g.add_argument("--run", action="store_true", help="the real quant; GATED on full download + torch")
    args = ap.parse_args(argv)
    return plan() if args.plan else real_run()


if __name__ == "__main__":
    raise SystemExit(main())
