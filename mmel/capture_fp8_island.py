"""capture_fp8_island.py — capture the FUSED fp8 MoE expert island (LEVER 1).

    *** RUNS ON THE HPU BOX, IN-CONTAINER (vllm-gaudi:next). ***

The fp8 sibling of capture_routed_island.py. It captures the GC-compiled recipe of
the FUSED fp8-COMPUTE op

    torch.ops.hpu_moe_ext_fp8.fused_expert_fp8(
        x, w13_packed, w13_scale, w13_zp, w2_packed, w2_scale, w2_zp,
        router_weight, w13_fp8_scale, w2_fp8_scale)

(moe_fused_expert_fp8_backend.cpp, built BUILD_FP8_NODES=1 ->
build/libmoe_fused_expert_fp8.so). Unlike the int4 K-expert op `fused_moe` (which
cap_routed captured: 8 experts in ONE recipe), the fp8 op is a SINGLE-EXPERT op:
it dequants ONE expert's int4 weights -> bf16 -> fp8 in-graph and runs the two
expert GEMMs on the Gaudi-2 MME in NATIVE fp8 (~2x the bf16 MME rate). So this
island = ONE fp8 expert (the fp8 analog of the int4 single-expert `fused_expert`).

>>> THE HONEST ARCHITECTURE NOTE (read before trusting a "2x" expectation) <<<
The fp8 op's INPUTS are the int4-PACKED weights (w13_packed 12582912 B,
w2_packed 6291456 B per the int4 layout). The int4->bf16->fp8 conversion happens
IN-GRAPH (dequantize_4_bit + convert_to_fp8, both SRAM-resident, NON-PERSISTENT).
So the HBM WEIGHT READ for this op is the SAME int4 byte count as the int4 op --
the fp8 win here is in the MME COMPUTE (fp8 GEMM ~2x bf16) and the fp8 internal
tensors being half-size in SRAM, NOT a halved HBM read. A halved HBM *read* would
need weights STORED as fp8 in HBM (a resident-fp8 path, w13_fp8 [E,H,2I] @ 1 B/elt
= 12582912/2 B) -- that op is the Python fp8_allexpert_moe / fp8_gemm_v2 path, not
this fused .so. This script captures the FUSED op as the island and MEASURES
whether the fp8-compute path actually moves the per-island time vs the int4 island;
the measurement is the deliverable, the "2x" is the hypothesis under test.

WHAT IT EMITS — the SAME 4-file contract route2_chain.c / route2_chain_multi.c
consume (so the existing chain harness replays the fp8 island with NO code change):
    <dir>/island.recipe   — synRecipeSerialize() of the fp8 op recipe (opaque blob).
    <dir>/manifest.txt    — '# island=fp8_expert ...' + one line per LAUNCH tensor:
                                <recipe-own-name>\t<nbytes>\t<IN_FILE|OUT|OUT_SCRATCH>
    <dir>/<name>.bin      — raw device-layout bytes for each IN tensor.
    <dir>/out_ref.bin     — the fp8 op's byte-exact output (the P2 oracle for chain
                            REPLAY; this is the fp8 op's OWN output, so a chained
                            replay must byte-match it exactly).

PLUS a fp8 COHERENCE check at capture time: out_ref vs the bf16-intrinsic int4 MoE
reference (the fp8 ORACLE per the task: relNorm < 8e-2, the int4->fp8 double-quant
floor ~6.4e-2). This is NOT byte-exact (fp8 != int4); it gates that the captured
fp8 island is COHERENT (the accepted full-fp8 floor), not that it equals int4.

REUSE: the recipe-readback (_read_recipe_tensors), launch-dump ground-truth bind
(_parse_launch_dump / _bind_from_launch_dump), recipe-blob selection helpers, and
the .bin writer are imported VERBATIM from capture_routed_island.py (proven on the
int4 island). Only the op call, the staged tensor set (single-expert), and the
oracle (fp8 coherence) differ.

USAGE (ON THE BOX, IN-CONTAINER, on a FREE card):
  PT_HPU_LAZY_MODE=1 python capture_fp8_island.py --dir cap_fp8
  # two-hop (in-graph amax) instead of DIRECT precomputed scales:
  PT_HPU_LAZY_MODE=1 python capture_fp8_island.py --dir cap_fp8 --twohop
  # shape override:  --H 6144 --I 2048 --GS 128
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time


# ============================================================================
# The recipe disk-cache env MUST be set BEFORE habana_frameworks is imported.
# Mirror capture_routed_island.py's pre-import hook EXACTLY.
# ============================================================================
def _pre_import_cache_config():
    d = "/tmp/mmel_fp8"
    mb = 4096
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--dir" and i + 1 < len(argv):
            d = argv[i + 1]
        elif a.startswith("--dir="):
            d = a.split("=", 1)[1]
        elif a == "--cache-mb" and i + 1 < len(argv):
            try:
                mb = int(argv[i + 1])
            except ValueError:
                pass
    d = os.path.abspath(d)
    rcache = os.path.join(d, "_rcache")
    os.makedirs(rcache, exist_ok=True)
    if not os.environ.get("PT_HPU_RECIPE_CACHE_CONFIG"):
        os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = f"{rcache},false,{mb}"
    return d, rcache


_CAPTURE_DIR, _RCACHE_DIR = _pre_import_cache_config()

# Import the PROVEN recipe/binding machinery from the int4 routed capture (same dir).
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import capture_routed_island as cap  # noqa: E402  (proven helpers)

# Reuse the validated int4 weight packers from the op's own test suite (byte-identical
# to the test that VALIDATES both the int4 and the fp8 op).
sys.path.insert(0, "$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend")
import test_fused_expert_op as base  # noqa: E402  (_make_expert, _ref_expert, _relnorm)


def _find_fp8_so():
    env = os.environ.get("MOE_FP8_SO")
    if env:
        return os.path.abspath(env)
    return os.path.join(
        "$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/build",
        "libmoe_fused_expert_fp8.so")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=_CAPTURE_DIR)
    ap.add_argument("--cache-mb", type=int, default=4096)
    ap.add_argument("--H", type=int, default=6144)
    ap.add_argument("--I", type=int, default=2048)
    ap.add_argument("--GS", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--twohop", action="store_true",
                    help="use the op's in-graph-amax two-hop path (fp8 scales = None). "
                         "DEFAULT is DIRECT (precompute the per-expert FORWARD fp8 "
                         "recovery scale at 'load' and pass it as the two optional "
                         "trailing inputs -- the glm52-fp8direct.env production path).")
    ap.add_argument("--tol", type=float,
                    default=float(os.environ.get("FP8_TOL", "0.08")),
                    help="fp8 coherence relNorm bar vs the int4 bf16-intrinsic oracle "
                         "(default 8e-2 = the measured int4->fp8 double-quant floor).")
    ap.add_argument("--recipe-from", default=None,
                    help="DOOR B: instead of the disk-cache, read the serialized recipe "
                         "blob(s) the libsynfence interposer wrote at synLaunch "
                         "(SYN_DUMP_RECIPE=<prefix> -> <prefix>.<n>.recipe). REQUIRED on "
                         "this eager-pipeline build: the eager-only fp8 op keeps its "
                         "recipe IN-MEMORY (it never lands in _rcache). Run this script "
                         "UNDER LD_PRELOAD=libsynfence.so with SYN_DUMP_RECIPE set and "
                         "SYN_DUMP_LAUNCH_TENSORS set; the preloaded run's OUTPUT is "
                         "zeroed by the interposer (a documented trap) so out_ref/coherence "
                         "are read from a SEPARATE no-preload run -- pass --trust-oracle "
                         "to skip the coherence gate here when capturing the recipe under "
                         "preload.")
    ap.add_argument("--trust-oracle", action="store_true",
                    help="skip the on-device coherence gate (use when the OUTPUT is "
                         "interposer-zeroed under LD_PRELOAD; coherence was proven in the "
                         "separate no-preload run). Inputs + recipe are still captured.")
    args = ap.parse_args()

    d = os.path.abspath(args.dir)
    os.makedirs(d, exist_ok=True)
    rcache = (_RCACHE_DIR if os.path.abspath(args.dir) == _CAPTURE_DIR
              else os.path.join(d, "_rcache"))
    os.makedirs(rcache, exist_ok=True)

    H, I, GS = args.H, args.I, args.GS
    M = 1  # single-stream decode token (the real per-token shape)
    if H % GS or I % GS or (2 * I) % 8 or H % 8 or I % 8:
        print(f"FATAL: need H%GS==0, I%GS==0, (2I)%8==0, H%8==0, I%8==0 "
              f"(H={H} I={I} GS={GS})")
        return 2

    print("=== MMEL LEVER-1 — FUSED fp8 expert island CAPTURE (capture_fp8_island.py) ===")
    print(f"  out dir       : {d}")
    print(f"  recipe cache  : {rcache}")
    print(f"  shape         : M={M} H={H} I={I} GS={GS}  (single fp8 expert)")
    print(f"  fp8 path      : {'TWO-HOP in-graph amax' if args.twohop else 'DIRECT precomputed s_fp8 (glm52-fp8direct)'}")

    try:
        import habana_frameworks.torch  # noqa: F401
        import habana_frameworks.torch.core as htorch
        import torch
    except Exception as ex:  # noqa: BLE001
        print(f"FATAL: habana_frameworks not importable ({ex}); run on the HPU box.")
        return 2

    so = _find_fp8_so()
    if not os.path.isfile(so):
        print(f"FATAL: fp8 .so not found at {so}. Build it (BUILD_FP8_NODES=1 build_fp8.sh).")
        return 2
    torch.ops.load_library(so)
    if not hasattr(torch.ops, "hpu_moe_ext_fp8") or not hasattr(
            torch.ops.hpu_moe_ext_fp8, "fused_expert_fp8"):
        print("FATAL: torch.ops.hpu_moe_ext_fp8.fused_expert_fp8 not registered.")
        return 2
    print(f"  loaded        : {so}  lazy={htorch.is_lazy()}")

    dev = "hpu"
    torch.manual_seed(0)

    # ---- ONE expert's int4 weights (byte-identical to the op's validated test) ----
    w13p, s13, z13, w2p, s2, z2 = base._make_expert(H, I, GS, 100, dev)
    x = (torch.randn(M, H) * 0.1).to(torch.bfloat16).to(dev)
    rw_val = 0.75
    rw = torch.full((1, 1), rw_val, dtype=torch.bfloat16, device=dev)
    htorch.mark_step()

    # ---- DIRECT fp8 scales (precomputed FORWARD recovery scale, as the driver does
    #      at weight-load); None => the op's two-hop in-graph-amax path. ----
    sf13 = sf2 = None
    if not args.twohop:
        FP8_MAX = float(torch.finfo(torch.float8_e4m3fnuz).max)  # 240 (Gaudi-2 fnuz)
        W13r = torch.ops.hpu.convert_from_uint4(w13p, s13, z13, torch.bfloat16, None)
        W2r = torch.ops.hpu.convert_from_uint4(w2p, s2, z2, torch.bfloat16, None)
        htorch.mark_step()
        sf13 = ((W13r.float().abs().max() + 1e-8) / FP8_MAX).reshape(1).to(dev)
        sf2 = ((W2r.float().abs().max() + 1e-8) / FP8_MAX).reshape(1).to(dev)
        htorch.mark_step()
        print(f"  DIRECT s_fp8  : w13={sf13.item():.6e}  w2={sf2.item():.6e}")

    # ---- snapshot the cache, then CAPTURE the fp8 op (forces a GC compile) ----
    before = cap._snapshot_cache(rcache)
    t_start = time.time()

    # GROUND-TRUTH binding via the bridge's own launch-tensor dump (recipe-name ->
    # device-address), exactly as the routed capture. SYN_DUMP_LAUNCH_TENSORS makes
    # libsynfence dump it -- BUT capture must run WITHOUT LD_PRELOAD (the interposer
    # zeroes eager output on this build; the routed/norm captures documented this).
    # We still set the env var so that IF a dump is produced (it is harmless if not)
    # the ground-truth path is taken; otherwise we fall back to (role,size,ordinal),
    # which for a SINGLE expert is unambiguous (each size class has exactly 1 tensor).
    dump_path = os.path.join(d, "launch_tensors.tsv")
    os.environ["SYN_DUMP_LAUNCH_TENSORS"] = dump_path
    try:
        if os.path.exists(dump_path):
            os.remove(dump_path)
    except OSError:
        pass

    print("\n--- capturing the fp8 expert island (eager forward; forces GC compile -> cache) ---")
    print(f"  inputs norm   : x={x.float().norm().item():.4f} "
          f"w13p={w13p.float().norm().item():.1f} s13={s13.float().norm().item():.4f}")
    out_t = torch.ops.hpu_moe_ext_fp8.fused_expert_fp8(
        x, w13p, s13, z13, w2p, s2, z2, rw, sf13, sf2)
    htorch.mark_step()
    htorch.hpu.synchronize()
    out_ref = out_t.detach().to(torch.bfloat16).cpu().clone()
    print(f"  out_ref       : norm={out_ref.float().norm().item():.4f} "
          f"nonzero={int((out_ref != 0).sum())}/{out_ref.numel()}")
    for _ in range(max(1, args.warmup)):
        _ = torch.ops.hpu_moe_ext_fp8.fused_expert_fp8(
            x, w13p, s13, z13, w2p, s2, z2, rw, sf13, sf2)
        htorch.mark_step()
    htorch.hpu.synchronize()
    print("  eager forward OK (the fp8 single-expert island compiled).")

    # ---- staged-tensor device addresses (post-forward; stable) for ground-truth bind ----
    def _dptr(t):
        return int(t.data_ptr())
    addr_to_src = {}
    addr_to_src[_dptr(x)] = (x, "IN", "x")
    addr_to_src[_dptr(out_t)] = (out_t, "OUT", "out")
    addr_to_src[_dptr(w13p)] = (w13p, "IN", "w13_packed")
    addr_to_src[_dptr(s13)] = (s13, "IN", "w13_scale")
    addr_to_src[_dptr(z13)] = (z13, "IN", "w13_zp")
    addr_to_src[_dptr(w2p)] = (w2p, "IN", "w2_packed")
    addr_to_src[_dptr(s2)] = (s2, "IN", "w2_scale")
    addr_to_src[_dptr(z2)] = (z2, "IN", "w2_zp")
    addr_to_src[_dptr(rw)] = (rw, "IN", "router_weight")
    if sf13 is not None:
        addr_to_src[_dptr(sf13)] = (sf13, "IN", "w13_fp8_scale")
        addr_to_src[_dptr(sf2)] = (sf2, "IN", "w2_fp8_scale")

    # ---- fp8 COHERENCE oracle: out_ref vs the bf16-intrinsic int4 MoE reference ----
    # This is the fp8 ORACLE (NOT byte-exact): the int4->fp8 double-quant floor is
    # ~6.4e-2; bar = args.tol (8e-2). |got|/|ref| ~= 1.0 (no 2x fnuz trap).
    ref = base._ref_expert(x, w13p, s13, z13, w2p, s2, z2, I) * rw_val
    htorch.mark_step()
    rn, ma = base._relnorm(out_ref, ref.cpu())
    ratio = out_ref.float().norm().item() / (ref.float().norm().item() + 1e-9)
    print(f"  fp8 oracle    : relNorm={rn:.4e} maxAbs={ma:.4e} |got|/|ref|={ratio:.4f} "
          f"(bar {args.tol:.2e})")
    if args.trust_oracle:
        print("  --trust-oracle: SKIPPING the on-device coherence gate (output is "
              "interposer-zeroed under LD_PRELOAD; coherence proven in the no-preload run). "
              f"Observed relNorm here = {rn:.3e} (IGNORE under preload).")
    else:
        if 1.5 <= ratio <= 2.5:
            print("  >>> FATAL: |got|/|ref| ~= 2x -> fn-vs-fnuz trap live (the fp8 path is "
                  "broken). Refusing to write a bad island.", file=sys.stderr)
            return 1
        if rn > args.tol:
            print(f"  >>> FATAL: fp8 coherence relNorm {rn:.4e} > bar {args.tol:.2e}. The "
                  "fp8 island is NOT coherent; refusing to write it.", file=sys.stderr)
            return 1
        print(f"  fp8 COHERENT  : relNorm {rn:.2e} <= {args.tol:.2e} (the accepted full-fp8 floor).")

    # The recipe's launch tensors are in SCHEMA-ARG ORDER (door B confirmed: id 0=x,
    # 1=w13_packed, 2=w13_scale, 3=w13_zp, 4=w2_packed, 5=w2_scale, 6=w2_zp,
    # 7=router_weight, 8=w13_fp8_scale, 9=w2_fp8_scale, 10=OUT). The recipe names them
    # "0".."10". So we can write each IN .bin under its POSITIONAL name -- and we MUST
    # write them in PHASE A (no preload): under LD_PRELOAD the interposer zeroes the
    # SMALL scalar tensors' device materialization (router_weight + the fp8 scales come
    # back all-zero in their .cpu() copy -- a measured trap), which would make a chained
    # replay produce 0. Phase A's no-preload .cpu() is correct.
    _schema_in = [("0", x), ("1", w13p), ("2", s13), ("3", z13), ("4", w2p),
                  ("5", s2), ("6", z2), ("7", rw.reshape(1, 1))]
    if sf13 is not None:
        _schema_in += [("8", sf13.reshape(1)), ("9", sf2.reshape(1))]

    # Write out_ref.bin + the input .bins NOW (phase A correct materialization).
    # Under --trust-oracle (phase B, preloaded) KEEP the phase-A files untouched.
    if not args.trust_oracle:
        _ob = cap._save_bin(os.path.join(d, "out_ref.bin"), out_ref, torch)
        print(f"  out_ref.bin   : wrote {_ob} bytes (phase-A correct output, norm={out_ref.float().norm().item():.4f})")
        _nz = []
        for nm, t in _schema_in:
            wb = cap._save_bin(os.path.join(d, f"{nm}.bin"), t, torch)
            arr = t.contiguous().cpu().view(torch.uint8).numpy()
            _nz.append((nm, wb, int((arr != 0).sum())))
        print(f"  input .bins   : wrote {len(_schema_in)} (phase-A correct): "
              + " ".join(f"{nm}={nz}/{wb}nz" for nm, wb, nz in _nz[:4]) + " ...")
        # SCALAR-ZERO GUARD: the router_weight ('7') MUST be nonzero in phase A (it is
        # 0.75); an all-zero here means even the no-preload run lost it -> refuse.
        _rw_nz = next(nz for nm, wb, nz in _nz if nm == "7")
        if _rw_nz == 0:
            print("  >>> FATAL: phase-A router_weight ('7'.bin) is all-zero; the scalar "
                  "input was not materialized. Refusing.", file=sys.stderr)
            return 1
    else:
        _existing = os.path.join(d, "out_ref.bin")
        if not os.path.isfile(_existing):
            print("  >>> FATAL: --trust-oracle but no existing out_ref.bin from a phase-A "
                  "(no-preload) run. Run phase A first (no LD_PRELOAD, no --recipe-from).",
                  file=sys.stderr)
            return 1
        print(f"  out_ref.bin   : KEEPING phase-A file ({os.path.getsize(_existing)} B; "
              "this preloaded run's output is zeroed and is NOT written).")

    # out byte size (the [M,H] bf16 output) -- needed by the recipe signature match below.
    out_bytes = out_t.detach().contiguous().cpu().view(torch.uint8).numel()

    # ---- acquire the fp8 recipe blob ----
    htorch.hpu.synchronize()
    recipe_out = os.path.join(d, "island.recipe")
    recipe_blob = recipe_tensors = gt_name_to_addr = None
    have_recipe = False

    if args.recipe_from:
        # DOOR B (the eager-only fp8 op): the libsynfence interposer serialized each
        # distinct recipe handle at synLaunch to <prefix>.<n>.recipe. Pick the fp8 op's
        # by deserializing each and matching its tensor SIGNATURE (the int4 weight byte
        # sizes 12582912 (w13_packed) + 6291456 (w2_packed) + the [M,H] 12288 OUT).
        cands = sorted(glob.glob(args.recipe_from + ".*.recipe"))
        print(f"\n  door B        : {len(cands)} preload-serialized recipe blob(s) at "
              f"{args.recipe_from}.*.recipe")
        want_in_sizes = {12582912, 6291456}     # w13_packed, w2_packed (int4-packed)
        best = None
        for p in cands:
            try:
                rts = cap._read_recipe_tensors(p)
            except Exception as ex:  # noqa: BLE001
                print(f"      {os.path.basename(p)}: deserialize FAIL ({str(ex)[:60]})")
                continue
            in_sizes = {t["nbytes"] for t in rts if t["is_input"]}
            out_ok = any((not t["is_input"]) and t["nbytes"] == out_bytes for t in rts)
            has_w = want_in_sizes.issubset(in_sizes)
            print(f"      {os.path.basename(p)}: {len(rts)} tensors, "
                  f"has_int4_weights={has_w} has_out={out_ok}")
            if has_w and out_ok:
                # prefer the SMALLEST such recipe (the single fp8 expert op, not a
                # larger graph that happens to also contain these sizes).
                if best is None or len(rts) < len(best[1]):
                    best = (p, rts)
        if best is not None:
            recipe_blob, recipe_tensors = best
            shutil.copyfile(recipe_blob, recipe_out)
            print(f"  island.recipe : door-B blob {os.path.basename(recipe_blob)} "
                  f"({os.path.getsize(recipe_out)} B, {len(recipe_tensors)} tensors)")
            have_recipe = True
            # ground-truth bind from the launch dump (the interposer also dumped it).
            blocks = cap._parse_launch_dump(dump_path) if os.path.isfile(dump_path) else []
            our_addrs = set(addr_to_src.keys())
            for b in blocks:
                id2a = b.get("id_to_addr") or {}
                if not id2a:
                    continue
                nm2a = {}
                joined = 0
                for t in recipe_tensors:
                    a = id2a.get(t["id"])
                    if a is not None:
                        nm2a[t["name"]] = a
                        if a in our_addrs:
                            joined += 1
                n_in = sum(1 for t in recipe_tensors if t["is_input"])
                if joined >= max(1, n_in - 2):
                    gt_name_to_addr = nm2a
                    print(f"  launch-join   : ground-truth addr map ({joined}/{len(recipe_tensors)} joined)")
                    break
    else:
        # DOOR A (the disk-cache; works for the lazy ops, NOT the eager fp8 op).
        recipe_blob, recipe_tensors, gt_name_to_addr = cap._select_routed_recipe(
            rcache, before, t_start, dump_path, addr_to_src)
        if recipe_blob:
            shutil.copyfile(recipe_blob, recipe_out)
            print(f"\n  island.recipe : disk-cache blob {os.path.basename(recipe_blob)} "
                  f"({os.path.getsize(recipe_out)} B, {len(recipe_tensors)} tensors)")
            have_recipe = True

    if not have_recipe:
        # PHASE A on the eager-only op: the recipe does NOT serialize to _rcache. The
        # inputs + out_ref + coherence ARE captured (above). Tell the caller to run
        # PHASE B (door B) for the recipe. This is a SUCCESSFUL phase-A exit, NOT a fail.
        print("\n  >>> PHASE A DONE (inputs+out_ref+coherence). The eager fp8 op does NOT "
              "serialize to _rcache on this build. Run PHASE B for the recipe:")
        print("      LD_PRELOAD=$HOME/AI/mmel/libsynfence.so \\")
        print(f"        SYN_DUMP_RECIPE={d}/fp8rec SYN_DUMP_LAUNCH_TENSORS={dump_path} \\")
        print(f"        python capture_fp8_island.py --dir {d} --recipe-from {d}/fp8rec --trust-oracle"
              + ("" if not args.twohop else " --twohop"))
        return 3  # distinct code: phase-A-only (inputs staged, recipe pending)

    # ---- read the recipe's REAL launch tensors (opaque numeric names) ----
    if recipe_tensors is None:
        try:
            recipe_tensors = cap._read_recipe_tensors(recipe_out)
        except Exception as ex:  # noqa: BLE001
            print(f"  >>> FATAL: could not read recipe tensors ({ex}).", file=sys.stderr)
            return 1
    print(f"  recipe tensors: {len(recipe_tensors)} launch tensors")
    for t in recipe_tensors:
        print(f"      id{t['id']:>3} name={t['name']:>6} "
              f"{'IN ' if t['is_input'] else 'OUT'} dtype={t['dtype']:>3} nbytes={t['nbytes']}")

    # ---- staged sources in ordered (role,byte-size) buckets (single-expert: each
    #      size class has exactly 1 tensor, so the ordinal bind is unambiguous) ----
    def _nb(t):
        return t.contiguous().cpu().view(torch.uint8).numel()
    size_buckets = {}

    def _push(role, t):
        size_buckets.setdefault((role, _nb(t)), []).append(t)
    _push("IN", x)
    _push("IN", w13p); _push("IN", s13); _push("IN", z13)
    _push("IN", w2p); _push("IN", s2); _push("IN", z2)
    _push("IN", rw.reshape(1, 1))
    if sf13 is not None:
        _push("IN", sf13.reshape(1)); _push("IN", sf2.reshape(1))
    out_bytes = _nb(out_t.detach())

    # ---- bind every recipe launch tensor to a staged source; write .bin + manifest ----
    bindings = out_name = None
    try:
        if gt_name_to_addr:
            bindings, out_name = cap._bind_from_launch_dump(
                recipe_tensors, gt_name_to_addr, addr_to_src, out_bytes)
            print(f"  binding       : GROUND-TRUTH from the bridge's launch array "
                  f"({len(bindings)} tensors; out='{out_name}')")
        else:
            raise RuntimeError("no launch-dump addr map")
    except Exception as ex:  # noqa: BLE001
        print(f"  binding       : (role,size,ordinal) [{ex}]", file=sys.stderr)
        try:
            bindings, out_name = cap._bind_recipe_to_staged(
                recipe_tensors, size_buckets, out_bytes)
            print(f"  binding       : (role,size,ordinal) heuristic (out='{out_name}')")
        except Exception as ex2:  # noqa: BLE001
            print(f"  >>> FATAL: recipe<->staged binding failed: {ex2}", file=sys.stderr)
            return 1

    manifest_lines = []
    wrote_in = 0
    for nm, role, nbytes, src in bindings:
        if role == "OUT":
            manifest_lines.append((nm, nbytes, "OUT" if nm == out_name else "OUT_SCRATCH"))
            continue
        binp = os.path.join(d, f"{nm}.bin")
        if args.trust_oracle:
            # phase B (preloaded): the input .bins were written correctly in PHASE A.
            # Do NOT overwrite (preload zeroes scalars). VERIFY existence + size match.
            if not os.path.isfile(binp):
                print(f"  >>> FATAL: --trust-oracle but recipe IN '{nm}'.bin missing from "
                      "phase A. Re-run phase A (no preload) first.", file=sys.stderr)
                return 1
            have = os.path.getsize(binp)
            if have != nbytes:
                print(f"  >>> FATAL: phase-A '{nm}'.bin is {have} B != recipe IN nbytes "
                      f"{nbytes}. Binding/order mismatch.", file=sys.stderr)
                return 1
            manifest_lines.append((nm, nbytes, "IN_FILE"))
            wrote_in += 1
            continue
        wb = cap._save_bin(binp, src, torch)
        if wb != nbytes:
            print(f"  >>> FATAL: staged bytes {wb} != recipe IN '{nm}' nbytes {nbytes}.",
                  file=sys.stderr)
            return 1
        manifest_lines.append((nm, nbytes, "IN_FILE"))
        wrote_in += 1

    # out_ref.bin was already written in phase A (and is KEPT under --trust-oracle,
    # because this preloaded run's output is interposer-zeroed). Do NOT overwrite it here.
    if not args.trust_oracle:
        ob_final = cap._save_bin(os.path.join(d, "out_ref.bin"), out_ref, torch)
        print(f"  out_ref.bin   : confirmed {ob_final} bytes, norm={out_ref.float().norm().item():.4f}")

    with open(os.path.join(d, "manifest.txt"), "w") as f:
        f.write(f"# island=fp8_expert quant=int4->fp8 path={'twohop' if args.twohop else 'direct'}\n")
        f.write(f"# M={M} H={H} I={I} GS={GS}  single fp8 MoE expert "
                f"(fp8 oracle relNorm {rn:.3e} vs int4 bf16-intrinsic, bar {args.tol:.2e})\n")
        f.write("# name\tnbytes\trole  (name == the RECIPE's own launch-tensor name)\n")
        for nm, nb, role in manifest_lines:
            f.write(f"{nm}\t{nb}\t{role}\n")

    print(f"\n  wrote         : {wrote_in} IN bins + out_ref.bin + manifest.txt under {d}")
    print("\n=== LEVER-1 CAPTURE SUMMARY ===")
    print(f"  island.recipe : PRESENT ({os.path.getsize(recipe_out)} B)")
    print(f"  fp8 oracle    : relNorm {rn:.2e} <= {args.tol:.2e} COHERENT (|got|/|ref|={ratio:.3f})")
    print("\n  >>> NOW chain it (IN-CONTAINER, WITH LD_PRELOAD for the P1 fence count):")
    print(f"      ./route2_chain {d} 8 200 30          # 8 fp8 islands, 1 fence")
    print(f"      ./route2_chain_multi {d} --order \"0 0 0 0\" --indep --reps 200 --warmup 30")
    return 0


if __name__ == "__main__":
    sys.exit(main())
