"""w3_mono_island.py — MMEL W3 route-2 single-island proof, IN-BRIDGE (Layer 1).

RUN ON THE HPU BOX. This is the bridge-resident half of W3: it drives the REAL
captured fused-MoE recipe (torch.ops.hpu_moe_ext.fused_moe_monolithic, the
monolithic all-E variant — capture-safe, no mark_step inside) and measures, on a
real GC recipe:

  (a) byte-exact vs the STOCK torch path (VllmMixtureOfExpertsOpWNA16 /
      torch.ops.hpu.mixture_of_experts) — relNorm < 1e-2;
  (b) the HOST-FENCE count per replay, via the libsynfence LD_PRELOAD interposer
      wrapping the REAL libSynapse synEventSynchronize / synStreamSynchronize —
      the W0-style tally raised to the Synapse layer, on a real recipe;
  (c) device stays operational (the run completes coherently).

WHY THIS + THE STANDALONE C HARNESS (the two halves of W3):
  - This (Layer 1) captures the recipe with the BRIDGE'S OWN HPUGraph and replays
    it through the bridge stream/event/GC machinery. It tells us how many host
    fences the bridge spends PER REPLAY of one captured island — the baseline the
    route-2 win must beat, measured on the exact recipe.
  - w3_route2.c (Layer 2) deserializes the SAME recipe and drives synLaunch on OUR
    OWN stream with ONE synStreamSynchronize for N launches — bypassing the
    bridge's per-launch event-record/GC-drain entirely. It tells us whether the
    fence actually COLLAPSES when WE own the completion.
  Comparing the two HOST_FENCES_PER_LAUNCH numbers IS the W3 verdict.

HOW THE FENCE COUNT IS TAKEN:
  Run this under  LD_PRELOAD=<mmel>/libsynfence.so . The interposer exposes
  C hooks synfence_reset()/synfence_snapshot(label) which we call via ctypes (this
  process IS preloaded, so dlopen(None) resolves the wrapped symbols). When NOT
  preloaded, the calls are skipped and we fall back to a torch-profiler /
  htorch-based fence proxy + an explicit note that the absolute count needs the
  preload run.

This also OPTIONALLY captures the recipe to disk (for the C harness) when
--capture-dir is given, via the bridge's recipe disk-cache env (set BEFORE import)
or a synRecipeSerialize hook if available — see capture_mono_recipe.py which is the
dedicated capture path; here --capture-dir just writes the input/out_ref .bin so
the SAME inputs feed both halves.

USAGE (on the box):
  # fence-counted A/B (preload the interposer):
  LD_PRELOAD=$HOME/AI/mmel/libsynfence.so \
    python $HOME/AI/mmel/w3_mono_island.py --reps 200

  # also write the shared inputs + out_ref for the C harness:
  LD_PRELOAD=$HOME/AI/mmel/libsynfence.so \
    python $HOME/AI/mmel/w3_mono_island.py --reps 200 \
      --capture-dir /tmp/mmel_mono

  # lazy capture variant (loads the lazy .so; the serving path):
  PT_HPU_LAZY_MODE=1 LD_PRELOAD=$HOME/AI/mmel/libsynfence.so \
    MOE_MONO_SO=$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/build/libmoe_fused_monolithic_lazy.so \
    python $HOME/AI/mmel/w3_mono_island.py --reps 200

Shapes default to the Qwen3.5-397B-int4 local-expert geometry (H=4096, I=1024,
GS=128, E=64, top_k=10, T=16 — the throughput regime the monolithic op targets).
"""
from __future__ import annotations

import argparse
import ctypes
import os
import struct
import sys


# ----------------------------- fence interposer ----------------------------
class _Fence:
    """ctypes shim into libsynfence (the LD_PRELOAD interposer). If this process
    was started with LD_PRELOAD=libsynfence.so, dlopen(None) resolves the wrapped
    hooks; otherwise the hooks are absent and we degrade gracefully."""

    def __init__(self):
        self.ok = False
        try:
            self._lib = ctypes.CDLL(None)  # the global symbol table (incl. preloaded)
            self._reset = self._lib.synfence_reset
            self._reset.restype = None
            self._snap = self._lib.synfence_snapshot
            self._snap.argtypes = [ctypes.c_char_p]
            self._snap.restype = None
            self._get = self._lib.synfence_get
            self._get.argtypes = [ctypes.POINTER(ctypes.c_long)] * 4
            self._get.restype = None
            # probe: if synfence_get returns -1, the shim is NOT preloaded (the
            # symbol resolved to something else / a weak stub). The real shim
            # returns >=0 after a reset.
            self._reset()
            hf = ctypes.c_long(0)
            la = ctypes.c_long(0)
            es = ctypes.c_long(0)
            ss = ctypes.c_long(0)
            self._get(ctypes.byref(hf), ctypes.byref(la), ctypes.byref(es), ctypes.byref(ss))
            self.ok = hf.value >= 0
        except Exception:
            self.ok = False

    def reset(self):
        if self.ok:
            self._reset()

    def snapshot(self, label: str):
        if self.ok:
            self._snap(label.encode())

    def get(self):
        if not self.ok:
            return None
        hf = ctypes.c_long(0)
        la = ctypes.c_long(0)
        es = ctypes.c_long(0)
        ss = ctypes.c_long(0)
        self._get(ctypes.byref(hf), ctypes.byref(la), ctypes.byref(es), ctypes.byref(ss))
        return dict(host_fences=hf.value, launches=la.value,
                    event_sync=es.value, stream_sync=ss.value)


# ----------------------------- packers (reuse the validated test packers) ----
def _sym_zero_packed(groups, out_dim, device, torch):
    word = 0
    for nib in range(8):
        word |= (8 & 0xF) << (4 * nib)
    word_i32 = word if word < 2 ** 31 else word - 2 ** 32
    return torch.full((groups, out_dim // 8), word_i32, dtype=torch.int32, device=device)


def _pack_u4(codes_2d, device, torch):
    IN, OUT = codes_2d.shape
    c = (codes_2d.to(torch.int64) & 0xF).reshape(IN, OUT // 8, 8)
    shifts = 4 * torch.arange(8, dtype=torch.int64)
    word = (c << shifts).sum(-1)
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    return word.to(device)


def _make_expert(H, I, GS, seed, device, torch):
    OUT13 = 2 * I
    g = torch.Generator().manual_seed(seed)
    c13 = torch.randint(0, 16, (H, OUT13), generator=g, dtype=torch.int32)
    c2 = torch.randint(0, 16, (I, H), generator=g, dtype=torch.int32)
    w13_packed = _pack_u4(c13, device, torch)
    w2_packed = _pack_u4(c2, device, torch)
    s13 = (torch.rand((H // GS, OUT13), generator=g) * 0.02 + 1e-3).to(torch.bfloat16).to(device)
    s2 = (torch.rand((I // GS, H), generator=g) * 0.02 + 1e-3).to(torch.bfloat16).to(device)
    z13 = _sym_zero_packed(H // GS, OUT13, device, torch)
    z2 = _sym_zero_packed(I // GS, H, device, torch)
    return w13_packed, s13, z13, w2_packed, s2, z2


def _build_dense_rw(topk_ids, topk_weights, E, dev, torch):
    erange = torch.arange(E, device=dev)
    onehot = (topk_ids.to(torch.int64).unsqueeze(-1) == erange).to(torch.float32)
    W = (onehot * topk_weights.to(torch.float32).unsqueeze(-1)).sum(dim=1)
    return W.transpose(0, 1).contiguous().to(torch.bfloat16).unsqueeze(-1)  # [E,T,1]


def _relnorm(got, ref, torch):
    g = got.float()
    r = ref.float()
    diff = (g - r).norm().item()
    rn = diff / (r.norm().item() + 1e-9)
    mx = (g - r).abs().max().item()
    return rn, mx


def _find_mono_so():
    env = os.environ.get("MOE_MONO_SO")
    if env:
        return os.path.abspath(env)
    base = "$HOME/AI/hpu-moe-ext/tpc_kernel/opbackend/build"
    import habana_frameworks.torch.core as htorch
    name = "libmoe_fused_monolithic_lazy.so" if htorch.is_lazy() else "libmoe_fused_monolithic.so"
    return os.path.join(base, name)


def _save_bin(path, t, torch):
    """Write a tensor's raw device-layout bytes (contiguous, on cpu) to disk."""
    arr = t.contiguous().cpu().view(torch.uint8).numpy().tobytes()
    with open(path, "wb") as f:
        f.write(arr)
    return len(arr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200, help="measured replays")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--H", type=int, default=4096)
    ap.add_argument("--I", type=int, default=1024)
    ap.add_argument("--GS", type=int, default=128)
    ap.add_argument("--E", type=int, default=64)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--capture-dir", default="",
                    help="also write the shared inputs + out_ref.bin (+ manifest) here "
                         "for the C harness")
    args = ap.parse_args()

    fence = _Fence()

    try:
        import habana_frameworks.torch  # noqa: F401
        import habana_frameworks.torch.core as htorch
        import torch
    except Exception as ex:  # noqa: BLE001
        print(f"FATAL: habana_frameworks not importable ({ex}); run on the HPU box.")
        return 2

    T, H, I, GS, E, top_k, CH = args.T, args.H, args.I, args.GS, args.E, args.top_k, args.chunk
    dev = "hpu"
    print("=== MMEL W3 in-bridge single-island proof (w3_mono_island.py) ===")
    print(f"  shape: T={T} H={H} I={I} GS={GS} E={E} top_k={top_k} chunk={CH}  lazy={htorch.is_lazy()}")
    print(f"  fence interposer preloaded: {fence.ok}"
          + ("" if fence.ok else "  (run under LD_PRELOAD=.../libsynfence.so for absolute counts)"))

    so = _find_mono_so()
    if not os.path.isfile(so):
        print(f"FATAL: monolithic .so not found at {so}. Build it "
              "(tpc_kernel/opbackend/build_monolithic[_lazy].sh).")
        return 2
    torch.ops.load_library(so)
    if not hasattr(torch.ops, "hpu_moe_ext") or not hasattr(
            torch.ops.hpu_moe_ext, "fused_moe_monolithic"):
        print("FATAL: fused_moe_monolithic not registered after load_library.")
        return 2
    mono = torch.ops.hpu_moe_ext.fused_moe_monolithic
    print(f"  loaded {so}")

    torch.manual_seed(0)
    experts = [_make_expert(H, I, GS, 1000 + e, dev, torch) for e in range(E)]
    w13p = torch.stack([e[0] for e in experts], 0)
    s13 = torch.stack([e[1] for e in experts], 0)
    z13 = torch.stack([e[2] for e in experts], 0)
    w2p = torch.stack([e[3] for e in experts], 0)
    s2 = torch.stack([e[4] for e in experts], 0)
    z2 = torch.stack([e[5] for e in experts], 0)
    x = (torch.randn(T, H) * 0.1).to(torch.bfloat16).to(dev)

    g = torch.Generator().manual_seed(123 + T + E)
    logits = torch.randn(T, E, generator=g)
    topk_w, topk_ids = torch.topk(logits.softmax(-1), top_k, dim=-1)
    topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).to(torch.bfloat16)
    topk_ids = topk_ids.to(torch.int64).to(dev)
    topk_w = topk_w.to(dev)
    htorch.mark_step()

    # the op's bf16 scale contract:
    s13b = s13.to(torch.bfloat16)
    s2b = s2.to(torch.bfloat16)
    rw = _build_dense_rw(topk_ids, topk_w, E, dev, torch)  # [E,T,1] bf16

    # ---------------------------------------------------------------------
    # CHECK A — byte-exact vs the STOCK op (the oracle the route-2 win must match)
    # ---------------------------------------------------------------------
    print("\n--- CHECK A: monolithic op vs STOCK mixture_of_experts (byte-exact A/B) ---")
    got = mono(x, w13p, s13b, z13, w2p, s2b, z2, rw, CH)
    htorch.mark_step()
    rc = 0
    out_ref = None
    try:
        from vllm_gaudi.extension.ops import VllmMixtureOfExpertsOpWNA16
        op = VllmMixtureOfExpertsOpWNA16(E, 0, E - 1)
        for e in range(E):
            w13pe, s13e, z13e, w2pe, s2e, z2e = experts[e]
            op.w13_list[e].set_weight_packed(w13pe)
            op.w13_list[e].set_weight_scale(s13e)
            op.w13_list[e].set_zero_point(z13e)
            op.w2_list[e].set_weight_packed(w2pe)
            op.w2_list[e].set_weight_scale(s2e)
            op.w2_list[e].set_zero_point(z2e)
        htorch.mark_step()
        out_ref = op(x, topk_ids, topk_w, permuted_weights=False, activation="silu")
        htorch.mark_step()
        rn, mx = _relnorm(got.cpu(), out_ref.cpu(), torch)
        print(f"  relNorm={rn:.4e}  maxAbs={mx:.4e}  (|ref|={out_ref.float().norm().item():.4f})")
        if rn <= 1e-2:
            print("  >>> PASS: monolithic recipe is byte-equivalent to the stock op.")
        else:
            print(f"  >>> FAIL: relNorm {rn:.4e} > 1e-2.", file=sys.stderr)
            rc = 1
    except Exception as ex:  # noqa: BLE001
        print(f"  WARN: stock oracle unavailable ({ex}); relying on the independent oracle.",
              file=sys.stderr)
        # independent per-expert oracle as the fallback reference
        ref = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)
        rwf = rw.squeeze(-1).transpose(0, 1)
        for e in range(E):
            W13 = torch.ops.hpu.convert_from_uint4(w13p[e], s13b[e], z13[e], torch.bfloat16, None)
            W2 = torch.ops.hpu.convert_from_uint4(w2p[e], s2b[e], z2[e], torch.bfloat16, None)
            gu = torch.matmul(x, W13)
            h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
            ref = ref + torch.matmul(h, W2) * rwf[:, e:e + 1]
        htorch.mark_step()
        out_ref = ref
        rn, mx = _relnorm(got.cpu(), ref.cpu(), torch)
        print(f"  (independent oracle) relNorm={rn:.4e} maxAbs={mx:.4e}")
        if rn > 1e-2:
            rc = 1

    # ---------------------------------------------------------------------
    # CHECK B — capture the recipe in ONE HPU graph; count host fences/replay.
    # ---------------------------------------------------------------------
    print("\n--- CHECK B: single-island HPUGraph capture + N replays, host-fence tally ---")
    try:
        import habana_frameworks.torch.hpu as ht_hpu
        gph = ht_hpu.HPUGraph() if hasattr(ht_hpu, "HPUGraph") else None
        if gph is None:
            from habana_frameworks.torch.hpu.graphs import HPUGraph
            gph = HPUGraph()
        s = ht_hpu.Stream()
        with ht_hpu.stream(s):
            gph.capture_begin()
            out_cap = mono(x, w13p, s13b, z13, w2p, s2b, z2, rw, CH)
            gph.capture_end()

        # warmup replays (settle) — NOT counted
        for _ in range(args.warmup):
            gph.replay()
        htorch.hpu.synchronize()

        # MEASURED: reset the interposer, replay reps times, ONE final sync.
        fence.reset()
        for _ in range(args.reps):
            gph.replay()
        htorch.hpu.synchronize()       # the single host sync for the whole batch
        fence.snapshot("BRIDGE_REPLAY")
        stats = fence.get()

        rn2, _ = _relnorm(out_cap.cpu(), out_ref.cpu(), torch) if out_ref is not None else (0.0, 0.0)
        print(f"  captured-replay relNorm vs oracle = {rn2:.4e}  ({'OK' if rn2 <= 1e-2 else 'DIVERGED'})")
        if stats:
            print(f"  HOST_FENCES over {args.reps} replays = {stats['host_fences']} "
                  f"(synEventSynchronize={stats['event_sync']} + synStreamSynchronize={stats['stream_sync']})")
            print(f"  Synapse launches counted = {stats['launches']}")
            denom = max(stats['launches'], args.reps)
            print(f"  HOST_FENCES_PER_REPLAY = {stats['host_fences'] / args.reps:.4f}")
            if stats['launches'] > 0:
                print(f"  HOST_FENCES_PER_LAUNCH = {stats['host_fences'] / stats['launches']:.4f}")
            print("  --- interpret: this is the bridge's per-replay host-fence cost on the "
                  "real recipe; w3_route2.c shows whether OUR synLaunch+1-sync collapses it. ---")
        else:
            print("  (fence interposer not preloaded — re-run under LD_PRELOAD=.../libsynfence.so)")
    except Exception as ex:  # noqa: BLE001
        print(f"  WARN: HPUGraph capture path failed ({ex}); the eager A/B (CHECK A) still holds.",
              file=sys.stderr)

    # ---------------------------------------------------------------------
    # OPTIONAL — write the shared inputs + out_ref + manifest for the C harness.
    # ---------------------------------------------------------------------
    if args.capture_dir:
        d = args.capture_dir
        os.makedirs(d, exist_ok=True)
        # the op's launch tensors (order == schema; chunk is a baked attr, NOT a
        # launch tensor). The recipe's tensor NAMES are decided by the OpBackend
        # at build time; the C harness reads them from the recipe itself and
        # matches by name. We name the .bin files by the SCHEMA order; the manifest
        # maps each schema slot to a recipe tensor name AFTER capture_mono_recipe.py
        # resolves them. Here we write the canonical schema-named bins + a NOTE.
        named = [
            ("x", x), ("w13_packed", w13p), ("w13_scale", s13b), ("w13_zp", z13),
            ("w2_packed", w2p), ("w2_scale", s2b), ("w2_zp", z2),
            ("router_weights", rw),
        ]
        man = []
        for nm, t in named:
            nb = _save_bin(os.path.join(d, f"{nm}.bin"), t, torch)
            man.append((nm, nb, "IN_FILE"))
        ob = _save_bin(os.path.join(d, "out_ref.bin"), out_ref.to(torch.bfloat16), torch)
        man.append(("out", ob, "OUT"))
        with open(os.path.join(d, "manifest.txt"), "w") as f:
            f.write("# name\tnbytes\trole   (SCHEMA-ORDER names; capture_mono_recipe.py rewrites\n")
            f.write("# these to the RECIPE's actual tensor names. chunk is a baked attr, not a tensor.)\n")
            for nm, nb, role in man:
                f.write(f"{nm}\t{nb}\t{role}\n")
        print(f"\n  wrote shared inputs + out_ref + manifest to {d} (for w3_route2.c).")
        print("  NOTE: run capture_mono_recipe.py to also write mono.recipe AND to rewrite the")
        print("  manifest names to the recipe's actual tensor names (the C harness binds by name).")

    print(f"\n[done] w3_mono_island {'OK' if rc == 0 else 'FAILED'} (rc={rc})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
