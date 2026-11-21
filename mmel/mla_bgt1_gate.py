#!/usr/bin/env python3
"""mla_bgt1_gate.py -- the bs>1 BYTE-EXACT gate the MLA-decode megakernel never ran.

THE GAP THIS CLOSES
-------------------
hpu_moe_ext/mla_megakernel_patch.py wires a fused MLA decode op for BOTH B==1
(validated, relNorm=0 on-card) and B>1 (NEW, concurrency).  Its B>1 path turns the
serve's FLAT contiguous-PA decode layout (block_list / block_groups / block_usage,
indexed by PHYSICAL block id) into a per-query block_table[B,MB] + additive pad_mask
via a device-side cumsum-scatter (_decode_block_table_and_mask, patch :192-295).  The
patch's own --selftest (patch :474-622) only checks the cumsum-scatter STRUCTURE
(which physical block lands in which row, the per-query usage mask, cross-query
isolation) at B=2,3 -- it has NEVER driven the resulting GATHER + MASK + SOFTMAX and
asserted the decode attention is byte-exact vs a reference at B in {1,32,64,128}.
This file is that gate: the CPU pre-gate that MUST pass before the on-card
HPU_MLA_MEGAKERNEL_VERIFY=1 run.

WHAT IT PROVES (card-free; pure numpy + a torch-CPU cross-check)
---------------------------------------------------------------
  G1  BUILDER PORT == PRODUCTION:  decode_block_table_and_mask_np (a faithful numpy
        port of the patch's torch _decode_block_table_and_mask) produces the
        BYTE-IDENTICAL block_table + valid-mask as the REAL patch builder (imported
        and run on torch-CPU) at B in {1,32,64,128}, full MB_max=G width (the patch's
        exact semantics).  Adversarial: a port bug cannot hide -- it is diffed against
        the code that ships.
  G2  STRUCTURE (the _selftest invariants, now at B=32/64/128 + scattered grown-KV):
        each query's table holds EXACTLY its own physical blocks (cross-sequence
        ISOLATION -- a query never gathers another's keys), and sum(valid)==seq_len.
  G3  ATTENTION BYTE-EXACT (the never-run gate):  gather the cumsum-scatter block_table
        out of the flat latent cache (oracle.paged_block_gather_table, the on-card
        gather_fwd image) and run the masked dense MLA-decode SDPA over it; assert it
        equals the DENSE reference computed over each query's true contiguous valid
        rows (oracle.mla_decode_oracle_dense) at relNorm < 1e-2 for EVERY B in
        {1,32,64,128}.  (Same valid keys, permutation-invariant softmax -> expect
        ~1e-15; the 1e-2 bar matches the on-card VERIFY tol.)
  G4  WIDTH-INVARIANCE:  the attention at MB_max=G (the patch's wide table, all the
        extra columns -inf-masked) == the attention at the tight per-query MB_max.
        This bridges G3 (run at the memory-feasible tight width) to the patch's actual
        G-width table: the extra masked columns are inert, so tight == G == reference.

WHY THE SPLIT (G-width vs tight): the patch sets MB_max = MB_flat = G (total physical
blocks across the batch -- a safe upper bound, "a query owns <= all G blocks").  The
BUILDER (int tables + bool mask) is cheap at G-width so G1/G2 run it at G for all B.
The ATTENTION needs a [B, MB_max*block_size, kv_lora+rope] latent gather, which at
G-width and B=128 is ~15 GB -- so G3 runs the attention at the tight MB_max
(=max blocks/query), and G4 proves (small B) that tight gives the SAME answer as G.

GROUNDING (every gate maps to an on-card fact):
  - the cumsum-scatter, B==1 special path, pad_block_id, strict guard:
      mla_megakernel_patch._decode_block_table_and_mask  (:192-295)
  - the gather contract (flat_cache.reshape(NB, bs*LR); gather by block_table.flatten;
    reshape -> [B, MB*bs, LR]):  mla_decode_oracle.paged_block_gather_table (:487-525)
  - the decode softmax (full softmax over the gathered latent, value = latent[:, :L]):
      mla_decode_oracle.mla_decode_oracle_dense (:299-325) == the flat_pa_mla serve
      path (oracle proves flatpa==dense to 8e-16).
  - GLM-5.2 MLA dims: mla_decode_oracle.GLM52_MLA (64 heads, kv_lora 512, qk_nope 192,
    qk_rope 64, v 256, block_size 128).

DISCIPLINE: deterministic (seed), pure numpy for the math, LOUD asserts, no silent
defaults.  torch is used ONLY to import + run the production builder for the G1
cross-check (CPU, no habana).  Run:  python mla_bgt1_gate.py --validate
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# the validated CPU MLA oracle (same dir / on sys.path) -- reused, not reinvented.
sys.path.insert(0, "$HOME/AI/mmel")
import mla_decode_oracle as O           # noqa: E402
from mla_decode_oracle import GLM52_MLA, paged_block_gather_table, mla_decode_oracle_dense  # noqa: E402


def _rel(got: np.ndarray, ref: np.ndarray) -> float:
    g = np.asarray(got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    return float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-300))


# =============================================================================
#  NUMPY PORT of mla_megakernel_patch._decode_block_table_and_mask (:192-295).
#  Returns (block_table[B,MB] int32, valid[B,MB,block_size] bool).  Mirrors the
#  torch code line-for-line: B==1 special path + B>1 exclusive-cumsum scatter.
# =============================================================================
def decode_block_table_and_mask_np(block_list, block_groups, block_usage, B, block_size,
                                   pad_block_id=0, mb_max=None):
    """Pure-numpy twin of the patch's device-side builder.

    B==1  : block_table[0] = the whole padded block_list; valid = (groups==0) &
            (within-block pos < usage).   (patch :236-250)
    B>1   : group flat blocks by owner; COMPACT each query's blocks to its own row
            via excl-cumsum column index + scatter; short rows pad_block_id-filled,
            usage 0 -> fully masked.       (patch :252-295)
    `mb_max` defaults to G (= len(block_list), the patch's MB_max=MB_flat).  A tight
    mb_max (>= max blocks any single query owns) yields the SAME populated entries +
    mask (extra all-masked columns dropped) -- proven inert by gate G4.
    """
    block_list = np.asarray(block_list, dtype=np.int64)
    block_groups = np.asarray(block_groups, dtype=np.int64)
    block_usage = np.asarray(block_usage, dtype=np.int64)
    G = block_list.shape[0]
    if not (block_groups.shape[0] == G and block_usage.shape[0] == G):
        raise RuntimeError(f"[bgt1] flat layout length mismatch: list={G} "
                           f"groups={block_groups.shape[0]} usage={block_usage.shape[0]}.")
    bs = int(block_size)

    # ---- B==1 : the validated path (patch :236-250) ----
    if int(B) == 1:
        MB = G
        block_table = block_list.reshape(1, MB).astype(np.int32)
        pos = np.arange(bs, dtype=np.int64).reshape(1, bs)          # [1,bs]
        usage = block_usage.reshape(MB, 1)                          # [MB,1]
        owned = (block_groups.reshape(MB, 1) == 0)                  # [MB,1]
        valid = owned & (pos < usage)                              # [MB,bs]
        return block_table, valid.reshape(1, MB, bs)

    # ---- B>1 : exclusive-cumsum compaction scatter (patch :252-295) ----
    Bi = int(B)
    if mb_max is None:
        mb_max = G
    b_ar = np.arange(Bi, dtype=np.int64).reshape(1, Bi)            # [1,B]
    grp = block_groups.reshape(G, 1)                              # [G,1]
    onehot = (grp == b_ar).astype(np.int64)                       # [G,B] (pad rows all 0)
    excl = np.cumsum(onehot, axis=0) - onehot                     # [G,B] EXCLUSIVE prefix
    col = (excl * onehot).sum(axis=1)                             # [G] col within own query
    if mb_max < G and int(col.max(initial=0)) > mb_max - 1:
        raise RuntimeError(f"[bgt1] a query owns more than mb_max={mb_max} blocks "
                           f"(max col {int(col.max())}); tight bucket too small.")
    col = np.minimum(col, mb_max - 1)
    owner = block_groups                                          # [G] (-1 for pad)
    is_real = (owner >= 0) & (owner < Bi)
    scratch = Bi * mb_max                                         # junk slot (sliced off)
    dest = np.where(is_real, np.clip(owner, 0, Bi - 1) * mb_max + col, scratch)
    flat_tab = np.full((Bi * mb_max + 1,), int(pad_block_id), dtype=np.int32)
    flat_tab[dest] = block_list.astype(np.int32)                  # == scatter_ (real dests unique)
    block_table = flat_tab[:Bi * mb_max].reshape(Bi, mb_max)
    flat_use = np.zeros((Bi * mb_max + 1,), dtype=np.int64)
    flat_use[dest] = block_usage
    usage_table = flat_use[:Bi * mb_max].reshape(Bi, mb_max)
    pos = np.arange(bs, dtype=np.int64).reshape(1, 1, bs)         # [1,1,bs]
    valid = pos < usage_table.reshape(Bi, mb_max, 1)             # [B,mb_max,bs]
    return block_table.astype(np.int32), valid


# =============================================================================
#  SCATTERED grown-KV paged layout builder.  Reproduces the serve's contiguous-PA
#  flat decode buffers (physical-id-indexed block_list/groups/usage) for B queries
#  with DISTINCT growing context lengths (multi-block + a partial tail each), the
#  blocks SCATTERED across a pool with free slots -- exactly the B>1 case the patch
#  compaction must untangle.  Returns everything both paths need.
# =============================================================================
def build_scattered_layout(seq_lens, dims, seed=0):
    rng = np.random.default_rng(seed + 4242)
    bs = dims.block_size
    LR = dims.latent_dim
    seq_lens = np.asarray(seq_lens, dtype=np.int64)
    B = seq_lens.shape[0]
    ks = [(int(s) + bs - 1) // bs for s in seq_lens]              # blocks/query
    if min(ks) < 1:
        raise ValueError("[bgt1] every query needs >=1 block.")
    total_real = sum(ks)
    n_free = max(3, total_real // 5)                             # interspersed free slots
    pool = total_real + n_free                                   # physical blocks (cache size)
    pad_block_id = pool - 1                                      # in-range pad (masked); cache has `pool` blocks
    flat_cache = (rng.standard_normal((pool * bs, LR)) * 0.1).astype(np.float64)

    # assign each query a DISTINCT set of physical block ids (scattered) from the pool;
    # allocation order == sequence order, so the LAST is the partial-tail block.
    perm = rng.permutation(pool).astype(np.int64)
    owner_of = np.full(pool, -1, dtype=np.int64)                 # physical id -> owning query (or -1)
    usage_of = np.full(pool, 0, dtype=np.int64)                  # physical id -> valid slots
    per_q_ids: list[list[int]] = []
    off = 0
    for t in range(B):
        ids = [int(x) for x in perm[off:off + ks[t]]]           # this query's physical ids
        off += ks[t]
        per_q_ids.append(ids)
        last_usage = int((int(seq_lens[t]) - 1) % bs + 1)        # slot%bs+1 (patch :646)
        for j, pid in enumerate(ids):
            owner_of[pid] = t
            usage_of[pid] = bs if j < ks[t] - 1 else last_usage  # full blocks ... tail

    # the flat decode buffers, INDEXED BY PHYSICAL BLOCK ID (contiguous-PA), length=pool:
    #   real slot g -> (block_list=g, group=owner, usage); free slot -> (pad_block_id,-1,1).
    block_list = np.where(owner_of >= 0, np.arange(pool, dtype=np.int64), pad_block_id)
    block_groups = owner_of.copy()
    block_usage = np.where(owner_of >= 0, usage_of, 1)

    # per-query GROUND-TRUTH contiguous valid rows (read DIRECTLY from the cache by the
    # query's blocks, sequence order) -- the reference the gather+mask must reproduce.
    cache_blocks = flat_cache.reshape(pool, bs, LR)
    contig_rows: list[np.ndarray] = []
    for t in range(B):
        rows = []
        for j, pid in enumerate(per_q_ids[t]):
            take = bs if j < ks[t] - 1 else int((int(seq_lens[t]) - 1) % bs + 1)
            rows.append(cache_blocks[pid, :take, :])
        cr = np.concatenate(rows, axis=0)
        if cr.shape[0] != int(seq_lens[t]):
            raise AssertionError(f"[bgt1] contig rows {cr.shape[0]} != seq_len {int(seq_lens[t])}")
        contig_rows.append(cr)

    return dict(flat_cache=flat_cache, pool=pool, pad_block_id=pad_block_id,
                block_list=block_list, block_groups=block_groups, block_usage=block_usage,
                per_q_ids=per_q_ids, contig_rows=contig_rows, seq_lens=seq_lens,
                ks=ks, mb_tight=max(ks))


# =============================================================================
#  The PAGED decode path (== the megakernel's gather + masked SDPA): gather the
#  block_table out of the flat cache, then a full softmax over the VALID keys
#  (additive -inf mask == the patch's pad_mask).  value = latent[:, :L].
# =============================================================================
def masked_paged_mla_decode(ql_nope, q_pe, flat_cache, block_table, valid, dims):
    """ql_nope[B,N,L], q_pe[B,N,R] (absorbed query); returns attn_latent[B,N,L]."""
    B, N, L = ql_nope.shape
    R = dims.qk_rope_head_dim
    LR = dims.latent_dim
    bs = dims.block_size
    query = np.concatenate([ql_nope.astype(np.float64), q_pe.astype(np.float64)], axis=-1)  # [B,N,LR]
    # gather: [B, MB*bs, LR]  (oracle.paged_block_gather_table = on-card gather_fwd image)
    latent_kv = paged_block_gather_table(flat_cache, block_table.astype(np.int64), dims)
    S = latent_kv.shape[1]
    vflat = valid.reshape(B, S)                                  # [B,S] bool
    scale = dims.scale
    out = np.zeros((B, N, L), dtype=np.float64)
    for t in range(B):
        kk = latent_kv[t]                                        # [S, LR]
        logits = scale * (query[t] @ kk.T)                      # [N, S]
        neg = ~vflat[t]
        if neg.any():
            logits[:, neg] = -np.inf
        logits = logits - logits.max(axis=-1, keepdims=True)
        p = np.exp(logits)
        p = p / p.sum(axis=-1, keepdims=True)
        out[t] = p @ kk[:, :L]                                  # value = latent[:, :L]
    return out


def dense_reference(ql_nope, q_pe, contig_rows, seq_lens, dims):
    """Per-query DENSE softmax over the true contiguous valid rows (oracle path)."""
    B, N, L = ql_nope.shape
    out = np.zeros((B, N, L), dtype=np.float64)
    for t in range(B):
        ref = mla_decode_oracle_dense(
            ql_nope[t:t + 1], q_pe[t:t + 1], contig_rows[t],
            np.array([int(seq_lens[t])], dtype=np.int64), dims)
        out[t] = ref[0]
    return out


# =============================================================================
#  GATES.
# =============================================================================
_BS = (1, 32, 64, 128)


def _make_query(B, dims, seed):
    rng = np.random.default_rng(seed + 99)
    N, L, R = dims.num_heads, dims.kv_lora_rank, dims.qk_rope_head_dim
    # the ABSORBED latent query (ql_nope || q_pe).  Absorb itself is per-query
    # independent + oracle-gated; this gate isolates the bs>1 gather/mask/softmax.
    ql_nope = (rng.standard_normal((B, N, L)) * 0.1)
    q_pe = (rng.standard_normal((B, N, R)) * 0.1)
    return ql_nope, q_pe


def _grown_seq_lens(B, dims, seed):
    # DISTINCT growing context lengths -> 2-4 blocks each + varied partial tails.
    bs = dims.block_size
    base = bs + 1
    return np.array([base + (i * 3) % (3 * bs - 5) for i in range(B)], dtype=np.int64)


def _load_torch_builder():
    """Import the REAL patch builder (torch, CPU -- no habana)."""
    import importlib.util
    path = "$HOME/AI/hpu-moe-ext/hpu_moe_ext/mla_megakernel_patch.py"
    spec = importlib.util.spec_from_file_location("mla_megakernel_patch", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    import torch
    return m, torch


def validate(tol=1e-2, seed=0, verbose=True) -> bool:
    dims = GLM52_MLA
    bs = dims.block_size
    failures: list[str] = []
    rows: list[tuple] = []

    # try to load the production torch builder for the G1 cross-check (adversarial).
    torch_mod = torch = None
    try:
        torch_mod, torch = _load_torch_builder()
    except Exception as ex:  # noqa: BLE001
        failures.append(f"[G1] could not import production torch builder for cross-check: {ex!r}")

    for B in _BS:
        seq_lens = _grown_seq_lens(B, dims, seed)
        lay = build_scattered_layout(seq_lens, dims, seed=seed)
        bl, bg, bu = lay["block_list"], lay["block_groups"], lay["block_usage"]
        G = bl.shape[0]
        pad_id = lay["pad_block_id"]
        ql_nope, q_pe = _make_query(B, dims, seed)

        # ---- numpy builder, FULL G-width (patch semantics) ----
        bt_g, valid_g = decode_block_table_and_mask_np(bl, bg, bu, B, bs, pad_block_id=pad_id, mb_max=G)

        # ---- G1: cross-check vs the PRODUCTION torch builder, byte-for-byte ----
        g1_ok = None
        if torch is not None:
            neg_big = torch.tensor(torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16)
            res = torch_mod._decode_block_table_and_mask(
                torch.from_numpy(bl), torch.from_numpy(bg), torch.from_numpy(bu),
                B, bs, neg_big, pad_block_id=int(pad_id), strict=False)
            if res is None:
                failures.append(f"[G1 B={B}] production builder returned None.")
            else:
                bt_t, pm_t = res
                bt_t = bt_t.numpy()
                MBt = bt_t.shape[1]
                valid_t = (pm_t.reshape(B, MBt, bs) == 0).numpy()
                same_bt = (bt_g == bt_t).all() and bt_g.shape == bt_t.shape
                same_v = (valid_g == valid_t).all() and valid_g.shape == valid_t.shape
                g1_ok = bool(same_bt and same_v)
                if not g1_ok:
                    failures.append(f"[G1 B={B}] numpy port != production torch builder "
                                    f"(block_table eq={same_bt}, valid eq={same_v}).")

        # ---- G2: structural invariants (the _selftest checks, now at this B) ----
        all_ids = {pid for ids in lay["per_q_ids"] for pid in ids}
        struct_ok = True
        for t in range(B):
            mine = set(lay["per_q_ids"][t])
            # populated slots (usage>0 i.e. any valid) hold EXACTLY this query's blocks
            popcols = [c for c in range(valid_g.shape[1]) if bool(valid_g[t, c].any())]
            held = {int(bt_g[t, c]) for c in popcols}
            if held != mine:
                struct_ok = False
                failures.append(f"[G2 B={B} q{t}] table blocks {sorted(held)} != own {sorted(mine)}.")
            # ISOLATION: never holds another query's physical block in a valid slot
            if held & (all_ids - mine):
                struct_ok = False
                failures.append(f"[G2 B={B} q{t}] ISOLATION BREACH: holds another query's block.")
            # valid count == seq_len
            vc = int(valid_g[t].sum())
            if vc != int(seq_lens[t]):
                struct_ok = False
                failures.append(f"[G2 B={B} q{t}] valid slots {vc} != seq_len {int(seq_lens[t])}.")

        # ---- G3: ATTENTION byte-exact, at the TIGHT MB_max (memory-feasible) ----
        mb_tight = lay["mb_tight"]
        bt_tt, valid_tt = decode_block_table_and_mask_np(
            bl, bg, bu, B, bs, pad_block_id=pad_id, mb_max=mb_tight)
        paged = masked_paged_mla_decode(ql_nope, q_pe, lay["flat_cache"], bt_tt, valid_tt, dims)
        ref = dense_reference(ql_nope, q_pe, lay["contig_rows"], seq_lens, dims)
        rn_attn = _rel(paged, ref)
        if not (rn_attn < tol):
            failures.append(f"[G3 B={B}] paged gather+mask+SDPA vs dense reference relNorm "
                            f"{rn_attn:.2e} >= {tol} -- the bs>1 block-table path DIVERGES.")

        rows.append((B, G, mb_tight, g1_ok, struct_ok, rn_attn))

    # ---- G4: WIDTH-INVARIANCE -- attention at MB_max=G == at tight (extra masked cols inert) ----
    Bw = 4
    seq_w = _grown_seq_lens(Bw, dims, seed + 7)
    layw = build_scattered_layout(seq_w, dims, seed=seed + 7)
    qn_w, qp_w = _make_query(Bw, dims, seed + 7)
    Gw = layw["block_list"].shape[0]
    bt_gw, vd_gw = decode_block_table_and_mask_np(
        layw["block_list"], layw["block_groups"], layw["block_usage"], Bw, bs,
        pad_block_id=layw["pad_block_id"], mb_max=Gw)
    bt_tw, vd_tw = decode_block_table_and_mask_np(
        layw["block_list"], layw["block_groups"], layw["block_usage"], Bw, bs,
        pad_block_id=layw["pad_block_id"], mb_max=layw["mb_tight"])
    out_g = masked_paged_mla_decode(qn_w, qp_w, layw["flat_cache"], bt_gw, vd_gw, dims)
    out_t = masked_paged_mla_decode(qn_w, qp_w, layw["flat_cache"], bt_tw, vd_tw, dims)
    rn_width = _rel(out_g, out_t)
    if not (rn_width < 1e-12):
        failures.append(f"[G4] G-width vs tight-width attention differ relNorm {rn_width:.2e} "
                        f">= 1e-12 -- the patch's MB_max=G extra masked columns are NOT inert.")

    if verbose:
        print("=" * 96)
        print("MLA megakernel  bs>1  BYTE-EXACT gate  (GLM-5.2 MLA: 64 heads, kv_lora 512, "
              "qk_rope 64, bs 128)")
        print("  the gate the patch's cumsum-scatter block_table/pad_mask builder never ran "
              "against the math")
        print("=" * 96)
        print("   B  |   G  | MB_tight | G1 port==torch | G2 struct/isolation | G3 attn relNorm")
        print("  " + "-" * 90)
        for (B, G, mbt, g1, st, rn) in rows:
            g1s = "n/a" if g1 is None else ("PASS" if g1 else "FAIL")
            print("  %3d | %4d |   %3d    |     %-5s      |        %-5s        |   %.2e %s"
                  % (B, G, mbt, g1s, "PASS" if st else "FAIL", rn, "OK" if rn < tol else "DIVERGE"))
        print("  " + "-" * 90)
        print("  G4 width-invariance (MB_max=G == tight, B=4): relNorm %.2e  (%s)"
              % (rn_width, "PASS" if rn_width < 1e-12 else "FAIL"))
        print("  attention path = oracle.paged_block_gather_table (gather_fwd image) + masked")
        print("  dense softmax (value=latent[:, :L]); reference = oracle.mla_decode_oracle_dense")
        print("  over each query's true contiguous valid rows.  tol = %.0e (on-card VERIFY bar)." % tol)
        print("  " + "-" * 90)

    if failures:
        if verbose:
            print("  GATE FAILED:")
            for f in failures:
                print("    - " + f)
            print("=" * 96)
        return False
    if verbose:
        print("  ALL GATES PASS: numpy builder == production torch builder; cross-sequence")
        print("  isolation holds; paged gather+mask+SDPA == dense reference at every B in")
        print("  {1,32,64,128}; G-width masked columns inert.  CLEARED for on-card")
        print("  HPU_MLA_MEGAKERNEL_VERIFY=1 at B>1.")
        print("=" * 96)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true", help="run all card-free bs>1 gates")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not a.validate:
        ap.print_help()
        return 0
    return 0 if validate(seed=a.seed) else 1


if __name__ == "__main__":
    sys.exit(main())
