"""Card-free GATE for the L4/P1-E1 ShapeContract (mmel/shape_contract.py).

Proves the deliverable against a CPU oracle PINNED TO THE RUNNABLE CODE (hpu_dsa_ext.
dsa_ops — the validated on-card op driver), NOT the paper, per the project mandate:

  ORACLE A — width math vs dsa_ops. Independently re-derive S_pad / kk the way
    dsa_ops.indexer_topk_op + sparse_attn_op actually pad (a pure re-impl of
    _pad_rows + the pow2-kk branch, using dsa_ops._KEY_PAD), and assert
    shape_contract.padded_key_len / topk_width agree for a dense sweep of seq_lens
    (1..16384) at the real GLM index_topk. This is the numerical (shape) oracle.

  GATE 1 — every per-step shape over all 4 ExecConfigs resolves to a registered
    bucket. Build a ShapeContract per family, register a warmup grid, and assert
    resolve() succeeds for every seq_len that lands in the grid (DSA + non-DSA).

  GATE 2 — an OFF-GRID shape trips the assert LOUDLY, including the historical
    bucket-40/77 crash point and a constructed non-pow2-kk crash point.

  GATE 3 — INERT for non-DSA families: a Qwen3/DeepSeek-base contract carries no DSA
    widths and resolve() does not require a registered bucket (no SIF-less indexer
    recipe at risk).

Run:  $HOME/.venvs/m3calib/bin/python $HOME/AI/mmel/test_shape_contract.py
Exit 0 = all pass.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exec_config as ec        # noqa: E402
import shape_contract as scmod  # noqa: E402

GLM_PATH = "/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json"
KIMI_PATH = "/mnt/data2/kimi-k2.7-code/config.json"
QWEN3_PATH = "/mnt/fastmodels/Qwen3-30B-A3B-GPTQ-Int4/config.json"
DS_V3_LOCAL = "/tmp/ds_v3_config.json"


def _load(path):
    with open(path) as f:
        return json.load(f)


# ================================================================================
# ORACLE A — re-implement dsa_ops' padding INDEPENDENTLY (the runnable-code oracle).
# This mirrors hpu_dsa_ext.dsa_ops._pad_rows + indexer_topk_op's pow2 branch +
# sparse_attn_op's gather_width, using the SAME _KEY_PAD constant the driver uses.
# ================================================================================
KEY_PAD = scmod.KEY_PAD  # == dsa_ops._KEY_PAD (128)


def oracle_pad_rows_len(s: int, mult: int) -> int:
    """dsa_ops._pad_rows target length: S + ((-S) % mult)."""
    return s + ((-s) % mult)


def oracle_padded_key_len(seq_len: int, index_topk: int) -> int:
    """Re-impl of dsa_ops.indexer_topk_op key-axis padding, line for line:
        k_sd = _pad_rows(k_sd, _KEY_PAD)
        if k_sd.shape[0] < index_topk:
            pow2 = 1 << (int(k_sd.shape[0]) - 1).bit_length()
            k_sd = _pad_rows(k_sd, pow2)
    """
    s_pad = oracle_pad_rows_len(seq_len, KEY_PAD)
    if s_pad < index_topk:
        pow2 = 1 << (int(s_pad) - 1).bit_length()
        s_pad = oracle_pad_rows_len(s_pad, pow2)
    return s_pad


def oracle_topk_width(seq_len: int, index_topk: int) -> int:
    """kk = min(index_topk, S_pad) == gather_width (K) the consume passes."""
    return min(index_topk, oracle_padded_key_len(seq_len, index_topk))


def oracle_sparse_kv_pad(seq_len: int) -> int:
    """Re-impl of dsa_ops.sparse_attn_op's k/v pad (dsa_ops.py:295-296):
        k_op = _pad_rows(k_shd, _KEY_PAD)   # round_up(seq, KEY_PAD), NO pow2 branch.
    This is INDEPENDENT of index_topk (unlike the indexer's S_pad) and so diverges from
    oracle_padded_key_len in the band seq_len < index_topk."""
    return oracle_pad_rows_len(seq_len, KEY_PAD)


def test_oracle_width_math() -> list[str]:
    """ORACLE A: contract math == dsa_ops re-impl, dense sweep; + pow2-kk invariant."""
    fails = []
    index_topk = 2048  # GLM/DeepSeek-V3.2 value (pow2)
    checked = 0
    for s in range(1, 16385):
        want_kp = oracle_padded_key_len(s, index_topk)
        got_kp = scmod.padded_key_len(s, index_topk)
        if got_kp != want_kp:
            fails.append(f"padded_key_len({s}) got {got_kp} != oracle {want_kp}")
        want_kk = oracle_topk_width(s, index_topk)
        got_kk = scmod.topk_width(s, index_topk)
        if got_kk != want_kk:
            fails.append(f"topk_width({s}) got {got_kk} != oracle {want_kk}")
        # sparse_attn k/v pad: round_up(seq,128) only (no pow2). Independent dim.
        want_kv = oracle_sparse_kv_pad(s)
        got_kv = scmod.sparse_kv_pad_len(s)
        if got_kv != want_kv:
            fails.append(f"sparse_kv_pad_len({s}) got {got_kv} != oracle {want_kv}")
        # The whole reason the pad exists: kk MUST be pow2 (topk CGUID synStatus-26).
        if not scmod.is_pow2(got_kk):
            fails.append(f"topk_width({s}) = {got_kk} is NOT pow2 (synStatus-26 risk)")
        # S_pad must always be a 128-multiple OR a pow2 (the two pad regimes).
        if not (got_kp % KEY_PAD == 0 or scmod.is_pow2(got_kp)):
            fails.append(f"padded_key_len({s}) = {got_kp} is neither 128-mult nor pow2")
        # The sparse k/v pad is ALWAYS a 128-multiple and never exceeds the indexer S_pad.
        if got_kv % KEY_PAD != 0:
            fails.append(f"sparse_kv_pad_len({s}) = {got_kv} is not a 128-multiple")
        if got_kv > got_kp:
            fails.append(f"sparse_kv_pad_len({s})={got_kv} > padded_key_len={got_kp}")
        checked += 1
        if len(fails) > 8:
            break
    print(f"  ORACLE A: width math vs dsa_ops over {checked} seq_lens "
          f"(index_topk={index_topk}) -> {'OK' if not fails else 'MISMATCH'}")
    # Spot-print the historically interesting points, INCLUDING the sparse-kv divergence
    # band (seq_len < index_topk, where indexer S_pad pow2-jumps but sparse k/v does not).
    for s in (1, 128, 1900, 1920, 2000, 2048, 5120, 5121, 16384):
        sp = scmod.padded_key_len(s, index_topk)
        kv = scmod.sparse_kv_pad_len(s)
        diverge = " <-- indexer/sparse DIVERGE" if sp != kv else ""
        print(f"    seq_len={s:>6}: S_pad={sp:>6} kk={scmod.topk_width(s, index_topk):>4} "
              f"sparse_kv={kv:>6} pow2={scmod.is_pow2(scmod.topk_width(s, index_topk))}{diverge}")
    return fails


# ================================================================================
# GATE 1 + 3 — all 4 ExecConfigs: registered shapes resolve; non-DSA inert.
# ================================================================================
def build_cfgs():
    cfgs = {}
    cfgs["GLM-5.2"] = ec.ExecConfig.from_hf(_load(GLM_PATH))
    if os.path.exists(DS_V3_LOCAL):
        cfgs["DeepSeek-V3"] = ec.ExecConfig.from_hf(_load(DS_V3_LOCAL))
    if os.path.exists(KIMI_PATH):
        cfgs["Kimi-K2.7"] = ec.ExecConfig.from_hf(_load(KIMI_PATH))
    if os.path.exists(QWEN3_PATH):
        cfgs["Qwen3-MoE"] = ec.ExecConfig.from_hf(_load(QWEN3_PATH))
    return cfgs


# A representative decode warmup grid (block-size-128 aligned + a couple of awkward
# lengths to prove non-128-aligned raw seq_lens still pad onto the grid).
WARMUP_SEQ_LENS = [128, 256, 512, 1024, 2048, 4096, 5120, 8192, 16384]
WARMUP_NUM_TOKENS = [1]  # single-stream decode (T=1 per query)


def test_gate1_all_families_resolve(cfgs) -> list[str]:
    fails = []
    for name, cfg in cfgs.items():
        sc = scmod.ShapeContract.for_config(cfg)
        sc.register_grid(WARMUP_NUM_TOKENS, WARMUP_SEQ_LENS)
        sc.freeze()
        # Every registered (num_tokens, seq_len) must resolve cleanly.
        for nt in WARMUP_NUM_TOKENS:
            for sl in WARMUP_SEQ_LENS:
                try:
                    shapes = sc.resolve(nt, sl)
                except Exception as e:  # noqa: BLE001
                    fails.append(f"{name}: resolve({nt},{sl}) raised {e!r}")
                    continue
                # The MoE expert-slice widths are always fixed by config.
                if shapes.n_routed_experts != cfg.n_routed_experts:
                    fails.append(f"{name}: n_routed_experts width wrong")
                if shapes.top_k != cfg.top_k:
                    fails.append(f"{name}: top_k width wrong")
        # Also: a non-128-aligned raw seq_len that pads ONTO a registered bucket must
        # resolve (S grows by 1 per decode step; padding collapses them).
        if cfg.has_dsa:
            # 4000 pads to S_pad=4096 (==registered 4096's pad) -> same recipe.
            try:
                a = sc.resolve(1, 4000)
                b = sc.resolve(1, 4096)
                if a.recipe_key() != b.recipe_key():
                    fails.append(f"{name}: seq_len 4000 and 4096 should share a recipe "
                                 f"({a.recipe_key()} vs {b.recipe_key()})")
            except Exception as e:  # noqa: BLE001
                fails.append(f"{name}: 4000->4096 pad-collapse raised {e!r}")
        tag = "DSA" if cfg.has_dsa else "non-DSA(inert)"
        print(f"  GATE1 [{name}] {tag}: grid of "
              f"{len(WARMUP_NUM_TOKENS)*len(WARMUP_SEQ_LENS)} buckets all resolve")
    return fails


def test_gate3_non_dsa_inert(cfgs) -> list[str]:
    """A non-DSA contract with NO registered grid must still resolve any shape (no
    SIF-less indexer recipe at risk) and carry no DSA widths."""
    fails = []
    found_non_dsa = False
    for name, cfg in cfgs.items():
        if cfg.has_dsa:
            continue
        found_non_dsa = True
        sc = scmod.ShapeContract.for_config(cfg)
        # No register, no freeze -> still resolves (inert).
        for sl in (1, 333, 9999):
            shapes = sc.resolve(1, sl)
            if shapes.key_pad_len is not None or shapes.topk_width is not None:
                fails.append(f"{name}: non-DSA carried DSA widths "
                             f"({shapes.key_pad_len},{shapes.topk_width})")
        print(f"  GATE3 [{name}] non-DSA: resolves with no grid, no DSA widths")
    if not found_non_dsa:
        fails.append("no non-DSA family available to prove inertness")
    return fails


# ================================================================================
# GATE 2 — off-grid + historical crash points trip the assert LOUDLY.
# ================================================================================
def test_gate2_off_grid_trips(cfgs) -> list[str]:
    fails = []
    glm = cfgs["GLM-5.2"]
    sc = scmod.ShapeContract.for_config(glm)
    sc.register_grid(WARMUP_NUM_TOKENS, WARMUP_SEQ_LENS)
    sc.freeze()

    # (a) An UNREGISTERED seq_len whose S_pad is not in the grid must raise.
    #     3000 -> S_pad 3072 (not registered: grid has 2048,4096) -> off-grid.
    off = 3000
    try:
        sc.resolve(1, off)
        fails.append(f"off-grid seq_len={off} did NOT raise (expected ShapeContractError)")
    except scmod.ShapeContractError as e:
        if "OFF-GRID" not in str(e):
            fails.append(f"off-grid raised but wrong message: {e}")
        else:
            print(f"  GATE2 (a): off-grid seq_len={off} (S_pad="
                  f"{scmod.padded_key_len(off, glm.dsa.index_topk)}) tripped LOUDLY")

    # (b) The HISTORICAL bucket-40/77 crash point. With block_size 128, bucket 40 ~
    #     seq_len 40*128=5120 region; a length JUST past a registered pad (5121 ->
    #     S_pad 5248) is off-grid and must raise.
    crash = 5121
    try:
        sc.resolve(1, crash)
        fails.append(f"bucket-40-region seq_len={crash} did NOT raise")
    except scmod.ShapeContractError as e:
        if "bucket-40/77" not in str(e) and "OFF-GRID" not in str(e):
            fails.append(f"bucket-40 raised but wrong message: {e}")
        else:
            print(f"  GATE2 (b): bucket-40-region seq_len={crash} (S_pad="
                  f"{scmod.padded_key_len(crash, glm.dsa.index_topk)}) tripped LOUDLY")

    # (c) A DSA config with a NON-POW2 index_topk must be rejected at for_config (the
    #     synStatus-26 root cause). Forge one by monkey-mutating a copy's dsa slice.
    import dataclasses
    bad_dsa = dataclasses.replace(glm.dsa, index_topk=1920)  # 1920 not pow2
    bad_cfg = dataclasses.replace(glm, dsa=bad_dsa)
    try:
        scmod.ShapeContract.for_config(bad_cfg)
        fails.append("non-pow2 index_topk=1920 did NOT raise at for_config")
    except scmod.ShapeContractError as e:
        if "power of two" not in str(e):
            fails.append(f"non-pow2 index_topk raised but wrong message: {e}")
        else:
            print("  GATE2 (c): non-pow2 index_topk=1920 rejected at for_config LOUDLY")

    # (d) resolve() on a DSA contract BEFORE freeze() must raise (warmup not closed).
    sc2 = scmod.ShapeContract.for_config(glm)
    sc2.register_bucket(1, 128)
    try:
        sc2.resolve(1, 128)
        fails.append("resolve before freeze() on DSA contract did NOT raise")
    except scmod.ShapeContractError as e:
        if "before" not in str(e) and "freeze" not in str(e):
            fails.append(f"pre-freeze raised but wrong message: {e}")
        else:
            print("  GATE2 (d): resolve() before freeze() on DSA contract tripped LOUDLY")

    # (e) register_bucket AFTER freeze() must raise (warmup closed).
    try:
        sc.register_bucket(1, 256)
        fails.append("register_bucket after freeze() did NOT raise")
    except scmod.ShapeContractError as e:
        if "after freeze" not in str(e):
            fails.append(f"post-freeze register raised but wrong message: {e}")
        else:
            print("  GATE2 (e): register_bucket() after freeze() tripped LOUDLY")

    # (f) freeze() with empty grid on a DSA model must raise.
    sc3 = scmod.ShapeContract.for_config(glm)
    try:
        sc3.freeze()
        fails.append("freeze() with empty grid on DSA model did NOT raise")
    except scmod.ShapeContractError as e:
        if "no registered buckets" not in str(e):
            fails.append(f"empty-grid freeze raised but wrong message: {e}")
        else:
            print("  GATE2 (f): freeze() with empty DSA grid tripped LOUDLY")
    return fails


# ================================================================================
# GATE 4 — the sparse-attn / indexer pad DIVERGENCE band (the FIX-1 regression test).
# In the band seq_len < index_topk the indexer pads S_pad up to a pow2 while the
# sparse_attn op pads its k/v axis to round_up(seq,128) ONLY. Two raw lengths can thus
# share an indexer S_pad but need DIFFERENT sparse k/v shapes. Before FIX-1 the
# recipe_key carried only key_pad_len, so they collapsed to one recipe -> sparse_attn
# would get an UNWARMED k/v shape (the [SHAPE AGNOSTIC] crash). This gate proves the
# collapse can no longer happen: it would FAIL against the pre-fix code and PASS now.
# ================================================================================
def test_gate4_sparse_kv_band(cfgs) -> list[str]:
    fails = []
    glm = cfgs["GLM-5.2"]
    itopk = glm.dsa.index_topk  # 2048 (pow2)

    # The canonical divergence pair from the FIX-1 report: both pad to indexer S_pad
    # 2048, but sparse k/v 1920 vs 2048. They MUST NOT share a recipe_key.
    sc = scmod.ShapeContract.for_config(glm)
    s_lo, s_hi = 1900, 2000
    a = sc._compute(1, s_lo)
    b = sc._compute(1, s_hi)

    # Sanity: the band premise holds for this config (else the test proves nothing).
    if not (a.key_pad_len == b.key_pad_len == itopk):
        fails.append(f"BAND PREMISE broken: key_pad_len {a.key_pad_len}/{b.key_pad_len} "
                     f"not both == index_topk {itopk}; pick lengths in the sub-topk band")
    if a.sparse_kv_pad == b.sparse_kv_pad:
        fails.append(f"BAND PREMISE broken: sparse_kv_pad equal ({a.sparse_kv_pad}); "
                     f"the two lengths do not actually diverge")
    # THE REGRESSION ASSERT: divergent sparse k/v => DIFFERENT recipe_key.
    if a.recipe_key() == b.recipe_key():
        fails.append(
            f"FIX-1 REGRESSION: seq_len={s_lo} (sparse_kv={a.sparse_kv_pad}) and "
            f"seq_len={s_hi} (sparse_kv={b.sparse_kv_pad}) share indexer S_pad="
            f"{a.key_pad_len} and COLLAPSE to the same recipe_key {a.recipe_key()} — "
            f"sparse_attn would get an UNWARMED k/v shape. recipe_key MUST include "
            f"sparse_kv_pad.")
    else:
        print(f"  GATE4 (a): band pair seq_len {s_lo}/{s_hi} -> SAME indexer S_pad="
              f"{a.key_pad_len} kk={a.topk_width} but sparse_kv {a.sparse_kv_pad}/"
              f"{b.sparse_kv_pad} -> DISTINCT recipe_keys (no collapse)")

    # End-to-end through register/freeze/resolve: registering ONLY s_hi must make s_lo
    # OFF-GRID (pre-fix it would have wrongly resolved as a hit on s_hi's recipe).
    sc2 = scmod.ShapeContract.for_config(glm)
    sc2.register_bucket(1, s_hi)   # warms sparse_kv=2048 only
    sc2.freeze()
    try:
        sc2.resolve(1, s_lo)       # needs sparse_kv=1920 -> NOT warmed
        fails.append(
            f"FIX-1 REGRESSION: resolve(1,{s_lo}) (sparse_kv={a.sparse_kv_pad}) did NOT "
            f"raise though only seq_len={s_hi} (sparse_kv={b.sparse_kv_pad}) was "
            f"registered — sparse_attn k/v shape {a.sparse_kv_pad} is unwarmed.")
    except scmod.ShapeContractError as e:
        if "OFF-GRID" not in str(e) or f"sparse_kv_pad={a.sparse_kv_pad}" not in str(e):
            fails.append(f"GATE4 (b): off-grid raised but message lacks sparse_kv detail: {e}")
        else:
            print(f"  GATE4 (b): with only seq_len={s_hi} warmed, resolve(1,{s_lo}) trips "
                  f"OFF-GRID LOUDLY on the unwarmed sparse_kv={a.sparse_kv_pad}")

    # Conversely: registering s_lo must make BOTH s_lo resolve and s_hi off-grid (the
    # divergence is symmetric — each needs its own sparse k/v recipe).
    sc3 = scmod.ShapeContract.for_config(glm)
    sc3.register_bucket(1, s_lo)   # warms sparse_kv=1920 only
    sc3.freeze()
    try:
        sc3.resolve(1, s_lo)       # the warmed one resolves
    except Exception as e:  # noqa: BLE001
        fails.append(f"GATE4 (c): resolve(1,{s_lo}) after registering it raised {e!r}")
    try:
        sc3.resolve(1, s_hi)
        fails.append(f"FIX-1 REGRESSION: resolve(1,{s_hi}) did NOT raise though only "
                     f"seq_len={s_lo} was registered")
    except scmod.ShapeContractError as e:
        if "OFF-GRID" not in str(e):
            fails.append(f"GATE4 (c): off-grid raised but wrong message: {e}")
        else:
            print(f"  GATE4 (c): with only seq_len={s_lo} warmed, resolve(1,{s_hi}) "
                  f"trips OFF-GRID LOUDLY (symmetric divergence)")

    # And the contrapositive: OUTSIDE the band (both >= index_topk) the two padded key
    # axes converge, so two lengths that pad to the same widths DO share a recipe.
    s1, s2 = 4000, 4096   # both -> indexer 4096, sparse 4096
    c = sc._compute(1, s1)
    d = sc._compute(1, s2)
    if c.recipe_key() != d.recipe_key():
        fails.append(f"GATE4 (d): outside the band seq_len {s1}/{s2} should converge "
                     f"({c.recipe_key()} vs {d.recipe_key()})")
    else:
        print(f"  GATE4 (d): outside the band seq_len {s1}/{s2} -> indexer "
              f"{c.key_pad_len} sparse {c.sparse_kv_pad} -> SHARE one recipe (no over-split)")
    return fails


def main():
    print("=" * 78)
    print("L4/P1-E1 ShapeContract — GATE (card-free, oracle=hpu_dsa_ext.dsa_ops)")
    print("=" * 78)
    print(f"KEY_PAD (== dsa_ops._KEY_PAD) = {scmod.KEY_PAD}")

    all_fail = []

    print("\n[ORACLE A] width math vs dsa_ops re-impl")
    all_fail += [("ORACLE_A", f) for f in test_oracle_width_math()]

    cfgs = build_cfgs()
    print(f"\nbuilt {len(cfgs)} ExecConfigs: {list(cfgs)}")

    print("\n[GATE 1] every registered shape resolves (all families)")
    all_fail += [("GATE1", f) for f in test_gate1_all_families_resolve(cfgs)]

    print("\n[GATE 3] non-DSA inertness")
    all_fail += [("GATE3", f) for f in test_gate3_non_dsa_inert(cfgs)]

    print("\n[GATE 2] off-grid + crash points trip LOUDLY")
    all_fail += [("GATE2", f) for f in test_gate2_off_grid_trips(cfgs)]

    print("\n[GATE 4] sparse-attn/indexer pad divergence band (FIX-1 regression test)")
    all_fail += [("GATE4", f) for f in test_gate4_sparse_kv_band(cfgs)]

    print("\n" + "=" * 78)
    if all_fail:
        print(f"OVERALL: FAIL ({len(all_fail)} failures)")
        for where, f in all_fail:
            print(f"  [{where}] {f}")
        return 1
    print("OVERALL: PASS — all oracle/gates green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
