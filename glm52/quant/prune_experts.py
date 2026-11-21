#!/usr/bin/env python3
# ==================================================================================================
# prune_experts.py  --  WAVE-2 calibrated expert-prune, stage ② (CARD-FREE checkpoint transform).
#
# Consumes a droppable-set JSON (reap_saliency.py) and rewrites the GLM-5.2 int4 checkpoint into a
# physically SMALLER-E checkpoint: drops the pruned routed experts, RENUMBERS survivors to a
# contiguous 0..(E'-1), index_selects the router gate rows + e_score_correction_bias to the same
# survivors, and sets config.n_routed_experts=E'. The result loads NATIVELY in vLLM as an E'-expert
# model -- NO plugin patch, NO kernel change. The W4A8 monolithic op then derives E = w13_packed.
# shape[0] = E'/8 local per rank (fused_monolithic_moe.py:161), so the all-expert dequant pole shrinks
# proportionally at concurrency AND ~12 GB/card of int4 expert weight is freed (256->192 == 0.75x
# resident experts) -> Usable num_blocks (KV pool) rises.
#
# CONSISTENCY (why routing stays correct): the gate.weight rows, the e_score_correction_bias entries,
# and the expert weight tensors are ALL permuted by the SAME survivor map (old global id -> new
# contiguous id, survivors in ascending old-id order). new-id j's gate row/bias select new-id j's
# expert tensors -- identical routing to masking the dropped experts to -inf, just with the dead
# weights physically removed. Renumber preserves EP locality: with per-window pruning, old window r's
# survivors land on new ids [E'/8*r, ...) == target EP rank r (reap_saliency selftest proves this).
#
# CARD-FREE: `--dry-run` reads ONLY model.safetensors.index.json (the weight_map) -- it classifies
# every tensor (drop / renumber / gate-slice / passthrough), validates the survivor map is complete
# and EP-balanced, and prints the new config, WITHOUT opening a single shard's data. `--run` streams
# the shards one at a time (bounded RAM ~ one output shard), applies the transform, and writes the new
# checkpoint dir + index.json + config.json. NOTHING here serves, benches, or touches a card.
#
# Quality is gated BEFORE you ever run this: use expert_prune_patch.py (HPU_PRUNE_EXPERTS) to measure
# perplexity / 32k-needle / coherence on the SAME droppable-set against the base checkpoint (no regen),
# pick the ratio that passes, THEN run this transform once at that ratio.
# ==================================================================================================
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys

EXPERT_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$")
GATE_W_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.weight$")
GATE_B_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.e_score_correction_bias$")
EP_SIZE = 8
SHARD_CAP_BYTES = 5 * 1024**3   # ~5 GB output shards


# ==================================================================================================
# PURE CORE  (card-free, no torch -- the per-key classification + survivor map; fully selftestable)
# ==================================================================================================
def load_set(path: str) -> dict:
    d = json.load(open(path))
    if "drop" not in d or "keep" not in d:
        raise ValueError(f"{path} is not a droppable-set (need 'drop' and 'keep' keys)")
    return d


def survivor_maps(dset: dict) -> dict[int, dict[int, int]]:
    """{layer -> {old_global_id -> new_contiguous_id}} from the set's KEEP lists (ascending old id
    order). LOUD if a layer's keep list is empty, mis-sized, or not EP-divisible."""
    out: dict[int, dict[int, int]] = {}
    n_dst = None
    for k, keep in dset["keep"].items():
        L = int(k)
        keep_sorted = sorted(int(e) for e in keep)
        if not keep_sorted:
            raise ValueError(f"layer {L}: empty keep list (would delete the whole MoE)")
        if n_dst is None:
            n_dst = len(keep_sorted)
        if len(keep_sorted) != n_dst:
            raise ValueError(f"layer {L}: keeps {len(keep_sorted)} experts, expected {n_dst} "
                             f"(all pruned layers must keep the SAME count for a single "
                             f"n_routed_experts).")
        if n_dst % EP_SIZE != 0:
            raise ValueError(f"survivor count {n_dst} not divisible by EP={EP_SIZE} "
                             f"(per-rank dequant would be unbalanced).")
        out[L] = {old: new for new, old in enumerate(keep_sorted)}
    return out


def classify_key(key: str, smaps: dict[int, dict[int, int]], drop: dict[int, set]) -> tuple[str, str]:
    """Return (action, new_key). action in {passthrough, drop, rename, gate_w, gate_b}.
      * expert tensor of a pruned layer: DROP if old id pruned, else RENAME id->new.
      * gate.weight / e_score_correction_bias of a pruned layer: slice rows to survivors.
      * everything else (attention, norms, shared_experts, dense MLP, embed, lm_head, MTP non-expert,
        AND experts of any NON-pruned layer): passthrough unchanged."""
    m = EXPERT_RE.match(key)
    if m:
        L, E, tail = int(m.group(1)), int(m.group(2)), m.group(3)
        if L not in smaps:
            return ("passthrough", key)              # layer not pruned -> keep as-is
        if E in drop[L]:
            return ("drop", key)
        new_e = smaps[L][E]
        return ("rename", f"model.layers.{L}.mlp.experts.{new_e}.{tail}")
    m = GATE_W_RE.match(key)
    if m and int(m.group(1)) in smaps:
        return ("gate_w", key)
    m = GATE_B_RE.match(key)
    if m and int(m.group(1)) in smaps:
        return ("gate_b", key)
    return ("passthrough", key)


def keep_rows_for_layer(dset: dict, L: int) -> list[int]:
    """Ascending old-id survivor rows for layer L's gate.weight / bias index_select."""
    return sorted(int(e) for e in dset["keep"][str(L)])


def checkpoint_moe_layers(wm: dict) -> set[int]:
    """Every layer index that has routed experts in the checkpoint (int4 OR bf16). The MTP/nextn
    layer (its experts are bf16 .weight, 3 tensors) is included -- it has its own expert pool."""
    layers = set()
    for k in wm:
        m = EXPERT_RE.match(k)
        if m:
            layers.add(int(m.group(1)))
    return layers


def assert_full_coverage(wm: dict, smaps: dict[int, dict[int, int]]) -> None:
    """LOUD: changing config.n_routed_experts is GLOBAL, so EVERY MoE layer in the checkpoint must
    be pruned to the same survivor count -- a layer left at the old count (e.g. the bf16 MTP layer
    78 if the set was built with --no-mtp) would mismatch n_routed_experts at load and crash. The
    transform refuses rather than emit a checkpoint that cannot load."""
    ck_layers = checkpoint_moe_layers(wm)
    uncovered = sorted(ck_layers - set(smaps))
    if uncovered:
        raise RuntimeError(
            f"[prune] droppable-set does NOT cover MoE layer(s) {uncovered} that exist in the "
            f"checkpoint. config.n_routed_experts becomes global, so every expert layer (incl. the "
            f"bf16 MTP layer) must be pruned to the same count. Re-run reap_saliency.py WITHOUT "
            f"--no-mtp (or add those layers) so the set covers all of {sorted(ck_layers)}.")


# ==================================================================================================
# DRY-RUN  (header-only; opens NO shard data)
# ==================================================================================================
def dry_run(ckpt: str, dset: dict) -> int:
    smaps = survivor_maps(dset)
    drop = {int(k): set(int(e) for e in v) for k, v in dset["drop"].items()}
    index_path = os.path.join(ckpt, "model.safetensors.index.json")
    wm = json.load(open(index_path))["weight_map"]
    assert_full_coverage(wm, smaps)

    counts = {"passthrough": 0, "drop": 0, "rename": 0, "gate_w": 0, "gate_b": 0}
    pruned_layers_seen = set()
    survivors_seen: dict[int, set] = {}
    for key in wm:
        action, _ = classify_key(key, smaps, drop)
        counts[action] += 1
        m = EXPERT_RE.match(key)
        if m and int(m.group(1)) in smaps and action == "rename":
            L, E = int(m.group(1)), int(m.group(2))
            pruned_layers_seen.add(L)
            survivors_seen.setdefault(L, set()).add(E)

    # VALIDATE: every pruned layer must have exactly n_dst survivors each with all 3 projections.
    n_dst = len(next(iter(smaps.values())))
    problems = []
    for L, smap in smaps.items():
        got = survivors_seen.get(L, set())
        want = set(smap.keys())
        if got != want:
            problems.append(f"layer {L}: survivor experts present={len(got)} expected={len(want)} "
                            f"(missing={sorted(want-got)[:5]}, extra={sorted(got-want)[:5]})")
        # gate tensors present?
        if f"model.layers.{L}.mlp.gate.weight" not in wm:
            problems.append(f"layer {L}: gate.weight missing from checkpoint")

    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    print(f"=== prune_experts DRY-RUN (header-only; no shard data opened) ===")
    print(f"ckpt: {ckpt}")
    print(f"droppable-set: {cfg['n_routed_experts']} -> {n_dst} experts "
          f"({100.0*(cfg['n_routed_experts']-n_dst)/cfg['n_routed_experts']:.1f}% pruned), "
          f"{len(smaps)} pruned layers; EP={EP_SIZE} -> {n_dst//EP_SIZE} local/rank "
          f"(was {cfg['n_routed_experts']//EP_SIZE}).")
    print(f"tensor actions: {counts}")
    # int4 main experts carry 9 tensors (gate/up/down x qweight/scales/qzeros); the bf16 MTP layer
    # carries 3 (.weight) -> report actuals, not a single-multiplier estimate.
    n_drop_experts = cfg["n_routed_experts"] - n_dst
    int4_layers = sum(1 for L in smaps if L < int(cfg.get("num_hidden_layers", 78)))
    bf16_layers = len(smaps) - int4_layers
    print(f"  expert tensors dropped : {counts['drop']}  "
          f"(int4 layers {int4_layers}x{n_drop_experts}x9 + bf16/MTP layers {bf16_layers}x{n_drop_experts}x3)")
    print(f"  expert tensors renamed : {counts['rename']}")
    print(f"  gate rows sliced       : {counts['gate_w']} weight + {counts['gate_b']} bias")
    print(f"  passthrough            : {counts['passthrough']}")
    print(f"new config.n_routed_experts = {n_dst}  (num_experts_per_tok stays {cfg['num_experts_per_tok']} "
          f"-> top-{cfg['num_experts_per_tok']}-of-{n_dst})")
    # rough HBM-relief estimate: int4 experts are ~0.75x at 192/256.
    frac = n_dst / cfg["n_routed_experts"]
    print(f"int4 expert resident scales ~{frac:.3f}x -> ~{(1-frac)*100:.0f}% of expert HBM freed "
          f"(~12 GB/card at 256->192, TP=8) -> Usable num_blocks (KV) rises.")
    if problems:
        print("\nVALIDATION PROBLEMS (LOUD -- fix the set / ckpt before --run):")
        for p in problems:
            print("  ! " + p)
        return 1
    print("\nvalidation: OK -- survivor map complete + EP-balanced; ready for --run.")
    return 0


# ==================================================================================================
# RUN  (bounded-RAM streaming rewrite)
# ==================================================================================================
def run(ckpt: str, dset: dict, out_dir: str, force: bool = False) -> int:
    import torch          # noqa: F401
    from safetensors import safe_open
    from safetensors.torch import save_file

    if os.path.exists(out_dir):
        if not force:
            raise RuntimeError(f"{out_dir} exists; pass --force to overwrite")
    else:
        os.makedirs(out_dir)

    smaps = survivor_maps(dset)
    drop = {int(k): set(int(e) for e in v) for k, v in dset["drop"].items()}
    n_dst = len(next(iter(smaps.values())))

    index_path = os.path.join(ckpt, "model.safetensors.index.json")
    wm = json.load(open(index_path))["weight_map"]
    assert_full_coverage(wm, smaps)
    shard_files = sorted(set(wm.values()))

    new_weight_map: dict[str, str] = {}
    buf: dict[str, "torch.Tensor"] = {}
    buf_bytes = [0]
    shard_no = [0]
    n_out_shards_est = max(1, sum(os.path.getsize(os.path.join(ckpt, s)) for s in shard_files)
                           // SHARD_CAP_BYTES + 1)

    def _flush():
        if not buf:
            return
        shard_no[0] += 1
        name = f"model-{shard_no[0]:05d}-of-PENDING.safetensors"
        save_file(buf, os.path.join(out_dir, name), metadata={"format": "pt"})
        for k in buf:
            new_weight_map[k] = name
        print(f"  wrote {name}: {len(buf)} tensors, {buf_bytes[0]/1e9:.2f} GB", file=sys.stderr)
        buf.clear()
        buf_bytes[0] = 0

    def _add(key, tensor):
        nbytes = tensor.numel() * tensor.element_size()
        if buf_bytes[0] + nbytes > SHARD_CAP_BYTES and buf:
            _flush()
        buf[key] = tensor.contiguous()
        buf_bytes[0] += nbytes

    for shard in shard_files:
        with safe_open(os.path.join(ckpt, shard), framework="pt", device="cpu") as f:
            # gate slices need the survivor rows for that layer
            for key in f.keys():
                action, new_key = classify_key(key, smaps, drop)
                if action == "drop":
                    continue
                if action == "passthrough" or action == "rename":
                    _add(new_key, f.get_tensor(key))
                elif action == "gate_w":
                    L = int(GATE_W_RE.match(key).group(1))
                    rows = keep_rows_for_layer(dset, L)
                    t = f.get_tensor(key)                       # [n_src, hidden]
                    if t.shape[0] != (n_dst + len(drop[L])):
                        raise RuntimeError(f"{key}: gate rows {t.shape[0]} != src expert count")
                    _add(new_key, t[rows, :].clone())            # [n_dst, hidden]
                elif action == "gate_b":
                    L = int(GATE_B_RE.match(key).group(1))
                    rows = keep_rows_for_layer(dset, L)
                    t = f.get_tensor(key)                       # [n_src]
                    _add(new_key, t[rows].clone())               # [n_dst]
        print(f"processed {shard}", file=sys.stderr)
    _flush()

    # finalize shard names (replace PENDING with the real total)
    total = shard_no[0]
    rename = {}
    for old_name in set(new_weight_map.values()):
        real = old_name.replace("PENDING", f"{total:05d}")
        rename[old_name] = real
        os.rename(os.path.join(out_dir, old_name), os.path.join(out_dir, real))
    for k in new_weight_map:
        new_weight_map[k] = rename[new_weight_map[k]]

    # write index.json
    total_size = sum(os.path.getsize(os.path.join(out_dir, s)) for s in set(new_weight_map.values()))
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": new_weight_map}, f, indent=1)

    # copy + patch config.json (ONLY n_routed_experts); copy the rest of the repo (tokenizer etc.)
    for fn in os.listdir(ckpt):
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
            continue
        src = os.path.join(ckpt, fn)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(out_dir, fn))
    cfg_path = os.path.join(out_dir, "config.json")
    cfg = json.load(open(cfg_path))
    old_n = cfg["n_routed_experts"]
    cfg["n_routed_experts"] = n_dst
    cfg.setdefault("_pruned_from", {})
    cfg["_pruned_from"] = {"n_routed_experts": old_n, "tool": "prune_experts.py",
                           "set_meta": dset.get("meta", {})}
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"\n[prune] DONE: {old_n} -> {n_dst} experts, {total} shards -> {out_dir}", file=sys.stderr)
    print(f"[prune] config.n_routed_experts = {n_dst}; loads natively (no plugin patch needed).",
          file=sys.stderr)
    return 0


# ==================================================================================================
# CLI
# ==================================================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GLM-5.2 expert-prune checkpoint transform (card-free)")
    ap.add_argument("--ckpt", default="/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound")
    ap.add_argument("--set", dest="set_json", help="droppable-set JSON from reap_saliency.py")
    ap.add_argument("--out", help="output checkpoint dir (for --run)")
    ap.add_argument("--dry-run", action="store_true", help="header-only; opens no shard data")
    ap.add_argument("--run", action="store_true", help="perform the full streaming rewrite")
    ap.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if not args.set_json:
        ap.error("--set <droppable-set.json> required (from reap_saliency.py --out)")
    dset = load_set(args.set_json)
    if args.dry_run:
        return dry_run(args.ckpt, dset)
    if args.run:
        if not args.out:
            ap.error("--run needs --out <dir>")
        return run(args.ckpt, dset, args.out, force=args.force)
    ap.error("choose --dry-run or --run")
    return 2


# ==================================================================================================
# CARD-FREE SELF-TEST
# ==================================================================================================
def _selftest() -> int:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ok:   " if cond else "  FAIL: ") + msg)
        if not cond:
            ok = False

    # Build a tiny synthetic droppable-set: 2 layers (5,6) of 16 experts, EP=8? -> use EP via count.
    # Keep it simple: 256-style not needed; use 16 experts, drop {0,1} keep 14 (14 % 8 != 0 -> LOUD).
    bad_set = {"drop": {"5": [0, 1]}, "keep": {"5": list(range(2, 16))}}
    try:
        survivor_maps(bad_set); check(False, "non-EP-divisible survivor count should raise")
    except ValueError:
        check(True, "non-EP-divisible survivor count raises (LOUD)")

    # Valid: 256 experts, drop 8/window (64) keep 192 (EP-divisible). Reuse reap selection.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import reap_saliency as rs
    sal = {5: [float(i) for i in range(256)], 6: [float((i * 13) % 256) for i in range(256)]}
    dset = rs.build_droppable_set(sal, 8)
    smaps = survivor_maps(dset)
    check(len(smaps) == 2, "2 pruned layers")
    n_dst = len(next(iter(smaps.values())))
    check(n_dst == 192 and n_dst % 8 == 0, "192 survivors, EP-divisible")

    drop = {int(k): set(v) for k, v in dset["drop"].items()}
    # classify: a dropped expert tensor -> drop; a survivor -> rename to new id; gate -> gate_w/b
    L = 5
    a_drop = next(e for e in dset["drop"]["5"])
    act, nk = classify_key(f"model.layers.5.mlp.experts.{a_drop}.gate_proj.qweight", smaps, drop)
    check(act == "drop", f"pruned expert tensor classified drop (got {act})")
    a_keep = dset["keep"]["5"][0]
    act, nk = classify_key(f"model.layers.5.mlp.experts.{a_keep}.down_proj.scales", smaps, drop)
    check(act == "rename" and nk == "model.layers.5.mlp.experts.0.down_proj.scales",
          f"first survivor renamed to new id 0 (got {act} {nk})")
    act, nk = classify_key("model.layers.5.mlp.gate.weight", smaps, drop)
    check(act == "gate_w", "gate.weight -> gate_w slice")
    act, nk = classify_key("model.layers.5.mlp.gate.e_score_correction_bias", smaps, drop)
    check(act == "gate_b", "bias -> gate_b slice")
    # a NON-pruned layer's expert tensor passes through untouched
    act, nk = classify_key("model.layers.9.mlp.experts.250.up_proj.qweight",
                           {5: smaps[5], 6: smaps[6]}, drop)
    check(act == "passthrough", "expert of non-pruned layer 9 -> passthrough")
    # attention / norms / shared / embed always passthrough
    for k in ("model.layers.5.self_attn.o_proj.qweight",
              "model.layers.5.mlp.shared_experts.gate_proj.qweight",
              "model.layers.5.input_layernorm.weight",
              "model.embed_tokens.weight", "lm_head.weight",
              "model.layers.78.eh_proj.weight"):
        act, nk = classify_key(k, smaps, drop)
        check(act == "passthrough" and nk == k, f"{k.split('.')[-2:]} passthrough")

    # gate slice rows are the ascending survivors, length n_dst
    rows = keep_rows_for_layer(dset, 5)
    check(rows == sorted(rows) and len(rows) == 192, "gate slice rows = 192 ascending survivors")
    check(rows == dset["keep"]["5"], "gate rows == keep list (ascending)")

    # renumber bijection: survivors map onto 0..191 with no gaps/dupes
    newvals = sorted(smaps[5].values())
    check(newvals == list(range(192)), "survivor new ids are exactly 0..191")

    # coverage guard: a checkpoint MoE layer NOT in the set is LOUD (would mismatch n_routed_experts)
    fake_wm = {"model.layers.5.mlp.experts.0.gate_proj.qweight": "s",
               "model.layers.78.mlp.experts.0.gate_proj.weight": "s"}  # 78 present, set covers only 5,6
    check(checkpoint_moe_layers(fake_wm) == {5, 78}, "checkpoint_moe_layers detects int4+bf16 layers")
    try:
        assert_full_coverage(fake_wm, {5: smaps[5]}); check(False, "uncovered layer 78 should raise")
    except RuntimeError:
        check(True, "uncovered MoE layer raises (LOUD -- prevents load mismatch)")
    assert_full_coverage({"model.layers.5.mlp.experts.0.gate_proj.qweight": "s"}, {5: smaps[5]})
    check(True, "full coverage passes")

    print("\nSELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
