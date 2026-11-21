#!/usr/bin/env python3
# ==================================================================================================
# quantize_glm52_int4.py
#
# AutoRound INT4 recipe for the GLM-5.2 (glm_moe_dsa) ROUTED EXPERTS — stage ① of the GLM-5.2
# int4(experts) + fp8(other) + fp8(MTP head) build. Matches this box's proven AutoRound -> hpu-moe-ext
# path (same contract as quantize_m3_int4.py and the INC4AI/GLM-5.1-int4-mixed-AutoRound checkpoint
# the hpu-moe-ext int4 MoE kernel was validated against).
#
# WHAT GETS QUANTIZED (INT4, bits=4 group_size=128 sym, exported auto_round:auto_gptq):
#   * ONLY the 256 ROUTED experts (gate_proj/up_proj/down_proj) of the MoE layers (layers 3..77).
#     Checkpoint tensor names (ground truth from the GLM-5.2 shard headers):
#       model.layers.{L}.mlp.experts.{E}.{gate_proj,up_proj,down_proj}.weight
#
# WHAT STAYS BF16 here (ignored / full precision) — these become fp8 in stage ② (the fp8-other pass),
# NOT in this script. This script keeps them bf16; the downstream fp8 pass converts the big Linears:
#   * ALL attention / MLA   : self_attn.{q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj} + norms
#   * DSA lightning indexer  : self_attn.indexer.* (wk/wq_b/weights_proj/k_norm) — STAYS fp16 forever
#   * Router gate + bias     : mlp.gate + mlp.gate.e_score_correction_bias
#   * Shared expert (1)      : mlp.shared_experts.{gate,up,down}_proj
#   * Dense-prefix MLPs (0..2): layers.{0,1,2}.mlp.{gate,up,down}_proj
#   * MTP head (layer 78)    : EXCLUDED entirely — the native MTP head is fp8-grafted separately
#                              (mtp_fp8_quant.py / mtp_fp8_graft.py). num_hidden_layers=78 so the MTP
#                              nextn layer is index 78, which is NOT in range(78) -> auto-excluded.
#   * Embeddings / lm_head   : model.embed_tokens, lm_head
#   * All norms              : input_layernorm, post_attention_layernorm, model.norm, *_layernorm
#
# WHY this split: it is exactly the GLM-5.1 "int4-mixed" contract that hpu-moe-ext autodetects.
# hpu-moe-ext treats the *stored* format as ground truth: it scans the safetensors shard headers
# for tensors ending in ".qweight" and routes only those modules through the int4 MoE kernel; every
# tensor without a .qweight is loaded at its stored dtype. So the ONLY thing that must be true for a
# clean int4 serve is: the routed experts (and nothing else) are packed int4. This recipe enforces
# that via AutoRound's per-module `layer_config`.
#
# ------------------------------------------------------------------------------------------------
# CARD-FREE NOTE: importing this module and running `--dry-run` does NOT need torch / transformers /
# auto_round and does NOT load any weights. It parses config.json + the safetensors *headers* only
# (metadata, a few KB per shard) — so it VALIDATES THE RECIPE ON A PARTIAL DOWNLOAD too (any expert
# shard present is classified; the locked regex covers the rest). The real quant (`--run`) is GATED.
# ==================================================================================================
#
# ================================  REQUIREMENTS for the REAL run  ================================
# HARD gates. `--run` refuses to start unless they are met.
#
# *** MEMORY STRATEGY: the ~1.4 TiB bf16 model does NOT fit host RAM, so we do NOT load it. `--run`
# uses AutoRound 0.13.1's MODEL-FREE RTN path (auto_round.compressors.model_free): given the model
# PATH (string), it streams the safetensors shards ONE AT A TIME (1-deep prefetch + 1-deep async
# write), quantizes eligible 2-D Linear weights per-tensor (round-to-nearest + per-group int scales),
# packs auto_round:auto_gptq, writes output shards, and clear_memory() after each shard. Peak RSS
# plateaus at ~one shard, NEVER the full 1.4 TiB. ***
#
# 1. DOWNLOAD COMPLETE: SRC_DIR has all 282 shards (model-00001..00282) + model.safetensors.index.json.
# 2. transformers importable + config.json present (model-free RTN needs config.json + the safetensors;
#    glm_moe_dsa modeling code is NOT required for the model-free path).
# 3. auto_round >= 0.13.0 installed (the model-free streaming RTN path lives here).
# 4. NO Gaudi card needed — model-free RTN is host-side shard I/O + packing (CPU). Do NOT touch the
#    serving cards.
#
# ================================  OUTPUT  ================================
#   /mnt/fastmodels/GLM-5.2-int4-experts-AutoRound  (int4 experts + bf16 rest; stage ② rewrites the
#   non-expert big Linears to fp8 in place / to the final dir). Packed format: auto_round:auto_gptq.
# ==================================================================================================

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys

# --------------------------------------------------------------------------------------------------
# Static config -- the contract. Edit here, nowhere else.
# --------------------------------------------------------------------------------------------------
SRC_DIR = "/mnt/data1/GLM-5.2"
OUT_DIR = "/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound"

BITS = 4
GROUP_SIZE = 128
SYM = True
ITERS = 0                      # RTN -- matches the GLM-5.1 int4-mixed export ("iters": 0)
DATA_TYPE = "int"
PACKING_FORMAT = "auto_round:auto_gptq"

# GLM-5.2 is a FLAT (non-multimodal) checkpoint: tensors live under "model.*" (not "language_model.*").
LM_PREFIX = "model"

# Routed-expert weight leaf names (GLM glm_moe_dsa naming; == vllm get_expert_mapping gate/up/down).
EXPERT_LEAVES = ("gate_proj", "up_proj", "down_proj")

# Calibration corpus (loaded lazily by auto_round at run time; RTN iters=0 barely uses it — matches
# the GLM-5.1 export). Kept for parity with the proven recipe.
NSAMPLES = 128
SEQLEN = 2048
CALIB_DATASET = "NeelNanda/pile-10k"

# GLM-5.2 full bf16 size (753B * 2 bytes). Used only for the size projection when shards are
# incomplete; the int4-vs-bf16 SELECTION is always exact (from real shard headers).
FULL_BF16_GIB = 1402.0


# --------------------------------------------------------------------------------------------------
# ground-truth helpers (stdlib only; no torch / transformers needed for dry-run)
# --------------------------------------------------------------------------------------------------

def _load_config() -> dict:
    with open(os.path.join(SRC_DIR, "config.json")) as f:
        return json.load(f)


def _text_cfg(cfg: dict) -> dict:
    # GLM-5.2 is flat — no text_config nesting. (Kept defensive: honor text_config if a future
    # multimodal GLM variant adds one.)
    return cfg.get("text_config", cfg)


def _n_routed_experts(cfg: dict) -> int:
    tc = _text_cfg(cfg)
    for k in ("n_routed_experts", "num_local_experts", "num_experts"):
        if k in tc:
            return int(tc[k])
    raise KeyError("config has no routed-expert count (n_routed_experts/num_local_experts)")


def _moe_layer_ids(cfg: dict) -> list[int]:
    """Layer indices that are MoE (have routed experts): [first_k_dense_replace, num_hidden_layers).

    GLM-5.2: first_k_dense_replace=3, num_hidden_layers=78 -> [3..77]. The MTP nextn layer (index 78)
    is NOT in range(num_hidden_layers) so it is auto-excluded (its head is fp8-grafted separately).
    Honors an explicit moe_layer_freq LIST if a config ever ships one.
    """
    tc = _text_cfg(cfg)
    freq = tc.get("moe_layer_freq")
    n = int(tc.get("num_hidden_layers"))
    if isinstance(freq, list):
        return [i for i, v in enumerate(freq) if int(v) == 1]
    fk = int(tc.get("first_k_dense_replace", 0) or 0)
    return [i for i in range(n) if i >= fk]


def _dense_layer_ids(cfg: dict) -> list[int]:
    tc = _text_cfg(cfg)
    n = int(tc.get("num_hidden_layers"))
    moe = set(_moe_layer_ids(cfg))
    return [i for i in range(n) if i not in moe]


def _iter_shard_headers(src: str):
    """Yield (tensor_name, dtype_str, [shape]) from every present safetensors shard header.
    Metadata only -- reads the leading JSON header of each shard, never the tensor bytes."""
    for path in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            yield k, v.get("dtype", "?"), v.get("shape", [])


_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1,
                "I16": 2, "I32": 4, "I64": 8, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


def _numel(shape):
    n = 1
    for s in shape:
        n *= int(s)
    return n


# --------------------------------------------------------------------------------------------------
# the quantize-vs-keep decision -- the SINGLE source of truth for both the recipe and the dry-run.
# Returns True iff `name` is a ROUTED-expert weight in a MoE layer (-> INT4). Everything else bf16.
# --------------------------------------------------------------------------------------------------
_EXPERT_RE = re.compile(
    r"^" + re.escape(LM_PREFIX)
    + r"\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)


def is_routed_expert_weight(name: str, moe_layers: set[int]) -> bool:
    m = _EXPERT_RE.match(name)
    if not m:
        return False
    return int(m.group(1)) in moe_layers


def _is_mtp_layer(name: str, num_hidden_layers: int) -> bool:
    """The nextn MTP layer is index >= num_hidden_layers (GLM-5.2: layer 78). Excluded from int4 —
    its head is fp8-grafted separately. Never int4 even if it carries an .experts.* tensor."""
    m = re.match(r"^" + re.escape(LM_PREFIX) + r"\.layers\.(\d+)\.", name)
    return bool(m) and int(m.group(1)) >= num_hidden_layers


# --------------------------------------------------------------------------------------------------
# AutoRound layer_config builder. AutoRound quantizes by default; we pin every NON-routed-expert
# module to bits=16 (bf16, skipped). Grounded in the STORED tensor names (not assumed naming).
# --------------------------------------------------------------------------------------------------

def build_layer_config(cfg: dict) -> tuple[dict, int]:
    """Return (AutoRound `layer_config`, n_seen). Routed experts -> int4; everything else bits=16."""
    moe_layers = set(_moe_layer_ids(cfg))
    n_hidden = int(_text_cfg(cfg)["num_hidden_layers"])
    layer_config: dict[str, dict] = {}
    seen = 0
    for name, _dt, _shape in _iter_shard_headers(SRC_DIR):
        if not name.endswith(".weight"):
            mod = name[: name.rfind(".")] if "." in name else name
            layer_config.setdefault(mod, {"bits": 16, "data_type": "float"})
            continue
        mod = name[: -len(".weight")]
        seen += 1
        if _is_mtp_layer(name, n_hidden):
            layer_config[mod] = {"bits": 16, "data_type": "float"}     # MTP head -> fp8 graft, not int4
        elif is_routed_expert_weight(name, moe_layers):
            layer_config[mod] = {"bits": BITS, "group_size": GROUP_SIZE, "sym": SYM,
                                 "data_type": DATA_TYPE}
        else:
            layer_config[mod] = {"bits": 16, "data_type": "float"}     # keep bf16 (stage ② -> fp8)
    return layer_config, seen


# --------------------------------------------------------------------------------------------------
# DRY-RUN: resolve quantize-vs-keep against the real config + shard headers. No weights loaded.
# --------------------------------------------------------------------------------------------------

def dry_run() -> int:
    cfg = _load_config()
    tc = _text_cfg(cfg)
    moe_layers = _moe_layer_ids(cfg)
    dense_layers = _dense_layer_ids(cfg)
    n_experts = _n_routed_experts(cfg)
    n_layers = int(tc.get("num_hidden_layers"))
    moe_inter = int(tc.get("moe_intermediate_size"))
    hidden = int(tc.get("hidden_size"))

    print("=" * 96)
    print("GLM-5.2 INT4 (routed experts only) -- AutoRound recipe DRY-RUN")
    print("=" * 96)
    print(f"src                : {SRC_DIR}")
    print(f"out                : {OUT_DIR}")
    print(f"text layers        : {n_layers}  (dense {dense_layers[0]}..{dense_layers[-1]} -> bf16, "
          f"MoE {moe_layers[0]}..{moe_layers[-1]} -> routed experts int4; MTP layer {n_layers} EXCLUDED)")
    print(f"routed experts/lyr : {n_experts}   leaves={EXPERT_LEAVES}   hidden={hidden} moe_inter={moe_inter}")
    print(f"quant params       : bits={BITS} group_size={GROUP_SIZE} sym={SYM} iters={ITERS} "
          f"data_type={DATA_TYPE} packing={PACKING_FORMAT}")
    print()

    shards = sorted(glob.glob(os.path.join(SRC_DIR, "*.safetensors")))
    idx = glob.glob(os.path.join(SRC_DIR, "*.index.json"))
    total_expected = None
    m = re.search(r"-of-(\d+)\.safetensors$", shards[-1]) if shards else None
    if m:
        total_expected = int(m.group(1))
    complete = bool(idx) and total_expected is not None and len(shards) >= total_expected
    print(f"shards present     : {len(shards)}"
          + (f" / {total_expected} expected" if total_expected else "")
          + ("   index.json: yes" if idx else "   index.json: MISSING"))
    print(f"download complete  : {complete}"
          + ("" if complete else "   <-- --run is GATED until this is True (dry-run still valid)"))
    print()

    int4_mods: dict[str, int] = {}
    bf16_mods: dict[str, int] = {}
    mtp_mods: dict[str, int] = {}
    int4_bytes = 0
    bf16_bytes = 0
    int4_numel = 0
    moe_set = set(moe_layers)

    def patt(name: str) -> str:
        return re.sub(r"\.\d+\.", ".N.", name)

    for name, dt, shape in _iter_shard_headers(SRC_DIR):
        b = _DTYPE_BYTES.get(dt, 2) * _numel(shape)
        if _is_mtp_layer(name, n_layers):
            mtp_mods[patt(name)] = mtp_mods.get(patt(name), 0) + 1
            bf16_bytes += b
            continue
        if name.endswith(".weight") and is_routed_expert_weight(name, moe_set):
            int4_mods[patt(name)] = int4_mods.get(patt(name), 0) + 1
            int4_bytes += b
            int4_numel += _numel(shape)
        else:
            bf16_mods[patt(name)] = bf16_mods.get(patt(name), 0) + 1
            bf16_bytes += b

    print("-" * 96)
    print("MODULES THAT WILL BE INT4  (routed experts only):")
    print("-" * 96)
    for p in sorted(int4_mods):
        print(f"  [int4] x{int4_mods[p]:<6d} {p}")
    if not int4_mods:
        print("  (no expert shards present yet -- pattern locked to:)")
        print(f"  [int4]  {LM_PREFIX}.layers.<MoE>.mlp.experts.<E>.<gate|up|down>_proj.weight")
    print()
    print("-" * 96)
    print("MODULES KEPT BF16 here  (stage ② converts the big Linears -> fp8; small/sensitive stay fp16):")
    print("-" * 96)
    for p in sorted(bf16_mods):
        print(f"  [bf16] x{bf16_mods[p]:<6d} {p}")
    print()
    if mtp_mods:
        print("-" * 96)
        print(f"MTP HEAD (layer {n_layers}) -- EXCLUDED from int4 (fp8-grafted separately):")
        print("-" * 96)
        for p in sorted(mtp_mods):
            print(f"  [skip] x{mtp_mods[p]:<6d} {p}")
        print()

    # --- assert ONLY routed experts are int4 ---
    bad = [p for p in int4_mods
           if ".mlp.experts." not in p
           or not p.rstrip().endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight"))]
    assert not bad, f"NON-EXPERT TENSOR SELECTED FOR INT4: {bad}"
    leaked = [p for p in bf16_mods
              if ".mlp.experts." in p
              and p.rstrip().endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight"))]
    assert not leaked, f"ROUTED EXPERT LEAKED INTO BF16 KEEP-LIST: {leaked}"
    # assert the shared expert did NOT get picked for int4 (it must stay full precision)
    sh = [p for p in int4_mods if "shared_expert" in p]
    assert not sh, f"SHARED EXPERT SELECTED FOR INT4 (must stay fp16/fp8): {sh}"
    print("CHECK: only routed-expert gate/up/down_proj selected for int4   ->  OK")
    print("CHECK: no routed expert leaked into the bf16 keep-list           ->  OK")
    print("CHECK: shared expert NOT selected for int4                       ->  OK")
    print()

    # --- size estimate ---
    packed_int4 = int4_numel * 0.5
    scale_bytes = (int4_numel / GROUP_SIZE) * 2
    int4_packed_seen = packed_int4 + scale_bytes
    print("-" * 96)
    print("SIZE ESTIMATE:")
    print("-" * 96)
    print(f"  bf16 kept (seen)         : {bf16_bytes/2**30:9.2f} GiB")
    print(f"  routed-expert bf16 (seen): {int4_bytes/2**30:9.2f} GiB -> "
          f"{int4_packed_seen/2**30:7.2f} GiB int4")
    if complete:
        out_est = bf16_bytes + int4_packed_seen
        print(f"  ESTIMATED OUTPUT SIZE    : {out_est/2**30:9.2f} GiB  (bf16 kept + packed experts)")
    else:
        expert_numel = n_experts * len(EXPERT_LEAVES) * len(moe_layers) * (hidden * moe_inter)
        expert_bf16 = expert_numel * 2 / 2**30
        expert_int4 = (expert_numel * 0.5 + (expert_numel / GROUP_SIZE) * 2) / 2**30
        kept_bf16 = FULL_BF16_GIB - expert_bf16
        out_est = kept_bf16 + expert_int4
        print(f"  [shards incomplete -> projecting from real expert dims; ~{FULL_BF16_GIB:.0f} GiB total]")
        print(f"  routed experts (all)     : {expert_bf16:9.2f} GiB bf16 -> {expert_int4:7.2f} GiB int4")
        print(f"  kept bf16 (all)          : {kept_bf16:9.2f} GiB  (stage ② fp8 -> ~half this)")
        print(f"  ESTIMATED OUTPUT SIZE    : ~{out_est:8.0f} GiB int4 stage (fp8 stage ② trims the rest)")
    print()

    print("-" * 96)
    n_expert_mats = n_experts * len(EXPERT_LEAVES) * len(moe_layers)
    print(f"RUNTIME (iters=0/RTN): {n_expert_mats:,} expert matrices to pack "
          f"({n_experts}x{len(EXPERT_LEAVES)}x{len(moe_layers)} MoE layers); ~6-10 h CPU (pack-bound).")
    print()

    try:
        import transformers as _tf  # noqa
        _tf_ok, _tf_ver = True, _tf.__version__
    except Exception:  # noqa: BLE001
        _tf_ok, _tf_ver = False, "?"
    try:
        import auto_round as _ar  # noqa
        from packaging.version import parse as _vp
        _ar_ver = getattr(_ar, "__version__", "?")
        _ar_ok = _vp(_ar_ver) >= _vp("0.13.0")
    except Exception:  # noqa: BLE001
        _ar_ver, _ar_ok = None, False

    print("=" * 96)
    print("GATED ON (the real --run refuses to start until ALL are true):")
    print("=" * 96)
    print(f"  [{'x' if complete else ' '}] download complete  ({len(shards)}"
          + (f"/{total_expected}" if total_expected else "") + " shards"
          + (", index present" if idx else ", index MISSING") + ")")
    print(f"  [{'x' if _tf_ok else ' '}] transformers importable + config.json present  ({_tf_ver})")
    print(f"  [{'x' if _ar_ok else ' '}] auto_round >= 0.13.0 (model-free streaming RTN)  (found {_ar_ver})")
    print(f"  [~] device: CPU (model-free host-side; no Gaudi card; do NOT touch serving cards)")
    print("=" * 96)
    return 0


# --------------------------------------------------------------------------------------------------
# REAL RUN -- gated. Imports torch/transformers/auto_round lazily so dry-run stays dependency-free.
# --------------------------------------------------------------------------------------------------

def _assert_can_run(device: str):
    errs = []
    shards = sorted(glob.glob(os.path.join(SRC_DIR, "*.safetensors")))
    idx = glob.glob(os.path.join(SRC_DIR, "*.index.json"))
    m = re.search(r"-of-(\d+)\.safetensors$", shards[-1]) if shards else None
    total = int(m.group(1)) if m else None
    if not (idx and total and len(shards) >= total):
        errs.append(f"download INCOMPLETE: {len(shards)}/{total} shards, "
                    f"index={'present' if idx else 'MISSING'} at {SRC_DIR}")
    try:
        import transformers  # noqa
    except Exception as e:  # noqa: BLE001
        errs.append(f"transformers not importable: {e!r}")
    if not os.path.exists(os.path.join(SRC_DIR, "config.json")):
        errs.append(f"config.json MISSING at {SRC_DIR}")
    try:
        import auto_round  # noqa
        from packaging.version import parse as _vparse
        if _vparse(getattr(auto_round, "__version__", "0")) < _vparse("0.13.0"):
            errs.append(f"auto_round {auto_round.__version__} too old; need >=0.13.0 for model-free RTN")
    except Exception as e:  # noqa: BLE001
        errs.append(f"auto_round not installed ({e!r}); pip install 'auto-round>=0.13.0'")
    if device == "hpu":
        try:
            import habana_frameworks.torch.hpu as hthpu  # noqa
            if not hthpu.is_available():
                errs.append("device=hpu requested but no HPU available")
        except Exception as e:  # noqa: BLE001
            errs.append(f"device=hpu requested but habana_frameworks not importable: {e!r}")
    if errs:
        print("REFUSING TO RUN -- unmet gates:", file=sys.stderr)
        for e in errs:
            print("  * " + e, file=sys.stderr)
        sys.exit(2)


def real_run(device: str) -> int:
    _assert_can_run(device)

    import torch  # noqa
    from transformers import AutoConfig, AutoTokenizer
    from auto_round import AutoRound

    cfg = _load_config()
    layer_config, _seen = build_layer_config(cfg)

    assert BITS in (2, 4, 8), f"model-free supports bits in (2,4,8); BITS={BITS}"
    assert DATA_TYPE == "int", f"model-free supports data_type='int'; DATA_TYPE={DATA_TYPE!r}"
    scheme = f"W{BITS}A16"

    print(f"[glm52-quant] loading config + tokenizer (trust_remote_code) from {SRC_DIR}")
    AutoConfig.from_pretrained(SRC_DIR, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(SRC_DIR, trust_remote_code=True)

    compute_device = "cpu"
    if device == "hpu":
        print("[glm52-quant] NOTE: model_free RTN is host-side; per-tensor math runs on CPU regardless "
              "of --device hpu (card-free).")

    n_int4 = sum(1 for v in layer_config.values() if v.get("bits") == BITS)
    n_bf16 = sum(1 for v in layer_config.values() if v.get("bits") == 16)
    print(f"[glm52-quant] contract: {n_int4} modules -> int4, {n_bf16} kept bf16 (stage ② -> fp8)")
    print(f"[glm52-quant] AutoRound MODEL-FREE (shard-by-shard, BOUNDED RAM) scheme={scheme} "
          f"group_size={GROUP_SIZE} sym={SYM} iters=0 packing={PACKING_FORMAT}")

    # MODEL-FREE LAYER_CONFIG ADAPTATION (same fix as quantize_m3_int4.py): model_free matches keys as
    # regexes and appends "." to digit-final keys. GLM expert leaves end in "_proj" (not a digit) so the
    # digit-suffix rewrite does NOT apply here — but a bare module key like "...mlp" (from a non-.weight
    # bias) could still over-broadly swallow experts. We therefore (1) $-anchor the expert int4 keys and
    # order them FIRST (first-match wins), and (2) drop any bf16 key whose regex would match an expert
    # tensor. build_layer_config() is left UNTOUCHED so --dry-run keeps operating on real module names.
    import re as _re
    from auto_round.utils.common import to_standard_regex as _to_std_re

    _moe_ids = _moe_layer_ids(cfg)
    _EXPERT_PROBE = f"{LM_PREFIX}.layers.{{L}}.mlp.experts.0.gate_proj"

    def _matches_expert(mod: str) -> bool:
        try:
            rx = _re.compile(_to_std_re(mod))
        except _re.error:
            return False
        return any(rx.search(_EXPERT_PROBE.format(L=L)) for L in _moe_ids)

    ar_layer_config: dict[str, dict] = {}
    rekeyed = 0
    for mod, spec in layer_config.items():
        if spec.get("bits") == BITS:
            ar_layer_config[mod + "$"] = spec
            rekeyed += 1
    dropped_bf16: list[str] = []
    for mod, spec in layer_config.items():
        if spec.get("bits") == 16:
            if _matches_expert(mod):
                dropped_bf16.append(mod)
                continue
            ar_layer_config[mod] = spec
    assert rekeyed == n_int4, f"re-key mismatch: rekeyed {rekeyed} != {n_int4} int4 modules"
    print(f"[glm52-quant] model-free layer_config: {rekeyed} expert int4 entries ($-anchored, first); "
          f"dropped {len(dropped_bf16)} over-broad bf16 prefix key(s): {dropped_bf16[:4]}"
          + (" ..." if len(dropped_bf16) > 4 else ""))

    _max_shards_env = os.environ.get("GLM52_QUANT_MAX_SHARDS")
    if _max_shards_env:
        _patch_model_free_max_shards(int(_max_shards_env))

    ar = AutoRound(
        model=SRC_DIR,                 # STRING PATH -> model-free streaming loader
        tokenizer=tok,
        scheme=scheme,
        group_size=GROUP_SIZE,
        sym=SYM,
        iters=ITERS,
        disable_opt_rtn=True,
        model_free=True,
        layer_config=ar_layer_config,
        device=compute_device,
        data_type=DATA_TYPE,
    )
    assert getattr(ar, "model_free", False) is True, (
        "AutoRound did NOT take the model-free route -- it would full-load ~1.4 TiB and OOM. "
        "Check auto_round version / scheme / iters.")

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[glm52-quant] quantizing + exporting {PACKING_FORMAT} -> {OUT_DIR} (the long part) ...")
    ar.quantize_and_save(OUT_DIR, format=PACKING_FORMAT, inplace=True)

    _finalize_config(cfg)
    print("[glm52-quant] DONE (int4 experts). Next: stage ② fp8-other pass on the non-expert Linears.")
    return 0


def _patch_model_free_max_shards(n: int) -> None:
    """TEMPORARY verification aid: cap the model-free shard loop at the first `n` shards (RAM-plateau
    check). Activated ONLY when GLM52_QUANT_MAX_SHARDS is set; never used in the full production run."""
    import auto_round.compressors.model_free as _mf
    _orig = _mf._list_weight_shards

    def _capped(source_dir, *a, **kw):
        shards = _orig(source_dir, *a, **kw)
        capped = shards[:n]
        print(f"[glm52-quant][VERIFY] GLM52_QUANT_MAX_SHARDS={n}: {len(shards)} -> {len(capped)} shards")
        return capped

    _mf._list_weight_shards = _capped


def _finalize_config(src_cfg: dict):
    """Stamp the exported config.json's quantization_config to the hpu-moe-ext-detected contract."""
    out_cfg_path = os.path.join(OUT_DIR, "config.json")
    if not os.path.exists(out_cfg_path):
        return
    with open(out_cfg_path) as f:
        oc = json.load(f)
    qc = oc.get("quantization_config", {})
    qc.update({
        "quant_method": "auto-round",
        "packing_format": PACKING_FORMAT,
        "bits": BITS,
        "group_size": GROUP_SIZE,
        "sym": SYM,
        "data_type": DATA_TYPE,
        "iters": ITERS,
        "block_name_to_quantize": [f"{LM_PREFIX}.layers"],
    })
    oc["quantization_config"] = qc
    with open(out_cfg_path, "w") as f:
        json.dump(oc, f, indent=2)
    # copy any trust_remote_code config helper if present (glm_moe_dsa is in-tree, usually none).
    for helper in glob.glob(os.path.join(SRC_DIR, "configuration_*.py")) + \
            glob.glob(os.path.join(SRC_DIR, "modeling_*.py")):
        import shutil
        shutil.copy2(helper, OUT_DIR)


# --------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true",
                   help="config+header-only validation; loads NO weights, needs no torch/auto_round")
    g.add_argument("--run", action="store_true",
                   help="the real quant; GATED on download+transformers+auto_round")
    ap.add_argument("--device", choices=["cpu", "hpu"], default="cpu",
                    help="cpu (default) or hpu (per-tensor math still runs on CPU; model-free is host-side)")
    args = ap.parse_args(argv)
    if args.dry_run:
        return dry_run()
    return real_run(args.device)


if __name__ == "__main__":
    raise SystemExit(main())
