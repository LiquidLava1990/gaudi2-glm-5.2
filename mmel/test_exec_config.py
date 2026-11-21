"""Card-free unit test / GATE for the L5 ExecConfig adapter (mmel/exec_config.py).

Proves the deliverable two ways, per DESIGN.md §2 W0.1 + the project triple-check rule:

  (1) DESIGN-TABLE ORACLE — for each of the four families, load its real
      config.json (or fall back to the table when a config is unreachable) and
      assert EVERY field ExecConfig.from_hf resolves equals the design-table value
      (MODERN_MOE_EXECUTION_LAYER_DESIGN.md §1.L5, ~lines 306-324).

  (2) STOCK layer_is_dense ORACLE — independently re-derive the per-layer
      dense/MoE decision straight from the raw config using the *stock* modeling
      rule for each family (deepseek_v2.py `idx >= first_k_dense_replace`;
      qwen3_moe.py `(idx not in mlp_only_layers) and (idx+1)%decoder_sparse_step==0`;
      GLM's explicit mlp_layer_types), and assert it equals cfg.layer_is_dense(i)
      for ALL layers, ALL families.

Run:  $HOME/.venvs/m3calib/bin/python $HOME/AI/mmel/test_exec_config.py
Exit 0 = all pass.  Prints a per-family PASS/FAIL line + which families used a
real config.json vs the design table.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exec_config as ec  # noqa: E402


# --------------------------------------------------------------------------------
# Where each family's config.json lives (on-disk first, then a public fetch).
# --------------------------------------------------------------------------------
GLM_PATH = "/mnt/fastmodels/GLM-5.2-int4-experts-AutoRound/config.json"
KIMI_PATH = "/mnt/data2/kimi-k2.7-code/config.json"            # LLM under text_config
QWEN3_PATH = "/mnt/fastmodels/Qwen3-30B-A3B-GPTQ-Int4/config.json"
DS_V3_LOCAL = "/tmp/ds_v3_config.json"
DS_V3_URL = "https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json"


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _try_load_ds_v3():
    """DeepSeek-V3 is not on disk; try a cached copy, then a public fetch (tiny,
    weightless). Returns (config_dict_or_None, source_str)."""
    if os.path.exists(DS_V3_LOCAL):
        try:
            return _load_json(DS_V3_LOCAL), f"real config.json ({DS_V3_LOCAL})"
        except Exception:  # noqa: BLE001
            pass
    try:
        req = urllib.request.Request(DS_V3_URL, headers={"User-Agent": "mmel-test"})
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        cfg = json.loads(data)
        with open(DS_V3_LOCAL, "wb") as f:
            f.write(data)
        return cfg, f"real config.json (fetched {DS_V3_URL})"
    except Exception:  # noqa: BLE001
        return None, "DESIGN TABLE (config unreachable)"


# --------------------------------------------------------------------------------
# The design-table EXPECTATIONS (DESIGN.md §1.L5). Per family: the exact field
# values the adapter must resolve to. Where a real on-disk checkpoint legitimately
# differs from the table (a different served quant, or a smaller sibling model),
# the difference is recorded in `notes` and asserted against the REAL config value
# instead — and the discrepancy is printed.
# --------------------------------------------------------------------------------
EXPECT = {
    "GLM-5.2": dict(
        family=ec.FAMILY_GLM_MOE_DSA, attn_mode=ec.ATTN_MLA_LATENT,
        num_q_heads=64, num_kv_heads=64,
        q_lora_rank=2048, kv_lora_rank=512, qk_nope_head_dim=192,
        qk_rope_head_dim=64, v_head_dim=256, head_dim=None,
        rope_theta=8_000_000.0, rope_interleave=True,
        n_routed_experts=256, top_k=8, n_shared=1, expert_inter_dim=2048,
        scoring=ec.SCORING_SIGMOID, topk_method="noaux_tc",
        n_group=1, topk_group=1, routed_scaling=2.5,
        num_hidden_layers=78, hidden_size=6144, rms_norm_eps=1e-5,
        has_mtp=True, num_nextn_predict_layers=1, has_dsa=True,
        expert_quant="int4",
        dsa_index_n_heads=32, dsa_index_head_dim=128, dsa_index_topk=2048,
    ),
    "DeepSeek-V3": dict(
        family=ec.FAMILY_DEEPSEEK_V3, attn_mode=ec.ATTN_MLA_LATENT,
        num_q_heads=128, num_kv_heads=128,
        q_lora_rank=1536, kv_lora_rank=512, qk_nope_head_dim=128,
        qk_rope_head_dim=64, v_head_dim=128, head_dim=None,
        rope_theta=10_000.0, rope_interleave=True,
        n_routed_experts=256, top_k=8, n_shared=1, expert_inter_dim=2048,
        scoring=ec.SCORING_SIGMOID, topk_method="noaux_tc",
        n_group=8, topk_group=4, routed_scaling=2.5,
        num_hidden_layers=61, hidden_size=7168, rms_norm_eps=1e-6,
        has_mtp=True, num_nextn_predict_layers=1, has_dsa=False,
        expert_quant="fp8",
    ),
    "Kimi-K2.7": dict(
        family=ec.FAMILY_KIMI, attn_mode=ec.ATTN_MLA_LATENT,
        num_q_heads=64, num_kv_heads=64,
        q_lora_rank=1536, kv_lora_rank=512, qk_nope_head_dim=128,
        qk_rope_head_dim=64, v_head_dim=128, head_dim=None,
        rope_theta=50_000.0, rope_interleave=True,
        n_routed_experts=384, top_k=8, n_shared=1, expert_inter_dim=2048,
        scoring=ec.SCORING_SIGMOID, topk_method="noaux_tc",
        n_group=1, topk_group=1, routed_scaling=2.827,
        num_hidden_layers=61, hidden_size=7168, rms_norm_eps=1e-5,
        has_mtp=False, num_nextn_predict_layers=0, has_dsa=False,
        # TABLE says "fp8 (upstream)"; the on-disk Kimi-K2.7-Code checkpoint is
        # compressed-tensors int4 (group_size 32). Assert the REAL value.
        expert_quant="int4",
        _notes="served quant: table=fp8(upstream); on-disk checkpoint=int4 CT gs32",
    ),
    "Qwen3-MoE": dict(
        family=ec.FAMILY_QWEN3_MOE, attn_mode=ec.ATTN_GQA,
        # The table references the 235B (q=64, L=94, einter=1536, experts=128).
        # The on-disk checkpoint is the 30B-A3B sibling (q=32, L=48, einter=768);
        # the ARCH-LEVEL fields below match the table, the size fields are the 30B's.
        num_kv_heads=4, head_dim=128, q_lora_rank=None, kv_lora_rank=None,
        rope_theta=1_000_000.0, rope_interleave=False,
        top_k=8, n_shared=0,
        scoring=ec.SCORING_SOFTMAX, topk_method=None,
        n_group=1, topk_group=1, routed_scaling=1.0,
        has_mtp=False, num_nextn_predict_layers=0, has_dsa=False,
        expert_quant="int4",
        # size fields are the 30B's (table-only for 235B): asserted vs real config.
        num_q_heads=32, num_hidden_layers=48, hidden_size=2048,
        n_routed_experts=128, expert_inter_dim=768, rms_norm_eps=1e-6,
        q_k_per_head_norm=True,
        _notes=("size: table=235B(q64/L94/einter1536); on-disk=30B-A3B "
                "(q32/L48/einter768) — arch fields match, size is the 30B's"),
    ),
}


# --------------------------------------------------------------------------------
# Independent STOCK per-layer dense/MoE oracle (NOT using ExecConfig at all).
# --------------------------------------------------------------------------------
def stock_layer_is_dense(family, raw_llm_cfg, layer_id):
    """Re-derive the stock per-layer DENSE decision straight from the raw config,
    matching the in-tree modeling code for each family."""
    if family == ec.FAMILY_QWEN3_MOE:
        # qwen3_moe.py Qwen3MoeDecoderLayer: MoE iff
        #   (layer_idx not in mlp_only_layers) and (layer_idx+1)%decoder_sparse_step==0
        step = int(raw_llm_cfg["decoder_sparse_step"])
        mlp_only = set(raw_llm_cfg.get("mlp_only_layers") or [])
        is_moe = (layer_id not in mlp_only) and ((layer_id + 1) % step == 0)
        return not is_moe
    # MLA family (DeepSeek/Kimi/GLM): deepseek_v2.py uses
    #   layer_idx >= first_k_dense_replace -> MoE  (so dense iff idx < first_k).
    # GLM-5.2 ALSO ships an explicit mlp_layer_types; if present, use it as the
    # *independent* oracle (it is what the model was built with).
    mlt = raw_llm_cfg.get("mlp_layer_types")
    if mlt is not None:
        return str(mlt[layer_id]).strip().lower() == "dense"
    first_k = int(raw_llm_cfg["first_k_dense_replace"])
    return layer_id < first_k


# --------------------------------------------------------------------------------
# Field comparison
# --------------------------------------------------------------------------------
# Map EXPECT keys -> how to read the value off the built ExecConfig.
def _actual(cfg, key):
    if key.startswith("dsa_"):
        sub = key[len("dsa_"):]
        return getattr(cfg.dsa, sub)
    if key == "expert_quant":
        return cfg.quant.expert_quant
    return getattr(cfg, key)


def _eq(a, b):
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        return abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(b)))
    return a == b


def check_family(name, raw_cfg, source):
    """Returns (ok, list_of_failures, list_of_layer_failures)."""
    exp = EXPECT[name]
    # unwrap Kimi text_config for the layer oracle / from_hf both handle it, but the
    # raw layer oracle needs the LLM-level dict.
    raw_llm = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg, dict) else raw_cfg

    cfg = ec.ExecConfig.from_hf(raw_cfg)

    failures = []
    for key, want in exp.items():
        if key.startswith("_"):
            continue
        try:
            got = _actual(cfg, key)
        except Exception as e:  # noqa: BLE001
            failures.append(f"{key}: ERROR reading actual ({e})")
            continue
        if not _eq(got, want):
            failures.append(f"{key}: got {got!r} != expected {want!r}")

    # layer_is_dense oracle across ALL layers
    layer_failures = []
    for i in range(cfg.num_hidden_layers):
        want = stock_layer_is_dense(cfg.family, raw_llm, i)
        got = cfg.layer_is_dense(i)
        if got != want:
            layer_failures.append((i, got, want))

    return (not failures and not layer_failures), failures, layer_failures


def main():
    # --- assemble the four families' configs --------------------------------
    families = []  # (name, raw_cfg, source)

    families.append(("GLM-5.2", _load_json(GLM_PATH), f"real config.json ({GLM_PATH})"))

    ds_cfg, ds_src = _try_load_ds_v3()
    if ds_cfg is not None:
        families.append(("DeepSeek-V3", ds_cfg, ds_src))
    else:
        families.append(("DeepSeek-V3", None, ds_src))

    if os.path.exists(KIMI_PATH):
        families.append(("Kimi-K2.7", _load_json(KIMI_PATH),
                         f"real config.json ({KIMI_PATH})"))
    else:
        families.append(("Kimi-K2.7", None, "DESIGN TABLE (config unreachable)"))

    if os.path.exists(QWEN3_PATH):
        families.append(("Qwen3-MoE", _load_json(QWEN3_PATH),
                         f"real config.json ({QWEN3_PATH}, 30B-A3B sibling)"))
    else:
        families.append(("Qwen3-MoE", None, "DESIGN TABLE (config unreachable)"))

    print("=" * 78)
    print("L5 ExecConfig adapter — GATE (card-free)")
    print("=" * 78)

    all_ok = True
    real_cfg_families, table_only_families = [], []

    for name, raw_cfg, source in families:
        note = EXPECT[name].get("_notes")
        if raw_cfg is None:
            # Config genuinely unreachable -> we cannot run from_hf; report table-only.
            table_only_families.append(name)
            all_ok = False
            print(f"\n[{name}]  source: {source}")
            print(f"  FAIL (SKIPPED): no config.json available; "
                  f"cannot exercise from_hf. Design-table values are the spec but "
                  f"were not validated against a real config.")
            continue

        if "real config.json" in source:
            real_cfg_families.append(name)
        else:
            table_only_families.append(name)

        try:
            ok, field_fails, layer_fails = check_family(name, raw_cfg, source)
        except Exception:  # noqa: BLE001
            all_ok = False
            print(f"\n[{name}]  source: {source}")
            print("  FAIL: exception while building/checking:")
            traceback.print_exc()
            continue

        status = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"\n[{name}]  source: {source}  ->  {status}")
        if note:
            print(f"  note: {note}")
        if field_fails:
            print(f"  field mismatches ({len(field_fails)}):")
            for f in field_fails:
                print(f"    - {f}")
        if layer_fails:
            print(f"  layer_is_dense mismatches ({len(layer_fails)}):")
            for (i, got, want) in layer_fails[:20]:
                print(f"    - layer {i}: got dense={got} != stock dense={want}")
        if ok:
            cfg = ec.ExecConfig.from_hf(raw_cfg)
            print(f"  all {len([k for k in EXPECT[name] if not k.startswith('_')])} "
                  f"table fields resolved; layer_is_dense matches stock for all "
                  f"{cfg.num_hidden_layers} layers; dense band = {cfg.dense_layers()}")

    print("\n" + "=" * 78)
    print(f"REAL config.json families : {real_cfg_families}")
    print(f"TABLE-ONLY families       : {table_only_families}")
    print("=" * 78)
    print("OVERALL:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
