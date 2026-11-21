import ctypes, sys, os, re

lib = ctypes.CDLL("/usr/lib/habanalabs/libSynapse.so")

class LTI(ctypes.Structure):
    _fields_ = [
        ("tensorName", ctypes.c_char * 1024),
        ("tensorId", ctypes.c_uint64),
        ("tensorType", ctypes.c_int),
        ("tensorDataType", ctypes.c_int),
        ("tensorDims", ctypes.c_uint32),
        ("tensorMaxSize", ctypes.c_uint64 * 25),
        ("tensorMinSize", ctypes.c_uint64 * 25),
        ("tensorPermutation", ctypes.c_uint8 * 25),
        ("tensorSectionId", ctypes.c_uint32),
        ("tensorOffsetInSection", ctypes.c_uint64),
        ("isInput", ctypes.c_uint8),
        ("reserved", ctypes.c_uint32 * 10),
    ]

for fn, rt, at in [
    ("synInitialize", ctypes.c_int, []),
    ("synRecipeDeSerialize", ctypes.c_int, [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]),
    ("synTensorRetrieveLaunchAmount", ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]),
    ("synTensorRetrieveLaunchInfoById", ctypes.c_int, [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(LTI)]),
]:
    f = getattr(lib, fn, None)
    if f is not None:
        f.restype = rt; f.argtypes = at

# dtype byte-size guess (0=fp32,2=bf16,4=u8) — matches probe_sections.py
ESZ = {0: 4, 2: 2, 4: 1, 1: 2, 3: 1}

def parse_manifest(path):
    """Return list of (name, nbytes, role) data rows (skip '#' comment lines)."""
    rows = []
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = re.split(r"\s+", ln)
            if len(parts) >= 3:
                rows.append((parts[0], int(parts[1]), parts[2]))
    return rows

def probe(recipe_path, manifest_path, label):
    print("\n" + "=" * 78)
    print(f"ISLAND: {label}")
    print(f"  recipe={recipe_path}")
    print("=" * 78)
    rec = ctypes.c_void_p(0)
    st = lib.synRecipeDeSerialize(ctypes.byref(rec), recipe_path.encode())
    if st != 0 or not rec.value:
        print(f"  >>> deserialize FAILED status={st} handle={rec.value}")
        return None
    num = ctypes.c_uint32(0)
    st = lib.synTensorRetrieveLaunchAmount(rec, ctypes.byref(num))
    N = num.value
    print(f"  launch-tensor amount status={st}  N={N}")
    arr = (LTI * N)()
    for i in range(N):
        arr[i].tensorId = i
    st = lib.synTensorRetrieveLaunchInfoById(rec, N, arr)
    print(f"  retrieve(byid 0..N-1) status={st}")

    # ---- manifest ----
    man = parse_manifest(manifest_path)
    man_out = [(nm, nb) for nm, nb, role in man if role == "OUT"]
    man_in = [(nm, nb) for nm, nb, role in man if role != "OUT"]
    man_out_name = man_out[0][0] if man_out else None
    man_out_nb = man_out[0][1] if man_out else None
    print(f"  MANIFEST: ins={man_in}  OUT name={man_out_name!r} nbytes={man_out_nb}")

    # ---- dump every recipe tensor ----
    print("  --- RECIPE LAUNCH TENSORS (real names) ---")
    recipe_names = []
    outputs = []   # (real_name, nbytes, section, shape, dtype)
    for i in range(N):
        nm = arr[i].tensorName.decode("ascii", "replace").rstrip("\x00")
        d = arr[i].tensorDims
        sh = list(arr[i].tensorMaxSize[:d])
        nel = 1
        for x in sh:
            nel *= x
        dt = arr[i].tensorDataType
        nb = nel * ESZ.get(dt, 2)
        sec = arr[i].tensorSectionId
        isin = arr[i].isInput
        recipe_names.append(nm)
        tag = "IN " if isin else "OUT"
        print(f"    real-name={nm!r:>6}  isInput={isin} [{tag}]  section={sec:<4} "
              f"shape={sh} nel={nel} dtype={dt} ~nbytes={nb}")
        if not isin:
            outputs.append((nm, nb, sec, sh, dt))

    # ---- identify THE output (isInput=0). If several, prefer the one whose
    #      size matches the manifest OUT nbytes (the rest are scratch). ----
    print("  --- OUTPUT ANALYSIS ---")
    print(f"    recipe real names (in id order)      : {recipe_names}")
    print(f"    recipe isInput=0 tensors             : {[o[0] for o in outputs]}")
    real_out_name = None
    if outputs:
        match = [o for o in outputs if man_out_nb is not None and o[1] == man_out_nb]
        chosen = match[0] if match else outputs[0]
        real_out_name = chosen[0]
        note = "(size-matched to manifest OUT)" if match else "(only/first isInput=0)"
        print(f"    REAL OUTPUT tensor name              : {real_out_name!r} "
              f"nbytes~{chosen[1]} {note}")
    else:
        print("    >>> NO isInput=0 tensor found in recipe!")

    # ---- the COMPARISON the chain depends on ----
    print("  --- MISMATCH CHECK (chain binds OUT under manifest name) ---")
    print(f"    manifest OUT name (chain binds this) : {man_out_name!r}")
    print(f"    recipe   OUT name (recipe expects)   : {real_out_name!r}")
    mismatch = (real_out_name is not None and man_out_name is not None
                and real_out_name != man_out_name)
    if mismatch:
        print(f"    >>> !!! MISMATCH !!!  chain binds OUT to {man_out_name!r} but the "
              f"recipe's real OUT is {real_out_name!r} -> recipe OUT UNBOUND (-> workspace), "
              f"out_tensor reads ZERO. FIX: remap out {man_out_name!r} -> {real_out_name!r}.")
    elif real_out_name is not None and man_out_name is not None:
        print(f"    OK: names match ({man_out_name!r}) -> OUT correctly bound.")

    # ---- also check the INPUT names for renumber gaps ----
    man_in_names = [nm for nm, nb in man_in]
    recipe_in_names = [recipe_names[i] for i in range(N) if arr[i].isInput]
    in_mismatch = sorted(man_in_names) != sorted(recipe_in_names)
    print(f"    manifest IN names={man_in_names}  recipe IN names={recipe_in_names}"
          f"  {'<<< IN MISMATCH' if in_mismatch else '(in names match)'}")

    return {
        "label": label, "N": N, "recipe_names": recipe_names,
        "man_out_name": man_out_name, "real_out_name": real_out_name,
        "mismatch": mismatch, "in_mismatch": in_mismatch,
    }

print("init:", lib.synInitialize())

BASE = "$HOME/AI/mmel/tp8_islands"
ISLANDS = [
    ("input_layernorm (norm)",        "cap_norm_m32"),
    ("fused_qkv_a_proj (qkva)",       "cap_qkva_m32"),
    ("q_a_layernorm (qanorm)",        "cap_qanorm_m32"),
    ("kv_a_layernorm (kvanorm)",      "cap_kvanorm_m32"),
    ("q_b_proj (qproj)",              "cap_qproj_m32"),
    ("o_proj (oproj)",                "cap_oproj_m32"),
    ("mla (POSITIVE CONTROL=known-bad)", "cap_mla_b32"),
]

results = []
for label, d in ISLANDS:
    rp = os.path.join(BASE, d, "island.recipe")
    mp = os.path.join(BASE, d, "manifest.txt")
    if not os.path.isfile(rp):
        print(f"\n[SKIP] {label}: no recipe at {rp}")
        continue
    if not os.path.isfile(mp):
        print(f"\n[SKIP] {label}: no manifest at {mp}")
        continue
    r = probe(rp, mp, label)
    if r:
        results.append(r)

print("\n\n" + "#" * 78)
print("# SUMMARY: recipe-real-OUT-name  vs  manifest-OUT-name")
print("#" * 78)
print(f"{'island':<30} {'N':>3} {'man_out':>8} {'real_out':>9} {'MISMATCH':>9} {'in_mismatch':>12}")
for r in results:
    print(f"{r['label']:<30} {r['N']:>3} {str(r['man_out_name']):>8} "
          f"{str(r['real_out_name']):>9} {str(r['mismatch']):>9} {str(r['in_mismatch']):>12}")
nbad = sum(1 for r in results if r["mismatch"])
print(f"\n# {nbad}/{len(results)} islands have an OUTPUT-name MISMATCH (the binding bug).")
