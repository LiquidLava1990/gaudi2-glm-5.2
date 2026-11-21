import ctypes, sys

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
    ("synTensorRetrieveIds", ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32]),
]:
    f = getattr(lib, fn, None)
    if f is not None:
        f.restype = rt; f.argtypes = at

print("init:", lib.synInitialize())
rec = ctypes.c_void_p(0)
path = b"$HOME/AI/mmel/tp8_islands/cap_mla_b32/island.recipe"
print("deserialize:", lib.synRecipeDeSerialize(ctypes.byref(rec), path), "handle=", rec.value)
num = ctypes.c_uint32(0)
print("amount:", lib.synTensorRetrieveLaunchAmount(rec, ctypes.byref(num)), "num=", num.value)
N = num.value
arr = (LTI * N)()
# query by RAW recipe IDs 0..N-1 to get each tensor's REAL name (the capture's manifest
# names may NOT match the recipe's actual launch-tensor names — that's the bind bug).
for i in range(N):
    arr[i].tensorId = i
st = lib.synTensorRetrieveLaunchInfoById(rec, N, arr)
print("retrieve(byid 0..N-1):", st)
print("=== SECTION MAP (name: section / offset / isInput) ===")
secs = {}
for i in range(N):
    nm = arr[i].tensorName.decode("ascii", "replace").rstrip("\x00")
    s = arr[i].tensorSectionId
    secs.setdefault(s, []).append(nm)
    _d = arr[i].tensorDims
    _sh = list(arr[i].tensorMaxSize[:_d])
    _nel = 1
    for _x in _sh:
        _nel *= _x
    _esz = {0: 4, 2: 2, 4: 1}.get(arr[i].tensorDataType, 2)  # rough: fp32/bf16/u8
    print(f"  recipe-name={nm!r}\tsection={s}\tshape={_sh}\tnel={_nel}\tdtype={arr[i].tensorDataType}\tisInput={arr[i].isInput}")
print("=== GROUPED SECTIONS (sectionId -> tensors; >1 tensor = the bug) ===")
for s, names in sorted(secs.items()):
    flag = "  <<< MULTIPLE (grouped!)" if len(names) > 1 else ""
    print(f"  section {s}: {names}{flag}")
