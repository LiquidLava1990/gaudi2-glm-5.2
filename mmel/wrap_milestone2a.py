"""MILESTONE 2a — the CRUX: live paged-KV bind across decode steps under wrap_in_hpu_graph.
Prove a per-layer attention graph reads a RESIDENT GROWING paged kv_cache (persistent module state) across N
decode steps, coherent step-to-step, with ONE capture (no per-step re-capture). Real GLM hidden=6144, paged
layout + real block table, KV written in-place each step (like reshape_and_cache). If this holds, Milestone 2
is de-risked (only all-78-layer plumbing + measure remains)."""
import time, copy, torch
import habana_frameworks.torch as htorch
import habana_frameworks.torch.core as htcore
wrap = htorch.hpu.wrap_in_hpu_graph

torch.manual_seed(0)
dev = "hpu"; dt = torch.bfloat16
H, NH, HD = 6144, 48, 128
BS, NBLK, S_max = 16, 8, 64          # block_size, physical blocks, context bucket (= NLOG=4 logical blocks)
N = 20                                # decode steps -> crosses block boundaries at t=16,32,48
scale = HD ** -0.5
PHYS = [5, 2, 7, 0]                   # this sequence's physical blocks (paged, non-contiguous) for logical 0..3
btab = torch.tensor(PHYS, device=dev, dtype=torch.long)
ar = torch.arange(S_max, device=dev)
gather_idx = (btab[ar // BS] * BS + (ar % BS)).long()   # [S_max] phys flat index per logical position

def widx_for(t):  # physical flat index to WRITE logical position t
    return torch.tensor([PHYS[t // BS] * BS + (t % BS)], device=dev, dtype=torch.long)
def mask_for(t):  # valid 0..t, -inf elsewhere  [1,1,S_max]
    m = torch.full((1, 1, S_max), float("-inf"), device=dev); m[..., :t + 1] = 0.0; return m
def hid(t):       # deterministic per-step hidden (same for wrapped & eager)
    g = torch.Generator(device="cpu").manual_seed(100 + t)
    return torch.randn(1, H, generator=g).to(dev).to(dt)

class PagedAttn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(H, 3 * H, bias=False)
        self.o = torch.nn.Linear(H, H, bias=False)
        self.register_buffer("ck", torch.zeros(NBLK, BS, NH, HD, dtype=dt))  # PERSISTENT paged cache (module state)
        self.register_buffer("cv", torch.zeros(NBLK, BS, NH, HD, dtype=dt))
        self.register_buffer("gidx", gather_idx)
    def forward(self, hidden, widx, mask):
        qkv = self.qkv(hidden); q, k, v = qkv.split(H, dim=-1)
        q = q.view(1, NH, HD); knew = k.view(1, NH, HD); vnew = v.view(1, NH, HD)
        ckf = self.ck.view(NBLK * BS, NH, HD); cvf = self.cv.view(NBLK * BS, NH, HD)
        ckf.index_copy_(0, widx, knew)               # in-place WRITE new token K (reshape_and_cache)
        cvf.index_copy_(0, widx, vnew)               # ... V
        K = ckf.index_select(0, self.gidx)           # paged GATHER [S_max,NH,HD]
        V = cvf.index_select(0, self.gidx)
        scores = torch.einsum("qhd,shd->hqs", q.float(), K.float()) * scale  # [NH,1,S_max]
        scores = scores + mask
        attn = scores.softmax(-1)
        out = torch.einsum("hqs,shd->qhd", attn, V.float()).to(dt).reshape(1, H)
        return self.o(out)

# ---- WRAPPED run (single capture, N replays, growing persistent cache) ----
mw = PagedAttn().to(dev).to(dt).eval()
mg = wrap(mw)
w_outs, times = [], []
for t in range(N):
    htorch.hpu.synchronize(); s = time.time()
    with torch.no_grad():
        o = mg(hid(t), widx_for(t), mask_for(t))
    htorch.hpu.synchronize(); times.append((time.time() - s) * 1000)
    w_outs.append(o.float().cpu())

# ---- EAGER reference (same weights, fresh cache, same inputs) ----
me = PagedAttn().to(dev).to(dt).eval(); me.load_state_dict(mw.state_dict())
me.ck.zero_(); me.cv.zero_()
e_outs = []
for t in range(N):
    with torch.no_grad():
        o = me(hid(t), widx_for(t), mask_for(t)); htcore.mark_step()
    htorch.hpu.synchronize(); e_outs.append(o.float().cpu())

print("\n===== MILESTONE 2a: LIVE PAGED-KV BIND =====")
maxrel, first_bad = 0.0, -1
for t in range(N):
    d = (w_outs[t] - e_outs[t]).abs().max().item()
    rel = d / (e_outs[t].abs().max().item() + 1e-9)
    maxrel = max(maxrel, rel)
    if rel > 1e-2 and first_bad < 0: first_bad = t
coh = first_bad < 0
print(f"[COHERENCE/{N} steps] max relNorm={maxrel:.3e}  first_bad_step={first_bad}  -> {'PASS (wrapped reads grown paged-KV correct EVERY step)' if coh else f'FAIL (drifts at step {first_bad} — stale/paged-bind broke)'}")
grow = (w_outs[-1] - w_outs[0]).abs().max().item()
print(f"[KV GROWTH]        |out[{N-1}]-out[0]|={grow:.3e}  -> {'PASS (output evolves as KV grows; not frozen)' if grow > 1e-2 else 'FAIL (frozen — cache not growing)'}")
cap = times[0]; rep = sum(times[1:]) / (N - 1); repmax = max(times[1:])
single = (repmax < cap * 0.6) and (repmax < rep * 4)
print(f"[SINGLE-CAPTURE]   step0(capture)={cap:.2f}ms  replay avg={rep:.3f}ms max={repmax:.3f}ms  -> {'PASS (1 capture, N replays, NO per-step re-capture)' if single else 'FAIL (re-capture detected — host launches re-added)'}")
print(f"  per-step ms: {[round(x,2) for x in times]}")
allp = coh and (grow > 1e-2) and single
print(f"\n===== VERDICT: {'LIVE-KV BIND HOLDS — Milestone 2 DE-RISKED (only all-78-layer plumbing + measure remains)' if allp else 'WALL — see failing check above'} =====")
print(f"  coherent={coh} grows={grow>1e-2} single_capture={single}")
