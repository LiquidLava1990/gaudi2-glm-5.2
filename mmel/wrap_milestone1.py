"""MILESTONE 1 — prove per-layer wrap_in_hpu_graph clears the 2 walls that killed the raw-synLaunch chain.
Contained on-card test on a real-dim decode-attention module (GLM hidden=6144). NOT the speedup; the unblocker.
Criteria: 1 CORRECT (==eager) | 2 TORCH-READABLE (nonzero, the synLaunch-reads-zero wall) |
3 PER-LAYER WEIGHTS (binds THIS instance's weights) | 4 SYNC/LAUNCH COLLAPSE (wrap < eager host launches)."""
import os, time, copy, torch
import habana_frameworks.torch as htorch
import habana_frameworks.torch.core as htcore

# resolve wrap_in_hpu_graph across API locations
wrap = None
for path in ("hpu.wrap_in_hpu_graph", "hpu.graphs.wrap_in_hpu_graph"):
    try:
        obj = htorch
        for p in path.split("."):
            obj = getattr(obj, p)
        wrap = obj; break
    except AttributeError:
        continue
assert wrap is not None, "wrap_in_hpu_graph not found"
print(f"wrap_in_hpu_graph resolved: {wrap}")

torch.manual_seed(0)
dev = torch.device("hpu"); dt = torch.bfloat16
H, NH, HD, B, S = 6144, 48, 128, 32, 512   # GLM hidden; B decode queries each attending to S cached + 1 new

class DecodeAttn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(H, 3 * H, bias=False)
        self.o = torch.nn.Linear(H, H, bias=False)
    def forward(self, x, kcache, vcache):
        qkv = self.qkv(x)
        q, k, v = qkv.split(H, dim=-1)
        q = q.view(B, NH, 1, HD)
        knew = k.view(B, NH, 1, HD); vnew = v.view(B, NH, 1, HD)
        K = torch.cat([kcache, knew], dim=2)          # [B,NH,S+1,HD] (fixed bucket)
        V = torch.cat([vcache, vnew], dim=2)
        attn = (q.float() @ K.float().transpose(-1, -2)) * (HD ** -0.5)
        attn = attn.softmax(-1)
        out = (attn @ V.float()).to(dt).view(B, H)
        return self.o(out)

m = DecodeAttn().to(dev).to(dt).eval()
x = torch.randn(B, H, device=dev, dtype=dt)
kc = torch.randn(B, NH, S, HD, device=dev, dtype=dt)
vc = torch.randn(B, NH, S, HD, device=dev, dtype=dt)

with torch.no_grad():
    out_e = m(x, kc, vc); htcore.mark_step(); htorch.hpu.synchronize()
out_e_cpu = out_e.float().cpu()

mg = wrap(copy.deepcopy(m))
with torch.no_grad():
    _ = mg(x, kc, vc); htorch.hpu.synchronize()       # warmup capture
    out_w = mg(x, kc, vc); htorch.hpu.synchronize()   # replay
out_w_cpu = out_w.float().cpu()

print("\n===== MILESTONE 1 CRITERIA =====")
# 1 CORRECT
md = (out_e_cpu - out_w_cpu).abs().max().item()
rn = md / (out_e_cpu.abs().max().item() + 1e-9)
c1 = rn < 1e-2
print(f"[1 CORRECT]        max|eager-wrap|={md:.3e}  relNorm={rn:.3e}  -> {'PASS' if c1 else 'FAIL'}")
# 2 TORCH-READABLE
ssum = out_w_cpu.abs().sum().item()
c2 = ssum > 1e-3
print(f"[2 TORCH-READABLE] wrap-out abs-sum={ssum:.3f}  -> {'PASS (torch reads real data)' if c2 else 'FAIL (reads ZERO — synLaunch wall)'}")
# 3 PER-LAYER WEIGHTS
mp = copy.deepcopy(m)
with torch.no_grad():
    mp.o.weight.mul_(1.5)
mgp = wrap(mp)
with torch.no_grad():
    _ = mgp(x, kc, vc); htorch.hpu.synchronize()
    out_p = mgp(x, kc, vc); htorch.hpu.synchronize()
chg = (out_p.float().cpu() - out_w_cpu).abs().max().item()
c3 = chg > 1e-2
print(f"[3 PER-LAYER WTS]  perturbed-weight output delta={chg:.3e}  -> {'PASS (binds its own weights)' if c3 else 'FAIL (ignores weights)'}")
# 4 SYNC/LAUNCH COLLAPSE (timing proxy: wrapped 1-graph-replay vs eager lazy-op+mark_step)
N = 200
htorch.hpu.synchronize(); t = time.time()
with torch.no_grad():
    for _ in range(N): o = m(x, kc, vc); htcore.mark_step()
htorch.hpu.synchronize(); te = (time.time() - t) / N * 1000
htorch.hpu.synchronize(); t = time.time()
with torch.no_grad():
    for _ in range(N): o = mg(x, kc, vc)
htorch.hpu.synchronize(); tw = (time.time() - t) / N * 1000
c4 = tw < te * 0.9
print(f"[4 SYNC COLLAPSE]  eager(lazy+mark_step)={te:.3f}ms/iter  wrapped(1 graph replay)={tw:.3f}ms/iter  speedup={te/tw:.2f}x  -> {'PASS (wrap collapses host launches)' if c4 else 'NO COLLAPSE'}")

# 4b HOST-BOUND ISOLATION: K tiny ops (trivial device compute) — isolates whether the wrap collapses HOST launches
K = 40
class ChainMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(256, 256, bias=False) for _ in range(K)])
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x
cm = ChainMLP().to(dev).to(dt).eval()
xs = torch.randn(1, 256, device=dev, dtype=dt)
cmg = wrap(copy.deepcopy(cm))
with torch.no_grad():
    _ = cmg(xs); htorch.hpu.synchronize(); _ = cmg(xs); htorch.hpu.synchronize()
Nb = 300
htorch.hpu.synchronize(); t = time.time()
with torch.no_grad():
    for _ in range(Nb): o = cm(xs); htcore.mark_step()
htorch.hpu.synchronize(); teb = (time.time() - t) / Nb * 1000
htorch.hpu.synchronize(); t = time.time()
with torch.no_grad():
    for _ in range(Nb): o = cmg(xs)
htorch.hpu.synchronize(); twb = (time.time() - t) / Nb * 1000
c4b = twb < teb * 0.7
print(f"[4b HOST-COLLAPSE] {K} tiny ops: eager(per-op launch+mark_step)={teb:.3f}ms  wrapped(1 graph)={twb:.3f}ms  speedup={teb/twb:.2f}x  -> {'PASS (wrap DOES collapse host launches)' if c4b else 'NO COLLAPSE (syncs baked into replay)'}")

walls_gone = c1 and c2 and c3
print("\n===== VERDICT =====")
print(f"WALLS #1/#2/#3 (correct + torch-readable + per-layer-weights): {'ALL PASS — the raw-synLaunch walls are GONE' if walls_gone else 'FAIL'}")
print(f"HOST-COLLAPSE MECHANISM (#4b): {'PASS — wrap reduces host launches' if c4b else 'FAIL — wrap does NOT reduce host launches (syncs baked in)'}")
print(f"  c1_correct={c1} c2_readable={c2} c3_weights={c3} c4_device_bound_flat={not c4} c4b_host_collapse={c4b}")
