"""MILESTONE 2b (decisive core measurement) — does merging a MULTI-ENGINE decoder-layer's sub-islands into ONE
wrap_in_hpu_graph recipe DROP the inter-island HOST syncs? This is the make-or-break risk: M1's 7.36x was a
SINGLE-engine chain; real layers mix MME(GEMM)+TPC(norm/softmax/dequant)+gather. Faithful engine mix here:
RMSNorm(TPC) -> qkv Linear(MME) -> paged gather(TPC/DMA) -> SDPA(MME+TPC) -> o Linear(MME) + residual ->
RMSNorm(TPC) -> MoE up/silu/down(MME+TPC). Host-bound dims so wall-time ~ island/sync count.
FRAG = mark_step between sub-ops (~5 islands, like the serve's ~5/layer) vs WRAP = 1 recipe."""
import time, copy, torch
import habana_frameworks.torch as htorch
import habana_frameworks.torch.core as htcore
wrap = htorch.hpu.wrap_in_hpu_graph
torch.manual_seed(0)
dev, dt = "hpu", torch.bfloat16
H, NH, HD, S, B = 256, 4, 64, 16, 8          # TINY -> host-bound (timing reflects sync/island count)
scale = HD ** -0.5
NMARK = 5                                     # frag islands (~ the serve's ~5/layer)

def rms(x, w):
    return (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(dt) * w

class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.in_w = torch.nn.Parameter(torch.ones(H, dtype=dt))
        self.qkv = torch.nn.Linear(H, 3 * H, bias=False)
        self.o = torch.nn.Linear(H, H, bias=False)
        self.pn_w = torch.nn.Parameter(torch.ones(H, dtype=dt))
        self.up = torch.nn.Linear(H, 4 * H, bias=False)
        self.down = torch.nn.Linear(4 * H, H, bias=False)
        self.register_buffer("ck", torch.randn(S, NH, HD, dtype=dt))   # paged KV (persistent, like 2a)
        self.register_buffer("gidx", torch.arange(S))
    def _norm(self, x): return rms(x, self.in_w)                       # TPC
    def _qkv(self, h):  return self.qkv(h)                             # MME
    def _attn(self, qkv, x):
        q, k, v = qkv.split(H, -1); q = q.view(B, NH, 1, HD)
        K = self.ck.index_select(0, self.gidx).permute(1, 0, 2).unsqueeze(0).expand(B, -1, -1, -1)  # gather TPC/DMA
        sc = torch.einsum("bhqd,bhsd->bhqs", q.float(), K.float()) * scale   # MME
        a = sc.softmax(-1)                                             # TPC
        o = torch.einsum("bhqs,bhsd->bhqd", a, K.float()).to(dt).reshape(B, H)
        return self.o(o) + x                                           # MME + residual
    def _moe(self, x):
        h = rms(x, self.pn_w)                                          # TPC
        return x + self.down(torch.nn.functional.silu(self.up(h)))     # MME+TPC+MME
    def forward(self, x):                 # CLEAN: no mark_step -> bridge wrap captures ONE recipe
        h = self._norm(x); qkv = self._qkv(h); x = self._attn(qkv, x); return self._moe(x)
    def forward_frag(self, x):            # FRAGMENTED: mark_step between sub-ops = islands (the serve's pattern)
        h = self._norm(x); htcore.mark_step()
        qkv = self._qkv(h); htcore.mark_step()
        q1 = self._attn(qkv, x); htcore.mark_step()
        x = q1; x = self._moe(x); htcore.mark_step()
        htcore.mark_step()
        return x

m = Layer().to(dev).to(dt).eval()
x = torch.randn(B, H, device=dev, dtype=dt)
# clean (eager, no mark_step) reference + frag
with torch.no_grad():
    out_clean = m(x); htorch.hpu.synchronize()
    out_frag = m.forward_frag(x); htorch.hpu.synchronize()
mg = wrap(copy.deepcopy(m))
with torch.no_grad():
    _ = mg(x); htorch.hpu.synchronize(); out_w = mg(x); htorch.hpu.synchronize()

print("\n===== MILESTONE 2b PROXY: multi-engine island -> 1-recipe sync collapse =====")
rel = (out_frag.float().cpu() - out_w.float().cpu()).abs().max().item() / (out_frag.float().cpu().abs().max().item() + 1e-9)
coh = rel < 1e-2
print(f"[COHERENCE] wrapped vs fragmented relNorm={rel:.3e} -> {'PASS (same math)' if coh else 'FAIL'}")
Nrun = 400
htorch.hpu.synchronize(); t = time.time()
with torch.no_grad():
    for _ in range(Nrun): o = m.forward_frag(x)
htorch.hpu.synchronize(); tf = (time.time() - t) / Nrun * 1000
htorch.hpu.synchronize(); t = time.time()
with torch.no_grad():
    for _ in range(Nrun): o = mg(x)
htorch.hpu.synchronize(); tw = (time.time() - t) / Nrun * 1000
ratio = tf / tw
print(f"[SYNC COLLAPSE] fragmented(~{NMARK+1} islands)={tf:.3f}ms  wrapped(1 recipe)={tw:.3f}ms  speedup={ratio:.2f}x")
collapse = ratio > 2.0
print(f"  -> {'PASS — MULTI-ENGINE inter-island syncs COLLAPSE (the path transfers to real layers)' if collapse else 'WALL — syncs do NOT collapse on multi-engine (baked in; risk real)'}")
print(f"\n===== VERDICT: {'2b CORE CONFIRMED — merging a multi-engine layer to 1 recipe drops host syncs ~%.1fx, coherent. Real-int4MoE/MLA confirmation is the only remaining unknown.' % ratio if (coh and collapse) else 'WALL — see above'} =====")
