#!/usr/bin/env python3
# ==================================================================================================
# multi_cand_proposer_selftest.py -- CARD-FREE test of the MULTI-CANDIDATE proposer drafting logic
# (HpuEagleProposer._continue_multi_cand_chains): top-k branch at depth-1 + k greedy chains -> [batch,k,d].
#
# The real method calls self.model (the GLM MTP head, MLA+MoE, on-device) + self.prepare_attn_metadata
# (HPU buffers). Off-card we drive a STUB proposer with a deterministic mock model so we can assert the
# pure control flow: (1) depth-1 drafts == the head's top-k; (2) each chain continues GREEDILY (argmax)
# from its own fed-back token; (3) the output shape/layout is [batch, k, d] with chain c at [:, c, :];
# (4) d==1 short-circuits to the top-k with no continuation; (5) k==1 reduces to the single argmax chain.
#
# Run: $HOME/.venvs/m3calib/bin/python3 multi_cand_proposer_selftest.py   (CPU torch, no Gaudi)
# ==================================================================================================
from __future__ import annotations
import os
import sys
import types
import torch

SPEC_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "_src", "vllm_gaudi", "v1", "spec_decode")


def _load_proposer_class_with_k(k: int, depth: int = 3):
    """Import HpuEagleProposer with HPU_MULTI_CAND=k, stubbing the heavy vllm_gaudi/vllm deps so the
    module imports on a CPU box. We only exercise _continue_multi_cand_chains, which needs none of them."""
    os.environ["HPU_MULTI_CAND"] = str(k)
    os.environ["HPU_MULTI_CAND_DEPTH"] = str(depth)
    # stub the imports hpu_eagle.py does at module top (not used by _continue_multi_cand_chains)
    for name in ["vllm_gaudi", "vllm_gaudi.utils", "vllm_gaudi.v1", "vllm_gaudi.v1.attention",
                 "vllm_gaudi.v1.attention.backends", "vllm_gaudi.v1.attention.backends.hpu_attn",
                 "vllm", "vllm.logger", "vllm.model_executor", "vllm.model_executor.models",
                 "vllm.model_executor.models.llama_eagle3", "vllm.v1", "vllm.v1.spec_decode",
                 "vllm.v1.spec_decode.eagle", "vllm.v1.spec_decode.metadata"]:
        sys.modules.setdefault(name, types.ModuleType(name))
    import logging
    sys.modules["vllm.logger"].init_logger = lambda n: logging.getLogger(n)
    sys.modules["vllm_gaudi.utils"].async_h2d_copy = lambda x, device=None: x
    sys.modules["vllm_gaudi.v1.attention.backends.hpu_attn"].HPUAttentionMetadataV1 = object
    sys.modules["vllm.model_executor.models.llama_eagle3"].Eagle3LlamaForCausalLM = object
    sys.modules["vllm.v1.spec_decode.eagle"].EagleProposer = object
    sys.modules["vllm.v1.spec_decode.metadata"].SpecDecodeMetadata = object
    sys.path.insert(0, SPEC_DIR)
    # fresh import honoring the new env
    for m in list(sys.modules):
        if m == "hpu_eagle":
            del sys.modules[m]
    import importlib
    he = importlib.import_module("hpu_eagle")
    importlib.reload(he)
    return he.HpuEagleProposer


class MockMTPModel:
    """Deterministic mock of the GLM MTP head. compute_logits(hs) returns a one-hot-ish logit whose argmax
    is a deterministic function of the INPUT TOKEN, so each chain's greedy continuation is predictable:
        next_token(t) = (t * 7 + 3) % VOCAB
    forward() just returns hidden_states unchanged (the running state is irrelevant to the mock's argmax,
    which keys off the fed-back token, captured via a side-channel)."""
    VOCAB = 100

    def __init__(self):
        self._last_input_tokens = None  # [N] the tokens fed to the most recent forward

    @staticmethod
    def _next(t):
        return (t * 7 + 3) % MockMTPModel.VOCAB

    def __call__(self, input_ids=None, positions=None, hidden_states=None, inputs_embeds=None,
                 attn_metadata=None):
        # capture the fed-back tokens so compute_logits can produce a token-dependent argmax
        self._last_input_tokens = input_ids.view(-1).clone()
        # mtp method -> returns a single tensor (hidden states), shape [N,1,H]
        return hidden_states

    def compute_logits(self, last_hidden_states):
        n = last_hidden_states.shape[0]
        logits = torch.full((n, self.VOCAB), -1e4)
        nxt = self._next(self._last_input_tokens.to(torch.int64))[:n]
        logits[torch.arange(n), nxt] = 1.0
        return logits


def _make_stub_proposer(ProposerCls, k, d):
    p = ProposerCls.__new__(ProposerCls)        # bypass heavy __init__
    p.method = "mtp"
    p.num_speculative_tokens = k * d            # config contract: flattened draft count = k*depth
    p.max_model_len = 4096
    p.device = torch.device("cpu")
    p.model = MockMTPModel()
    # _prepare_attn_metadata_multi_cand is replaced with a no-op (returns a dummy) -- the mock model
    # ignores attn_metadata, and we are testing the BRANCH/CHAIN control flow, not the KV buffers (the KV
    # layout is asserted separately in multi_cand_kv_selftest.py).
    p._prepare_attn_metadata_multi_cand = lambda *a, **kw: None
    return p


def test_topk_branch_and_chains():
    k, d = 4, 3
    ProposerCls = _load_proposer_class_with_k(k, d)
    p = _make_stub_proposer(ProposerCls, k, d)
    V = MockMTPModel.VOCAB
    batch = 2

    # first-position logits: craft so request 0's top-k = [11,12,13,14] and request 1's = [20,21,22,23]
    first_logits = torch.full((batch, V), -1e4)
    # request 0: descending logits at tokens 11..14 (top-1=11)
    for rank, tok in enumerate([11, 12, 13, 14]):
        first_logits[0, tok] = 10.0 - rank
    for rank, tok in enumerate([20, 21, 22, 23]):
        first_logits[1, tok] = 10.0 - rank

    hidden = torch.randn(batch, 8)
    positions = torch.tensor([100, 200])  # ctx per request

    chains = p._continue_multi_cand_chains(first_logits, hidden, positions, None, None, batch)
    assert chains.shape == (batch, k, d), f"shape {chains.shape} != {(batch, k, d)}"

    # depth-0 column == the head top-k (ordered by logit)
    assert chains[0, :, 0].tolist() == [11, 12, 13, 14], f"req0 top-k {chains[0,:,0].tolist()}"
    assert chains[1, :, 0].tolist() == [20, 21, 22, 23], f"req1 top-k {chains[1,:,0].tolist()}"

    # each chain continues greedily: token at depth j+1 == _next(token at depth j)
    nx = MockMTPModel._next
    for r in range(batch):
        for c in range(k):
            t0 = chains[r, c, 0].item()
            assert chains[r, c, 1].item() == nx(t0), f"req{r} chain{c} depth1 {chains[r,c,1]} != next({t0})"
            assert chains[r, c, 2].item() == nx(nx(t0)), f"req{r} chain{c} depth2 wrong"
    print("  topk-branch + per-chain greedy continuation + [batch,k,d] layout OK")


def test_depth1_shortcircuit():
    k, d = 5, 1
    ProposerCls = _load_proposer_class_with_k(k, d)
    p = _make_stub_proposer(ProposerCls, k, d)
    V = MockMTPModel.VOCAB
    first_logits = torch.full((1, V), -1e4)
    for rank, tok in enumerate([30, 31, 32, 33, 34]):
        first_logits[0, tok] = 10.0 - rank
    chains = p._continue_multi_cand_chains(first_logits, torch.randn(1, 8), torch.tensor([50]), None, None, 1)
    assert chains.shape == (1, k, 1), f"d==1 shape {chains.shape}"
    assert chains[0, :, 0].tolist() == [30, 31, 32, 33, 34], f"d==1 top-k {chains[0,:,0].tolist()}"
    print("  d==1 short-circuit (top-k are the depth-1 drafts, no continuation) OK")


def test_k1_equals_argmax():
    # with k=1 the top-k(1) is argmax -> chain[:,0,:] must equal the single argmax chain. We verify the
    # depth-0 token is the argmax of first_logits and the continuation is greedy.
    k, d = 1, 3
    ProposerCls = _load_proposer_class_with_k(k, d)
    p = _make_stub_proposer(ProposerCls, k, d)
    V = MockMTPModel.VOCAB
    first_logits = torch.full((1, V), -1e4)
    first_logits[0, 42] = 5.0   # argmax = 42
    chains = p._continue_multi_cand_chains(first_logits, torch.randn(1, 8), torch.tensor([10]), None, None, 1)
    nx = MockMTPModel._next
    assert chains.shape == (1, 1, 3)
    assert chains[0, 0, 0].item() == 42, f"k=1 depth0 {chains[0,0,0]} != argmax 42"
    assert chains[0, 0, 1].item() == nx(42) and chains[0, 0, 2].item() == nx(nx(42)), "k=1 greedy chain"
    print("  k==1 reduces to the single argmax greedy chain OK")


def main():
    print("== multi-candidate PROPOSER drafting self-test (card-free, mock MTP head) ==")
    test_topk_branch_and_chains()
    test_depth1_shortcircuit()
    test_k1_equals_argmax()
    print("ALL MULTI-CAND PROPOSER GATES PASS: top-k branch, per-chain greedy continuation, [batch,k,d] "
          "layout, d==1 short-circuit, k==1==argmax.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
