#!/usr/bin/env python3
"""vllm-veltra end to end: tetnic-vllm (CPU) serving a Veltra .vlt through the plugin.

  VELTRA_VT_LIB=build/libveltra_vt.so python tests/test_vllm_veltra.py MODEL.vlt [MODEL2.vlt ...]

Per model:
 1. two prompts in one LLM.generate (two seats, interleaved steps): greedy tokens == a direct vt_step run with the same schedule
    (whole prompt as one chunk, then one token per step; Veltra's T>1 and T=1 logits are not bit-identical, so the reference
    uses vLLM's shapes, not veltra-gen's).
 2. prefix cache: a third prompt sharing the first 256 tokens of prompt 0 reports num_cached_tokens >= 256, and its tokens equal
    a direct run that reuses prompt 0's KV blocks for those positions.
"""
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from vllm_veltra._lib import VtEngine  # noqa: E402
from vllm_veltra import mkmodel  # noqa: E402

B = 128
STEPS = 16


def direct(vlt, runs, keep_logits=None, drop_before=None):
    """runs: list of (prompt, cached_from) where cached_from = (run index, n positions) reuses that run's blocks. Greedy tokens each."""
    e = VtEngine(vlt, int(os.environ.get("VT_TEST_THREADS", "4")), 4096)
    V = e.info["vocab"]
    NB = 64
    pool = torch.zeros(e.kv_bytes_per_block(B) * NB, dtype=torch.int8)
    e.bind_kv(pool.data_ptr(), pool.numel(), NB, B)
    hyb = bool(e.info.get("hybrid"))
    if hyb:
        e.set_state_slots(len(runs))
    nxt = [1]
    tables, outs = [], []

    def alloc():
        b = nxt[0]; nxt[0] += 1; return b

    def step(slot, toks, start, table):
        i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
        bt = i32(table)
        lg = torch.empty(1, V, dtype=torch.float32)
        nb = (start + len(toks) + B - 1) // B
        if keep_logits is not None:
            keep_logits.append(lg)
        e.step(i32([0, len(toks)]), i32(toks), i32([start]), bt, bt.numel(), i32([nb]), i32([slot]) if hyb else None, lg)
        return int(torch.argmax(lg[0]))

    for ri, (prompt, cached) in enumerate(runs):
        if drop_before == ri:
            e.drop_snapshots()
        need = (len(prompt) + STEPS + B) // B + 1
        if cached:
            src, n = cached
            assert not hyb or n % B == 0
            assert n % B == 0
            table = tables[src][:n // B] + [alloc() for _ in range(need - n // B)]
            start = n
            if hyb:
                tb = torch.tensor(table, dtype=torch.int32)
                assert e.restore(ri, tb, len(table), n) == 0, "no snapshot"
        else:
            table = [alloc() for _ in range(need)]
            start = 0
        tables.append(table)
        out = [step(ri, prompt[start:], start, table)]
        p = len(prompt)
        for i in range(STEPS - 1):
            out.append(step(ri, [out[-1]], p + i, table))
        outs.append(out)
    e.close()
    return outs


def main():
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.inputs import TokensPrompt  # noqa: PLC0415

    fails = 0
    for vlt in sys.argv[1:]:
        vlt = os.path.abspath(vlt)
        name = os.path.basename(vlt)
        d = tempfile.mkdtemp(prefix="veltra-model-")
        sys.argv_save = sys.argv
        sys.argv = ["mkmodel", vlt, d]
        mkmodel.main()
        sys.argv = sys.argv_save
        p0 = [3 + (i * 37) % 600 for i in range(300)]
        p1 = [5 + (i * 53) % 700 for i in range(260)]
        p2 = p0[:256] + [7 + (i * 11) % 500 for i in range(70)]
        hyb = bool(VtEngine(vlt, 1, 256).info.get("hybrid"))
        want = direct(vlt, [(p0, None), (p1, None), (p2, (0, 256))])
        if hyb:   # restored state vs a cold run of p2 (same block-boundary pieces): every logit bit-identical (DeltaNet / PLE / QSA keys)
            lw, lc = [], []
            direct(vlt, [(p0, None), (p2, (0, 256))], keep_logits=lw)
            direct(vlt, [(p2, None)], keep_logits=lc)
            lw = torch.stack(lw[STEPS:])   # the p2 steps of the cached run
            lc = torch.stack(lc)
            lr = []   # snapshot evicted: the state is recomputed from the stored block tokens
            direct(vlt, [(p0, None), (p2, (0, 256))], keep_logits=lr, drop_before=1)
            lr = torch.stack(lr[STEPS:])
            for what, got_l in (("restore", lw), ("recompute after a dropped snapshot", lr)):
                if got_l.shape == lc.shape and torch.equal(got_l, lc):
                    print(f"ok   {name} hybrid {what} at 256: {STEPS} steps of logits bit-identical to a cold run")
                else:
                    d = (got_l - lc).abs().max().item() if got_l.shape == lc.shape else -1
                    print(f"FAIL {name} hybrid {what} at 256: logits differ from a cold run (max |diff| {d})"); fails += 1
        llm = LLM(model=d, skip_tokenizer_init=True, block_size=B, load_format="dummy", enforce_eager=True,
                  max_model_len=2048, max_num_seqs=4, max_num_batched_tokens=4096, enable_prefix_caching=True,
                  dtype="float32")
        sp = SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True, detokenize=False)
        outs = llm.generate([TokensPrompt(prompt_token_ids=p0), TokensPrompt(prompt_token_ids=p1)], sp)
        for r, o in enumerate(outs):
            got = list(o.outputs[0].token_ids)
            if got == want[r]:
                print(f"ok   {name} seat {r}: {STEPS} greedy tokens == direct vt_step")
            else:
                print(f"FAIL {name} seat {r}: vllm {got} direct {want[r]}"); fails += 1
        o = llm.generate([TokensPrompt(prompt_token_ids=p2)], sp)[0]
        got, cached = list(o.outputs[0].token_ids), o.num_cached_tokens or 0
        if cached >= 256 and got == want[2]:
            print(f"ok   {name} prefix cache: {cached} cached tokens, {STEPS} greedy tokens == direct run on shared blocks")
        else:
            print(f"FAIL {name} prefix cache: cached {cached}, vllm {got} direct {want[2]}"); fails += 1
        del llm
    print(f"test_vllm_veltra: {fails} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
