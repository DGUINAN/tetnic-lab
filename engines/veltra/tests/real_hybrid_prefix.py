#!/usr/bin/env python3
"""Hybrid prefix cache on a REAL model (no vLLM needed): a prompt sharing the first n tokens of another, served from the cached
blocks (snapshot restore, and recompute after dropping the snapshots), must give logits bit-identical to a cold run.

  VELTRA_VT_LIB=build/libveltra_vt.so python tests/real_hybrid_prefix.py MODEL.vlt [prompt_len 3000] [shared 2560] [steps 8]
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_vllm_veltra as t  # noqa: E402


def main():
    vlt = sys.argv[1]
    P = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 2560
    t.STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    assert n % t.B == 0 and n < P
    p0 = [1000 + (i * 7919) % 60000 for i in range(P)]
    p2 = p0[:n] + [2000 + (i * 104729) % 50000 for i in range(300)]
    t0 = time.time()
    lw, lc, lr = [], [], []
    tw = t.direct(vlt, [(p0, None), (p2, (0, n))], keep_logits=lw)
    tc = t.direct(vlt, [(p2, None)], keep_logits=lc)
    tr = t.direct(vlt, [(p0, None), (p2, (0, n))], keep_logits=lr, drop_before=1)
    lw, lr, lc = torch.stack(lw[t.STEPS:]), torch.stack(lr[t.STEPS:]), torch.stack(lc)
    fails = 0
    for what, g, toks in (("snapshot restore", lw, tw[1]), ("recompute after dropped snapshots", lr, tr[1])):
        if torch.equal(g, lc):
            print(f"ok   {os.path.basename(vlt)} {what} at {n}: {t.STEPS} steps of logits bit-identical to a cold run (tokens {toks})")
        else:
            print(f"FAIL {os.path.basename(vlt)} {what} at {n}: max |diff| {(g - lc).abs().max().item()} (tokens {toks} vs {tc[0]})")
            fails += 1
    print(f"real_hybrid_prefix: {fails} failures, {time.time() - t0:.0f} s")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
