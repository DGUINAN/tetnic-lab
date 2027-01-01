#!/usr/bin/env python3
"""vt_* step API (engine/vt_api.h) against veltra-gen: the same greedy tokens through a paged, scrambled block pool.

  python3 -I tests/test_vt_api.py BUILD_DIR MODEL.vlt [MODEL2.vlt ...]

Drives libveltra_vt.so the way tetnic-vllm's plugin does: one raw buffer as the KV pool, a block table per request, prefill in
chunks (64 tokens, all but the last prompt token, like veltra-gen), then one token per step, two requests interleaved in the same steps. The greedy tokens of
each request must equal veltra-gen --spec 0 on the same prompt.
"""
import ctypes
import json
import os
import subprocess
import sys

import numpy as np


def gen_tokens(build, model, ids, n):
    out = subprocess.run([os.path.join(build, "veltra-gen"), "--model", model, "--threads", "4", "--ids", ",".join(map(str, ids)),
                          "--n", str(n), "--spec", "0"], capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])["tokens"]


def main():
    build, models = sys.argv[1], sys.argv[2:]
    lib = ctypes.CDLL(os.path.join(build, "libveltra_vt.so"))
    lib.vt_open.restype = ctypes.c_void_p
    lib.vt_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.vt_close.argtypes = [ctypes.c_void_p]
    lib.vt_info_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.vt_kv_bytes_per_block.restype = ctypes.c_int64
    lib.vt_kv_bytes_per_block.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.vt_bind_kv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.vt_set_state_slots.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.vt_step.argtypes = [ctypes.c_void_p, ctypes.c_int, i32p, i32p, i32p, i32p, ctypes.c_int, i32p, i32p,
                            ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.c_int]
    fails = 0
    for model in models:
        err = ctypes.create_string_buffer(512)
        e = lib.vt_open(model.encode(), 4, 4096, err, 512)
        if not e:
            print("FAIL open", model, err.value.decode()); fails += 1; continue
        info = ctypes.create_string_buffer(1024)
        lib.vt_info_json(e, info, 1024)
        info = json.loads(info.value.decode())
        V, B, NB = info["vocab"], 128, 16
        pool = np.zeros(lib.vt_kv_bytes_per_block(e, B) * NB, dtype=np.uint8)
        assert lib.vt_bind_kv(e, pool.ctypes.data, pool.nbytes, NB, B, err, 512) == 0, err.value
        assert lib.vt_set_state_slots(e, 2, err, 512) == 0, err.value
        # two requests, two scrambled tables over one pool (request 0: blocks 14, 11, 8, 5; request 1: 13, 10, 7, 4)
        prompts = [[3 + (i * 37) % 600 for i in range(300)], [5 + (i * 53) % 700 for i in range(260)]]
        tables = np.array([[14, 11, 8, 5], [13, 10, 7, 4]], dtype=np.int32)
        steps = 24
        want = [gen_tokens(build, model, p, steps) for p in prompts]
        got = [[], []]
        pos = [0, 0]
        logits = np.zeros((2, V), dtype=np.float32)

        def step(chunks):   # chunks: list of (request, token list)
            qs = [0]
            toks, starts, tb, nbk, sl = [], [], [], [], []
            for r, t in chunks:
                toks += t; qs.append(len(toks)); starts.append(pos[r]); tb.append(tables[r]); nbk.append(4); sl.append(r)
            a = lambda v: np.ascontiguousarray(np.array(v, dtype=np.int32))
            qs_, toks_, st_, tb_, nb_, sl_ = a(qs), a(toks), a(starts), np.ascontiguousarray(np.stack(tb)), a(nbk), a(sl)
            out = np.zeros((len(chunks), V), dtype=np.float32)
            p = lambda x: x.ctypes.data_as(i32p)
            rc = lib.vt_step(e, len(chunks), p(qs_), p(toks_), p(st_), p(tb_), 4, p(nb_), p(sl_),
                             out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), err, 512)
            assert rc == 0, err.value
            for i, (r, t) in enumerate(chunks):
                pos[r] += len(t); logits[r] = out[i]

        # prefill: 100-token chunks, both requests in the same steps
        # veltra-gen's shapes (speculative.cpp: prefill all but the last prompt token in 64-token pieces, then the last token alone):
        # the logits of a T > 1 forward are not bit-identical to T = 1 (different GEMM kernels), so the reference needs the same shapes.
        ch = int(os.environ.get("VT_TEST_CHUNK", "64"))
        for s0 in range(0, 299, ch):
            step([(r, prompts[r][s0:min(s0 + ch, len(prompts[r]) - 1)]) for r in (0, 1) if s0 < len(prompts[r]) - 1])
        step([(r, [prompts[r][-1]]) for r in (0, 1)])
        for r in (0, 1): got[r].append(int(np.argmax(logits[r])))
        for _ in range(steps - 1):
            step([(r, [got[r][-1]]) for r in (0, 1)])
            for r in (0, 1): got[r].append(int(np.argmax(logits[r])))
        for r in (0, 1):
            if got[r] == want[r]:
                print(f"ok   {os.path.basename(model)} request {r}: {steps} greedy tokens == veltra-gen (paged pool, interleaved steps)")
            else:
                k = next(i for i in range(steps) if got[r][i] != want[r][i])
                print(f"FAIL {os.path.basename(model)} request {r}: differs at token {k}: vt {got[r][k]} gen {want[r][k]}"); fails += 1
        lib.vt_close(e)
    print(f"test_vt_api: {fails} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
