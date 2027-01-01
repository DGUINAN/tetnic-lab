#!/usr/bin/env python3
"""Real model through tetnic-vllm: text sanity, then time to first token for a long prompt cold vs. served from the prefix cache.

  VELTRA_VT_LIB=... VELTRA_THREADS=18 python tests/real_vllm_ttft.py MODEL_DIR [prompt_tokens 16384] [block_size 1024]
"""
import json
import sys
import time

from vllm import LLM, SamplingParams


def main():
    d = sys.argv[1]
    P = int(sys.argv[2]) if len(sys.argv) > 2 else 16384
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    llm = LLM(model=d, block_size=B, load_format="dummy", enforce_eager=True, max_model_len=P + 2048, max_num_seqs=4,
              max_num_batched_tokens=4096, enable_prefix_caching=True, dtype="float32")
    tok = llm.get_tokenizer()
    greedy = lambda n: SamplingParams(temperature=0, max_tokens=n)

    t = time.time()
    o = llm.generate(["The capital of France is"], greedy(24))[0]
    print(f"sanity ({time.time() - t:.1f} s): {o.outputs[0].text!r}", flush=True)

    words = ("tetnic consensus groups sign every decision; members are independent nodes that verify blocks, hold keys, "
             "run models and route requests between groups. ").split()
    body = []
    i = 0
    while len(body) < P:
        body += tok.encode(f" {i}: " + " ".join(words[(i * 7) % len(words):] + words[:(i * 7) % len(words)]), add_special_tokens=False)
        i += 1
    base = body[:P]
    res = {}
    for name, ids in (("cold", base + tok.encode(" Question one: what do members do?", add_special_tokens=False)),
                      ("cached", base + tok.encode(" Question two: who signs decisions?", add_special_tokens=False))):
        t = time.time()
        o = llm.generate([{"prompt_token_ids": ids}], greedy(1))[0]
        res[name] = time.time() - t
        print(f"{name}: {len(ids)} prompt tokens, cached {o.num_cached_tokens}, time to first token {res[name]:.1f} s", flush=True)
    t = time.time()
    o = llm.generate([{"prompt_token_ids": base + tok.encode(" Summary:", add_special_tokens=False)}], greedy(64))[0]
    dt = time.time() - t
    print(f"cached prompt + 64 tokens: {dt:.1f} s, cached {o.num_cached_tokens}; text {o.outputs[0].text[:160]!r}")
    print(json.dumps({"prompt": P, "block": B, "ttft_cold_s": round(res["cold"], 1), "ttft_cached_s": round(res["cached"], 1)}))


if __name__ == "__main__":
    main()
