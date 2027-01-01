#!/usr/bin/env python3
"""Tiny random Qwen4-shaped (hybrid) Veltra model for CI (numpy only): `ci_hybrid.vlt`.

Same layout, meta keys and tensor encodings as python/export_qwen4_stream.py (docs/qwen4_35b_contract.md), only tiny: Gated DeltaNet
layers, full-attention layers every 4th layer with the QSA indexer, 4-stream hyper-connections, the PLE n-gram embedding at blk.1,
MoE + shared expert in every layer and the MTP block. Dense linears are n4 (nibble INT4 g128), routed experts Q4_K, embeddings/head
int8 + f16 row scales, norms F32 with 1 + w baked in. Weights are noise: the file exists to run the hybrid code paths in seconds.

indexer_budget is 64 with compress ratio 4, so from position (64/4 + 1) * 4 = 68 on the full-attention layers take the sparse QSA
selection (attention_qsa); the default 300-token prompt of --paged-selftest / --seq-selftest is well past it.

  python3 tests/make_ci_hybrid_model.py --out DIR    # needs numpy and a C++20 compiler (for the shared Q4_K quantiser)
"""
import argparse
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
import lbt_format as lbt                  # noqa: E402
import nibble_lbt as nib                  # noqa: E402
from lbt_stream import LbtStreamWriter    # noqa: E402
from make_ci_model import q4k, quantiser  # noqa: E402

# Real Qwen4-35B-A3B in brackets (docs/qwen4_35b_contract.md).
H, V = 256, 1024                       # hidden [2048], vocab [248320]
LAYERS = 8                             # [40]: 3 x linear_attention + 1 x full_attention, repeated
LAYER_TYPES = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(LAYERS)]
HEADS, KVH, HD, ROT = 8, 2, 256, 64    # [16, 2, 256, rotary 64 = 0.25 * 256]; hd 256 + int8 KV nb 16 = the attn_*_hd256 kernels
LK_HEADS, LV_HEADS, LK_DIM, LV_DIM, LCONV = 2, 4, 128, 128, 4   # DeltaNet [16, 32, 128, 128, 4]
HC, HC_LOW = 4, 128                    # hyper-connections [4, 256]
EXPERTS, TOPK, MOE_I, SH_I = 8, 2, 256, 256    # [256, 8, 512, 512]
IDX_HEADS, IDX_KVH, IDX_HD, IDX_R, IDX_BUDGET = 2, 1, 128, 4, 64   # QSA indexer [4, 1, 128, 4, 2048]
PLE_IDS, NGRAM, HEADS_PER_NGRAM, PLE_DIM, PLE_K = [2], 3, 2, 512, 4   # PLE [[2], 3, 8, 2048 (head dim 128), 4]
EOS, PLE_EOS = [V - 1, V - 2], V - 2
G = 128
CLIPS_N4 = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)   # export_qwen3_moe_stream.DEFAULT_CLIPS_N4


def n4(w):
    """numpy port of export_qwen3_moe_stream.quant_n4 + nibble_lbt.pack_n4: W [m, n] -> (packed n4, gs f16 [m, n/128])."""
    m, n = w.shape
    assert n % G == 0
    x = w.reshape(m, n // G, G).astype(np.float32)
    amax = np.abs(x).max(-1, keepdims=True)
    best_err = best_s = best_j = None
    for c in CLIPS_N4:
        s = np.maximum(amax * (c / 7.5), 2.0 ** -14).astype(np.float16).astype(np.float32)
        j = np.clip(np.rint(x / s + 7.5), 0, 15)
        err = (((j - 7.5) * s - x) ** 2).sum(-1, keepdims=True)
        if best_err is None:
            best_err, best_s, best_j = err, s, j
        else:
            take = err < best_err
            best_err, best_s, best_j = np.where(take, err, best_err), np.where(take, s, best_s), np.where(take, j, best_j)
    return nib.pack_n4(best_j.astype(np.uint8).reshape(m, n)), best_s.reshape(m, n // G).astype(np.float16)


def build(lib, path, seed):
    rng = np.random.default_rng(seed)
    w = LbtStreamWriter(path, max_tensors=4096, meta_reserve=1 << 16)
    CH = HC * H

    def lin_n4(name, m, n, gain=0.5):
        q, gs = n4(rng.normal(0, gain / np.sqrt(n), (m, n)).astype(np.float32))
        w.add_tensor(name + ".n4", q, lbt.U8, (m, n))
        w.add_tensor(name + ".gs", gs, lbt.F16)

    def lin_q4k(name, m, n, gain=0.5):
        w.add_tensor(name + ".q4k", q4k(lib, rng.normal(0, gain / np.sqrt(n), (m, n)).astype(np.float32)), lbt.U8)

    def f32(name, x):
        w.add_tensor(name, np.asarray(x, np.float32), lbt.F32)

    def f16(name, shape, std):
        w.add_tensor(name, rng.normal(0, std, shape).astype(np.float16), lbt.F16)

    def norm(name, n):   # Qwen4 RMSNorm with 1 + w baked in (norm_one_plus_baked)
        f32(name, 1.0 + 0.1 * rng.standard_normal(n))

    def rows_i8(name, std):
        x = rng.normal(0, std, (V, H)).astype(np.float32)
        s = (np.abs(x).max(axis=1) / 127.0).astype(np.float16)
        w.add_tensor(name, np.clip(np.rint(x / s.astype(np.float32)[:, None]), -127, 127).astype(np.int8), lbt.I8)
        w.add_tensor(name + ".scale", s, lbt.F16)

    def hc(pre, inject):
        norm(pre + "norm", CH)
        if inject:
            f16(pre + "inject", (HC, CH), 0.5 / np.sqrt(CH))
        lin_n4(pre + "down", HC_LOW, CH)
        lin_n4(pre + "up", CH, HC_LOW)

    def full_attn(b):
        norm(b + "q_norm", HD)
        norm(b + "k_norm", HD)
        norm(b + "idx.q_norm", IDX_HD)
        norm(b + "idx.k_norm", IDX_HD)
        lin_n4(b + "q", HEADS * HD * 2, H)          # attn_output_gate: [q | gate] per head
        lin_n4(b + "k", KVH * HD, H)
        lin_n4(b + "v", KVH * HD, H)
        lin_n4(b + "o", H, HEADS * HD)
        lin_n4(b + "idx.qk", (IDX_HEADS + IDX_KVH) * IDX_HD, H)

    def deltanet(b):
        cc = 2 * LK_HEADS * LK_DIM + LV_HEADS * LV_DIM
        f16(b + "dn.a", (LV_HEADS, H), 0.5 / np.sqrt(H))
        f16(b + "dn.b", (LV_HEADS, H), 0.5 / np.sqrt(H))
        f32(b + "dn.conv", rng.normal(0, 0.3, (cc, LCONV)))
        f32(b + "dn.A_log", np.log(rng.uniform(1.0, 16.0, LV_HEADS)))
        f32(b + "dn.dt_bias", rng.normal(0, 0.5, LV_HEADS))
        f32(b + "dn.norm", 1.0 + 0.1 * rng.standard_normal(LV_DIM))   # RMSNormGated: plain w, no 1 + w
        lin_n4(b + "dn.qkv", cc, H)
        lin_n4(b + "dn.z", LV_HEADS * LV_DIM, H)
        lin_n4(b + "dn.out", H, LV_HEADS * LV_DIM)

    def moe(b):
        f16(b + "moe_gate", (EXPERTS, H), 0.3)
        f16(b + "sh_gate", (H,), 0.5 / np.sqrt(H))
        for s in ("sh.gate", "sh.up"):
            lin_n4(b + s, SH_I, H)
        lin_n4(b + "sh.down", H, SH_I)
        for e in range(EXPERTS):
            lin_q4k(b + "e%d.gate" % e, MOE_I, H)
            lin_q4k(b + "e%d.up" % e, MOE_I, H)
            lin_q4k(b + "e%d.down" % e, H, MOE_I)

    def ple(b):
        n_heads = (NGRAM - 1) * HEADS_PER_NGRAM
        hd = PLE_DIM // n_heads
        sizes = np.array([1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069][:n_heads], np.int64)   # primes, like the real per-head tables
        offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        mult = (rng.integers(1 << 20, 1 << 40, NGRAM) | 1).astype(np.int64)   # token * mult stays far from int64 overflow
        w.add_tensor(b + "ple.multipliers", mult.view(np.uint64), lbt.U64)
        w.add_tensor(b + "ple.head_offsets", offs.view(np.uint64), lbt.U64)
        w.add_tensor(b + "ple.head_vocab_sizes", sizes.view(np.uint64), lbt.U64)
        norm(b + "ple.norm_key", CH)
        norm(b + "ple.norm_query", CH)
        norm(b + "ple.norm_conv", CH)
        f32(b + "ple.conv", rng.normal(0, 0.3, (CH, PLE_K)))
        lin_n4(b + "ple.key_proj", CH, PLE_DIM)
        lin_n4(b + "ple.value_proj", H, PLE_DIM)
        x = rng.normal(0, 0.3, (int(sizes.sum()), hd)).astype(np.float32)
        s = np.maximum(np.abs(x).max(axis=1) / 127.0, 1e-8).astype(np.float16)
        w.add_tensor(b + "ple.ngram_emb", np.clip(np.rint(x / s.astype(np.float32)[:, None]), -127, 127).astype(np.int8), lbt.I8)
        w.add_tensor(b + "ple.ngram_emb.scale", s, lbt.F16)

    def layer(b, full, with_ple):
        hc(b + "attn_hc.", True)
        hc(b + "mlp_hc.", True)
        if with_ple:
            ple(b)
        full_attn(b) if full else deltanet(b)
        moe(b)

    rows_i8("tok_embeddings", 0.4)
    rows_i8("output", 0.3)
    hc("hc_mixer.", False)
    for i in range(LAYERS):
        layer("blk.%d." % i, LAYER_TYPES[i] == "full_attention", (i + 1) in PLE_IDS)
    # MTP block: one QSA full-attention MoE layer with its own hyper-connection mixer
    norm("mtp.pre_fc_norm_embedding", H)
    norm("mtp.pre_fc_norm_hidden", CH)
    lin_n4("mtp.fc_emb", H, H)
    lin_n4("mtp.fc_hid", H, H)
    hc("mtp.hc_mixer.", False)
    layer("mtp.blk.0.", True, False)

    w.set_meta(
        format="lbt", version=1, arch="qwen4", model_name=os.path.splitext(os.path.basename(path))[0],
        hidden_size=H, num_layers=LAYERS, num_heads=HEADS, num_kv_heads=KVH, head_dim=HD, intermediate_size=0,
        vocab_size=V, rope_theta=10000000.0, rms_norm_eps=1e-6, max_position_embeddings=4096,
        tie_word_embeddings=False, qk_norm=True, attn_bias=False, bos_token_id=PLE_EOS, eos_token_ids=EOS,
        embed_dtype="i8", draft_layer_cos=[],
        num_experts=EXPERTS, num_experts_per_tok=TOPK, moe_intermediate_size=MOE_I, norm_topk_prob=True,
        layer_types=LAYER_TYPES, rotary_dim=ROT, partial_rotary_factor=ROT / HD, attn_output_gate=True,
        linear_num_key_heads=LK_HEADS, linear_num_value_heads=LV_HEADS, linear_key_head_dim=LK_DIM, linear_value_head_dim=LV_DIM,
        linear_conv_kernel_dim=LCONV, shared_expert_intermediate_size=SH_I, shared_expert_gate=True, norm_one_plus_baked=True,
        hc_count=HC, hc_lowrank=HC_LOW, dn_gate_sigmoid=True,
        ple_layer_ids=PLE_IDS, ngram_size=NGRAM, heads_per_ngram=HEADS_PER_NGRAM, ple_embed_dim=PLE_DIM,
        ple_conv_kernel_size=PLE_K, ple_eos_token_id=PLE_EOS,
        indexer_n_heads=IDX_HEADS, indexer_kv_heads=IDX_KVH, indexer_head_dim=IDX_HD,
        indexer_compress_ratio=IDX_R, indexer_budget=IDX_BUDGET,
        mtp={"layers": 1, "experts": "Q4_K"},
    )
    w.set_draft_layer_mask([])
    info = w.close()
    print("wrote %s: %d bytes, %d tensors" % (path, info["bytes"], info["tensors"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        build(quantiser(tmp), os.path.join(a.out, "ci_hybrid.vlt"), a.seed)


if __name__ == "__main__":
    main()
