// Paged KV (tetnic-vllm): the KV cache of a sequence lives in blocks of a shared pool, in the order of a block table.
// paged_selftest: the same prompt + greedy decode through a contiguous KvCache and through a paged one whose block table is
// shuffled must give bit-identical logits at every step (the kernels read the same values in the same order; only row addresses differ).
#include "transformer.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace lb {

bool Transformer::paged_selftest(std::string* why, const std::vector<int>& prompt_in, int steps, int block_size) {
    const ModelConfig& c = cfg_;
    const int V = c.vocab_size;
    std::vector<int> prompt = prompt_in;
    if (prompt.empty())   // default: 300 tokens -> crosses two 128-position blocks during prefill and a third one while decoding
        for (int i = 0; i < 300; i++) prompt.push_back(3 + (i * 37) % std::max(4, std::min(V - 3, 600)));
    const int L = (int)prompt.size(), N = std::max(1, steps), B = block_size;
    const int need = L + N + 1, nblk_seq = (need + B - 1) / B, pool_blocks = 2 * nblk_seq + 3;
    if (kv_.mode != KvMode::Int8) { if (why) *why = "paged KV needs the int8 KV cache"; return false; }

    // Pool and a scrambled table: logical block i -> physical block (pool_blocks - 2 - 2 i), so no two neighbours are adjacent and block 0 is never used.
    const size_t rows = (size_t)pool_blocks * B, n = (size_t)kv_.layers * kv_.kv_heads * rows;
    std::vector<int8_t> pk(n * kv_.head_dim, 0), pv(n * kv_.head_dim, 0);
    std::vector<float> pks(n * kv_.nb, 0.f), pvs(n * kv_.nb, 0.f);
    std::vector<int32_t> table((size_t)nblk_seq);
    for (int i = 0; i < nblk_seq; i++) table[(size_t)i] = pool_blocks - 2 - 2 * i;

    // Prefill in chunks of 100 (chunk edges fall inside blocks), then greedy decode one token at a time. Logits of every step are kept.
    auto argmax = [&](const float* p) { int b = 0; for (int i = 1; i < V; i++) if (p[i] > p[b]) b = i; return b; };
    auto run = [&](auto fwd, std::vector<float>& all, std::vector<int>& toks) {
        all.clear(); toks.clear();
        std::vector<float> lg((size_t)V);
        for (int s0 = 0; s0 < L; s0 += 100) {
            const int T = std::min(100, L - s0);
            ForwardOpts fo; fo.logits_from = T - 1;
            fwd(&prompt[(size_t)s0], T, s0, fo, lg.data());
            all.insert(all.end(), lg.begin(), lg.end());
        }
        toks.push_back(argmax(lg.data()));
        for (int i = 0; i + 1 < N; i++) {
            ForwardOpts fo; fo.logits_from = 0;
            fwd(&toks.back(), 1, L + i, fo, lg.data());
            all.insert(all.end(), lg.begin(), lg.end());
            toks.push_back(argmax(lg.data()));
        }
    };
    // Page layout (vLLM's buffer): one page per block; pages not in the table are filled with junk, so a read outside the table shows up.
    const int qL = qsa_page_layers(), qd = qsa_ihd(), qR = qsa_ratio();   // QSA models: the indexer keys live in the page too
    const size_t pb = KvCache::page_bytes(kv_.layers, kv_.kv_heads, kv_.head_dim, B, qL, qd, qR),
                 ps = KvCache::page_scale_floats(kv_.layers, kv_.kv_heads, kv_.head_dim, kv_.nb, B, qL, qd, qR);
    std::vector<int8_t> pg((size_t)pool_blocks * pb);
    std::vector<float> pgs((size_t)pool_blocks * ps);
    for (size_t i = 0; i < pg.size(); i++) pg[i] = (int8_t)(i * 2654435761u >> 24);
    for (size_t i = 0; i < pgs.size(); i++) pgs[i] = 1e3f + (float)(i % 97);
    auto init_pool = [&](KvCache& k) { k.init_paged(kv_.layers, kv_.kv_heads, kv_.head_dim, kv_.nb, pool_blocks, B, pk.data(), pv.data(), pks.data(), pvs.data()); };
    auto init_page = [&](KvCache& k) { k.init_paged_page(kv_.layers, kv_.kv_heads, kv_.head_dim, kv_.nb, pool_blocks, B, pg.data(), pgs.data(), qL, qd, qR); };

    std::vector<float> ref;
    std::vector<int> rt;
    std::vector<float> got[2];
    std::vector<int> gt[2];
    if (hybrid_) {
        HybridSeqState a = new_seq_state(std::max(64, need));
        run([&](const int* tk, int T, int st, const ForwardOpts& fo, float* l) { forward_seq(a, tk, T, st, fo, l); }, ref, rt);
        for (int lay = 0; lay < 2; lay++) {
            HybridSeqState b = new_seq_state(64, lay == 0);
            if (lay == 0) init_pool(b.kv); else { init_page(b.kv); b.kv.attach_qsa(b.qsa); }
            b.kv.set_table(table.data(), nblk_seq);
            run([&](const int* tk, int T, int st, const ForwardOpts& fo, float* l) { forward_seq(b, tk, T, st, fo, l); }, got[lay], gt[lay]);
        }
    } else {
        KvCache cont;
        cont.nb = kv_.nb;
        cont.init(kv_.mode, kv_.layers, kv_.kv_heads, kv_.head_dim, std::max(64, need));
        std::swap(kv_, cont);
        run([&](const int* tk, int T, int st, const ForwardOpts& fo, float* l) { forward(tk, T, st, fo, l); }, ref, rt);
        for (int lay = 0; lay < 2; lay++) {
            KvCache paged;
            if (lay == 0) init_pool(paged); else init_page(paged);
            paged.set_table(table.data(), nblk_seq);
            std::swap(kv_, paged);
            run([&](const int* tk, int T, int st, const ForwardOpts& fo, float* l) { forward(tk, T, st, fo, l); }, got[lay], gt[lay]);
            std::swap(kv_, paged);
        }
        std::swap(kv_, cont);
    }
    {   // page layout: a block may own nothing outside its page -> every page not in the table still holds its junk
        std::vector<char> used((size_t)pool_blocks, 0);
        for (int i = 0; i < nblk_seq; i++) used[(size_t)table[(size_t)i]] = 1;
        for (int p = 0; p < pool_blocks; p++) {
            if (used[(size_t)p]) continue;
            for (size_t i = (size_t)p * pb; i < (size_t)(p + 1) * pb; i++)
                if (pg[i] != (int8_t)(i * 2654435761u >> 24)) { if (why) *why = "page layout: write outside the table into page " + std::to_string(p); return false; }
            for (size_t i = (size_t)p * ps; i < (size_t)(p + 1) * ps; i++)
                if (pgs[i] != 1e3f + (float)(i % 97)) { if (why) *why = "page layout: scale write outside the table into page " + std::to_string(p); return false; }
        }
    }
    for (int lay = 0; lay < 2; lay++) {
        const std::vector<float>& g = got[lay];
        if (ref.size() != g.size() || std::memcmp(ref.data(), g.data(), ref.size() * sizeof(float)) != 0) {
            size_t k = 0;
            while (k < ref.size() && k < g.size() && std::memcmp(&ref[k], &g[k], sizeof(float)) == 0) k++;
            if (why) *why = std::string(lay ? "page" : "pool") + " layout: logits differ at step " + std::to_string(k / (size_t)V) + " id " + std::to_string(k % (size_t)V) +
                            " (contiguous " + std::to_string(k < ref.size() ? ref[k] : 0.f) + " paged " + std::to_string(k < g.size() ? g[k] : 0.f) + ")";
            return false;
        }
    }
    if (why) *why = "ok: " + std::to_string(L) + " prompt + " + std::to_string(N) + " decode, block " + std::to_string(B) + ", " +
                    std::to_string(nblk_seq) + " blocks scrambled over a pool of " + std::to_string(pool_blocks) + ", pool and page layouts: bit-identical logits";
    return true;
}

}  // namespace lb
