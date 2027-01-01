// vt_* step API for tetnic-vllm (see vt_api.h). Claude (Slartibartfast) 2026-12-21.
#include "vt_api.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "lbt_model.h"
#include "model_config.h"
#include "transformer.h"

using namespace lb;

struct vt_engine {
    LbtFile file;
    ModelConfig cfg;
    std::unique_ptr<Transformer> m;
    int max_ctx = 0;
    // KV pool carved from the caller's raw buffer
    int8_t* data = nullptr;                // vLLM's buffer: page b = [k|v][layer][kv_head][block_size][head_dim] int8
    std::vector<float> scales;             // Veltra-owned, same page shape: [k|v][layer][kv_head][block_size][nb]
    int num_blocks = 0, block_size = 0;
    KvCache view;                          // non-hybrid: swapped into the model around each request
    std::vector<HybridSeqState> slots;     // hybrid: per-request recurrent state (+ the paged KV view)
    // Hybrid prefix cache: the recurrent state (DeltaNet + PLE) at the END of block X, keyed by X's block id. vLLM shares cached blocks by
    // id, so a request that hits the cache up to position k*B continues from snaps[table[k-1]]. A snapshot dies when its block is rewritten
    // from offset 0 (vLLM reused the id for other content) or when the byte budget (VELTRA_SNAP_MB, default 8192) evicts it (LRU).
    struct Snap { HybSnapshot s; uint64_t used = 0; size_t bytes = 0; };
    std::unordered_map<int, Snap> snaps;
    size_t snap_bytes = 0, snap_budget = 0;
    uint64_t clock = 0;
    uint64_t snap_saved = 0, snap_hits = 0, snap_misses = 0, snap_evicted = 0, snap_recomputed = 0;
    // Token ids of every block (hybrid + prefix cache on): a cache hit whose snapshot was evicted recomputes the state from them.
    std::unordered_map<int, std::vector<int32_t>> block_tokens;
};

static void snap_drop(vt_engine* e, int block) {
    auto it = e->snaps.find(block);
    if (it == e->snaps.end()) return;
    e->snap_bytes -= it->second.bytes;
    e->snaps.erase(it);
}

static void snap_put(vt_engine* e, int block, HybSnapshot&& s) {
    snap_drop(e, block);
    const size_t b = s.bytes() + 256;
    while (!e->snaps.empty() && e->snap_bytes + b > e->snap_budget) {   // LRU eviction
        auto v = e->snaps.begin();
        for (auto it = e->snaps.begin(); it != e->snaps.end(); ++it) if (it->second.used < v->second.used) v = it;
        e->snap_bytes -= v->second.bytes;
        e->snaps.erase(v);
        e->snap_evicted++;
    }
    if (b > e->snap_budget) return;
    vt_engine::Snap& n = e->snaps[block];
    n.s = std::move(s); n.used = ++e->clock; n.bytes = b;
    e->snap_bytes += b;
    e->snap_saved++;
}

static void set_err(char* err, int cap, const std::string& m) {
    if (err && cap > 0) { std::snprintf(err, (size_t)cap, "%s", m.c_str()); }
}

static void attach_view(vt_engine* e, KvCache& kv) {
    const KvCache& g = e->m->kv();
    kv.init_paged_page(g.layers, g.kv_heads, g.head_dim, g.nb, e->num_blocks, e->block_size, e->data, e->scales.data(),
                       e->m->qsa_page_layers(), e->m->qsa_ihd(), e->m->qsa_ratio());
}

extern "C" {

VT_API vt_engine* vt_open(const char* path, int threads, int max_ctx, char* err, int err_len) {
    try {
        auto e = std::make_unique<vt_engine>();
        std::string msg;
        if (!e->file.open(path, &msg)) { set_err(err, err_len, "open: " + msg); return nullptr; }
        if (!parse_model_config(e->file, &e->cfg, &msg)) { set_err(err, err_len, "config: " + msg); return nullptr; }
        e->max_ctx = max_ctx > 0 ? max_ctx : 32768;
        const Isa isa = default_isa_for(e->file);
        if (!isa_available(isa)) { set_err(err, err_len, "isa not available on this CPU"); return nullptr; }
        e->m = std::make_unique<Transformer>(e->file, e->cfg, e->max_ctx, KvMode::Int8, threads, isa);
        const char* sb = std::getenv("VELTRA_SNAP_MB");
        e->snap_budget = (size_t)(sb ? std::atoll(sb) : 8192) << 20;
        e->m->kv().release();   // the contiguous KV the constructor sized for max_ctx: the paged pool replaces it
        return e.release();
    } catch (const std::exception& ex) {
        set_err(err, err_len, ex.what());
        return nullptr;
    }
}

VT_API void vt_close(vt_engine* e) { delete e; }

VT_API int vt_info_json(vt_engine* e, char* out, int cap) {
    const KvCache& g = e->m->kv();
    const std::string s = std::string("{\"vocab\":") + std::to_string(e->cfg.vocab_size) + ",\"hidden\":" + std::to_string(e->cfg.hidden_size) +
                          ",\"layers\":" + std::to_string(e->cfg.num_layers) + ",\"kv_layers\":" + std::to_string(g.layers) +
                          ",\"kv_heads\":" + std::to_string(g.kv_heads) + ",\"head_dim\":" + std::to_string(g.head_dim) + ",\"nb\":" + std::to_string(g.nb) +
                          ",\"hybrid\":" + (e->m->is_hybrid() ? "true" : "false") + ",\"block_align\":128,\"max_ctx\":" + std::to_string(e->max_ctx) +
                          ",\"page_heads\":" + std::to_string(2 * g.layers * g.kv_heads) + ",\"scale_bytes_per_position\":" + std::to_string(2 * g.layers * g.kv_heads * g.nb * 4) + "}";
    if (out && cap > 0) std::snprintf(out, (size_t)cap, "%s", s.c_str());
    return (int)s.size();
}

VT_API int vt_meta_json(vt_engine* e, char* out, int cap) {
    const std::string s = e->file.meta_json();
    if (out && cap > 0) std::snprintf(out, (size_t)cap, "%s", s.c_str());
    return (int)s.size();
}

VT_API int64_t vt_kv_bytes_per_block(vt_engine* e, int bs) {
    const KvCache& g = e->m->kv();
    return (int64_t)KvCache::page_bytes(g.layers, g.kv_heads, g.head_dim, bs, e->m->qsa_page_layers(), e->m->qsa_ihd(), e->m->qsa_ratio());
}

VT_API int vt_bind_kv(vt_engine* e, void* raw, int64_t bytes, int num_blocks, int bs, char* err, int err_len) {
    try {
        if (!raw || num_blocks <= 0 || bs <= 0 || bs % 128 != 0) { set_err(err, err_len, "vt_bind_kv: bad arguments (block size must be a multiple of 128)"); return 1; }
        if (bytes < vt_kv_bytes_per_block(e, bs) * num_blocks) { set_err(err, err_len, "vt_bind_kv: buffer too small"); return 1; }
        const KvCache& g = e->m->kv();
        e->data = (int8_t*)raw;
        if (e->m->qsa_page_layers() && bs % e->m->qsa_ratio() != 0) { set_err(err, err_len, "vt_bind_kv: block size must be a multiple of the QSA compress ratio"); return 1; }
        e->scales.assign((size_t)num_blocks * KvCache::page_scale_floats(g.layers, g.kv_heads, g.head_dim, g.nb, bs, e->m->qsa_page_layers(), e->m->qsa_ihd(), e->m->qsa_ratio()), 0.f);
        e->num_blocks = num_blocks; e->block_size = bs;
        if (!e->m->is_hybrid()) attach_view(e, e->view);
        for (auto& s : e->slots) { attach_view(e, s.kv); s.kv.attach_qsa(s.qsa); }
        return 0;
    } catch (const std::exception& ex) { set_err(err, err_len, ex.what()); return 1; }
}

VT_API int vt_set_state_slots(vt_engine* e, int n, char* err, int err_len) {
    try {
        if (!e->m->is_hybrid()) return 0;
        e->slots.clear();
        e->slots.reserve((size_t)n);
        for (int i = 0; i < n; i++) {
            e->slots.push_back(e->m->new_seq_state(64, false));   // KV + QSA keys: paged views below; DeltaNet / PLE state: owned here
            e->slots.back().kv.release();
            if (e->num_blocks) { attach_view(e, e->slots.back().kv); e->slots.back().kv.attach_qsa(e->slots.back().qsa); }
        }
        return 0;
    } catch (const std::exception& ex) { set_err(err, err_len, ex.what()); return 1; }
}

VT_API void vt_reset_slot(vt_engine* e, int slot) {
    if (!e->m->is_hybrid() || slot < 0 || slot >= (int)e->slots.size()) return;
    HybridSeqState fresh = e->m->new_seq_state(64, false);
    fresh.kv.release();
    std::swap(e->slots[(size_t)slot].dn, fresh.dn);
    std::swap(e->slots[(size_t)slot].ple, fresh.ple);
    // QSA keys: paged views (a new request writes its own rows), nothing to reset
    HybridSeqState& s = e->slots[(size_t)slot];
    s.dn_pos = 0; s.dn_pending = false; s.dn_pend_start = 0; s.dn_pend_T = 0; s.dn_logged = false;
}

VT_API int vt_step(vt_engine* e, int n_req, const int32_t* q_start, const int32_t* tokens, const int32_t* start_pos,
                   const int32_t* block_tables, int bt_stride, const int32_t* n_blocks, const int32_t* slots,
                   float* logits, char* err, int err_len) {
    try {
        if (!e->num_blocks) { set_err(err, err_len, "vt_step: no KV pool bound (vt_bind_kv)"); return 1; }
        const int V = e->cfg.vocab_size;
        const bool hyb = e->m->is_hybrid();
        for (int r = 0; r < n_req; r++) {
            const int T = q_start[r + 1] - q_start[r];
            if (T <= 0) continue;
            ForwardOpts fo;
            fo.logits_from = T - 1;
            fo.screen_ok = false;   // vLLM samples from these logits: exact head only
            const int32_t* table = block_tables + (size_t)r * bt_stride;
            if (hyb) {
                const int sl = slots ? slots[r] : -1;
                if (sl < 0 || sl >= (int)e->slots.size()) { set_err(err, err_len, "vt_step: bad state slot"); return 1; }
                HybridSeqState& s = e->slots[(size_t)sl];
                s.kv.set_table(table, n_blocks[r]);
                // pieces end at block boundaries: the state at the end of every completed block is kept for the prefix cache
                const int B = e->block_size, st = start_pos[r];
                for (int a = st; a < st + T;) {
                    if (a % B == 0) snap_drop(e, table[a / B]);   // this block is (re)written from offset 0: its old snapshot is stale
                    if (e->snap_budget > 0) {
                        std::vector<int32_t>& bt = e->block_tokens[table[a / B]];
                        if (a % B == 0 || bt.size() != (size_t)B) bt.assign((size_t)B, -1);
                        std::memcpy(&bt[(size_t)(a % B)], tokens + q_start[r] + (a - st), (size_t)(std::min(st + T, (a / B + 1) * B) - a) * 4);
                    }
                    const int b = std::min(st + T, (a / B + 1) * B);
                    ForwardOpts po = fo;
                    po.logits_from = b == st + T ? b - a - 1 : (1 << 30);
                    e->m->forward_seq(s, tokens + q_start[r] + (a - st), b - a, a, po, b == st + T ? logits + (size_t)r * V : nullptr);
                    if (b % B == 0 && e->snap_budget > 0) {
                        HybSnapshot snap;
                        if (e->m->seq_snapshot_save(s, &snap, b)) snap_put(e, table[b / B - 1], std::move(snap));
                    }
                    a = b;
                }
            } else {
                e->view.set_table(table, n_blocks[r]);
                std::swap(e->m->kv(), e->view);
                try {
                    e->m->forward(tokens + q_start[r], T, start_pos[r], fo, logits + (size_t)r * V);
                } catch (...) { std::swap(e->m->kv(), e->view); throw; }
                std::swap(e->m->kv(), e->view);
            }
        }
        return 0;
    } catch (const std::exception& ex) { set_err(err, err_len, ex.what()); return 1; }
}

// Snapshot miss: rebuild the slot's recurrent state by running the prefix again from the stored block tokens, into scratch pages
// (the shared blocks are never written). Costs one prefill of `pos` tokens. 2 = tokens of some block unknown.
static int recompute_prefix(vt_engine* e, int slot, const int32_t* table, int n_blocks, int pos, char* err, int err_len) {
    const int B = e->block_size, k = pos / B;
    std::vector<const std::vector<int32_t>*> toks((size_t)k);
    for (int i = 0; i < k; i++) {
        auto t = e->block_tokens.find(table[i]);
        if (t == e->block_tokens.end() || t->second.size() != (size_t)B ||
            std::find(t->second.begin(), t->second.end(), -1) != t->second.end()) {
            set_err(err, err_len, "vt_restore: no state snapshot and no tokens for the cached prefix at " + std::to_string(pos)); return 2;
        }
        toks[(size_t)i] = &t->second;
    }
    vt_reset_slot(e, slot);
    HybridSeqState& s = e->slots[(size_t)slot];
    const KvCache& g = e->m->kv();
    const int qL = e->m->qsa_page_layers(), qd = e->m->qsa_ihd(), qR = e->m->qsa_ratio();
    std::vector<int8_t> sd((size_t)k * KvCache::page_bytes(g.layers, g.kv_heads, g.head_dim, B, qL, qd, qR));
    std::vector<float> ss((size_t)k * KvCache::page_scale_floats(g.layers, g.kv_heads, g.head_dim, g.nb, B, qL, qd, qR));
    std::vector<int32_t> scratch_table((size_t)k);
    for (int i = 0; i < k; i++) scratch_table[(size_t)i] = i;
    auto back = [&]() { attach_view(e, s.kv); s.kv.attach_qsa(s.qsa); s.kv.set_table(table, n_blocks); };
    try {
        s.kv.init_paged_page(g.layers, g.kv_heads, g.head_dim, g.nb, k, B, sd.data(), ss.data(), qL, qd, qR);
        s.kv.attach_qsa(s.qsa);
        s.kv.set_table(scratch_table.data(), k);
        ForwardOpts fo; fo.logits_from = 1 << 30; fo.screen_ok = false;
        for (int i = 0; i < k; i++) {
            std::vector<int> t(toks[(size_t)i]->begin(), toks[(size_t)i]->end());
            e->m->forward_seq(s, t.data(), B, i * B, fo, nullptr);
            HybSnapshot snap;
            if (e->m->seq_snapshot_save(s, &snap, (i + 1) * B)) snap_put(e, table[i], std::move(snap));   // refill the cache
        }
    } catch (...) { back(); throw; }
    back();
    s.kv.len = pos;
    e->snap_recomputed++;
    return 0;
}

VT_API int vt_restore(vt_engine* e, int slot, const int32_t* table, int n_blocks, int pos, char* err, int err_len) {
    try {
        if (!e->m->is_hybrid()) return 0;
        if (slot < 0 || slot >= (int)e->slots.size() || pos <= 0 || pos % e->block_size != 0 || pos / e->block_size > n_blocks) {
            set_err(err, err_len, "vt_restore: bad arguments"); return 1;
        }
        auto it = e->snaps.find(table[pos / e->block_size - 1]);
        if (it == e->snaps.end() || it->second.s.pos != pos) {
            e->snap_misses++;
            return recompute_prefix(e, slot, table, n_blocks, pos, err, err_len);
        }
        vt_reset_slot(e, slot);
        HybridSeqState& s = e->slots[(size_t)slot];
        s.kv.set_table(table, n_blocks);
        if (!e->m->seq_snapshot_restore(s, it->second.s)) { set_err(err, err_len, "vt_restore: snapshot does not fit this model"); return 1; }
        it->second.used = ++e->clock;
        e->snap_hits++;
        return 0;
    } catch (const std::exception& ex) { set_err(err, err_len, ex.what()); return 1; }
}

VT_API void vt_set_snapshot_budget(vt_engine* e, int64_t mb) {
    e->snap_budget = mb > 0 ? (size_t)mb << 20 : 0;
    if (!e->snap_budget) { e->snaps.clear(); e->snap_bytes = 0; e->block_tokens.clear(); }
}

VT_API void vt_drop_snapshots(vt_engine* e) { e->snaps.clear(); e->snap_bytes = 0; }

VT_API int vt_stats_json(vt_engine* e, char* out, int cap) {
    const std::string s = "{\"snapshots\":" + std::to_string(e->snaps.size()) + ",\"snapshot_mb\":" + std::to_string(e->snap_bytes >> 20) +
                          ",\"saved\":" + std::to_string(e->snap_saved) + ",\"hits\":" + std::to_string(e->snap_hits) +
                          ",\"misses\":" + std::to_string(e->snap_misses) + ",\"evicted\":" + std::to_string(e->snap_evicted) +
                          ",\"recomputed\":" + std::to_string(e->snap_recomputed) + "}";
    if (out && cap > 0) std::snprintf(out, (size_t)cap, "%s", s.c_str());
    return (int)s.size();
}

}  // extern "C"
