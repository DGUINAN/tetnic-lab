// libtetnic_dory: a C++ runner for Dory 2.0 GGUF files behind the td_api.h
// door. The model graph is a port of shan18/llama.cpp src/models/dory2.cpp
// (branch nemotron-academia, commit 957aeb2e512bf105175ef5992d61d4e1842c9755,
// MIT licence), rewritten on plain ggml operations - no llama.cpp includes.
// The vendored ggml copy under engine/dory/ggml supplies GGML_OP_GATED_DELTA_NET,
// which upstream ggml does not have.
//
// CPU first. ggml builds the compute graph; CPU kernels run it. Per-sequence
// state (attention KV, gated-delta-product states, conv histories) lives in a
// small ggml context of its own. A snapshot is the running state without the KV,
// and td_truncate_seq restores the newest one.
#include "td_api.h"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <gguf.h>
#ifdef __APPLE__
#include <ggml-metal.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

static void set_err(char * err, int err_len, const char * msg) {
    if (!err || err_len <= 0) return;
    std::strncpy(err, msg, (size_t) err_len - 1);
    err[err_len - 1] = '\0';
}

// State tensors live in the context's own pool on the CPU path and in Metal buffers on
// the Apple GPU path; these helpers keep every state access device-safe. On the CPU path
// they take exactly the same memcpy/memset branches as the direct accesses they replace.
static bool state_is_device(const ggml_tensor * t) {
    return t->buffer && !ggml_backend_buffer_is_host(t->buffer);
}
static void state_read(const ggml_tensor * t, void * dst, size_t off, size_t n) {
    if (state_is_device(t)) ggml_backend_tensor_get(t, dst, off, n);
    else std::memcpy(dst, (const char *) t->data + off, n);
}
static void state_read(const ggml_tensor * t, void * dst) { state_read(t, dst, 0, ggml_nbytes(t)); }
static void state_write(ggml_tensor * t, const void * src, size_t off, size_t n) {
    if (state_is_device(t)) ggml_backend_tensor_set(t, src, off, n);
    else std::memcpy((char *) t->data + off, src, n);
}
static void state_write(ggml_tensor * t, const void * src) { state_write(t, src, 0, ggml_nbytes(t)); }
static void state_zero(ggml_tensor * t) {
    if (state_is_device(t)) {
        std::vector<unsigned char> zeros(ggml_nbytes(t), 0);
        ggml_backend_tensor_set(t, zeros.data(), 0, zeros.size());
    } else {
        std::memset(t->data, 0, ggml_nbytes(t));
    }
}

// Metadata by name, -1 unless it is there with this type: reading it as another one would stop the process.
static int64_t meta_find(struct gguf_context * ctx, const char * key, enum gguf_type type) {
    const int64_t id = gguf_find_key(ctx, key);
    return id >= 0 && gguf_get_kv_type(ctx, id) == type ? id : -1;
}
static bool meta_req_u32(struct gguf_context * ctx, const char * key, uint32_t * out) {
    const int64_t id = meta_find(ctx, key, GGUF_TYPE_UINT32);
    if (id < 0) return false;
    *out = gguf_get_val_u32(ctx, id);
    return true;
}
static bool meta_req_u32_opt(struct gguf_context * ctx, const char * key, uint32_t def, uint32_t * out) {
    *out = def;
    return gguf_find_key(ctx, key) < 0 || meta_req_u32(ctx, key, out);
}
static bool meta_req_f32(struct gguf_context * ctx, const char * key, float * out) {
    const int64_t id = meta_find(ctx, key, GGUF_TYPE_FLOAT32);
    if (id < 0) return false;
    *out = gguf_get_val_f32(ctx, id);
    return true;
}
static bool meta_req_str(struct gguf_context * ctx, const char * key, std::string * out) {
    const int64_t id = meta_find(ctx, key, GGUF_TYPE_STRING);
    if (id < 0) return false;
    *out = gguf_get_val_str(ctx, id);
    return true;
}
static const char * arch_key(const std::string & arch, const char * suffix) {
    static thread_local std::string buf;
    buf = arch + "." + suffix;
    return buf.c_str();
}

// ---------------------------------------------------------------- hparams
struct HParams {
    int n_embd = 0, n_vocab = 0;
    int n_input = 0, n_recurrent = 0, n_output = 0;
    int n_loops = 0;      // file's num_loops (the reference uses this many)
    int max_loops = 0;    // loop_conditioning.max_loops
    int n_cond = 0;
    int adapter_rank = 0;
    bool input_mixing = false;
    int n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0;
    float rms_eps = 1e-5f;
    bool per_loop = true; // recurrent_kv_cache_mode == "per_loop"
    int ssm_d_conv = 0, ssm_d_inner = 0, ssm_d_state = 0;
    int ssm_dt_rank = 0, ssm_n_group = 0, ssm_n_householder = 0;
    std::string pattern;  // physical layer pattern: '*' attn, 'M' gdp, '-' mlp
    int n_layer_phys() const { return n_input + n_recurrent + n_output; }
};

struct Linear {
    ggml_tensor * weight = nullptr;
    ggml_tensor * bias = nullptr;
};

struct LayerWeights {
    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
    ggml_tensor * ffn_up = nullptr, * ffn_down = nullptr;
    ggml_tensor * wqkv_gate = nullptr, * ssm_alpha = nullptr, * ssm_beta = nullptr;
    ggml_tensor * ssm_a = nullptr, * ssm_dt = nullptr, * ssm_conv1d = nullptr;
    ggml_tensor * ssm_norm = nullptr, * ssm_out = nullptr;
    Linear loop_gamma, loop_beta, loop_gate, adapter_gate;  // with bias
    ggml_tensor * adapter_up = nullptr, * adapter_down = nullptr;
};

// ---------------------------------------------------------------- conditioning cache
// Every conditioning vector below is a function of the loop index k and the loop
// count L only - progress=(k+1)/L, budget=min(L,max_loops)/max_loops - never of the
// token, the position or any running state. They are computed once per L at td_open
// with the same ggml ops, shapes and order the per-chunk graph used to use, and the
// graph now references them directly. Everything applied to the running value (cur,
// loop_input, input_h) stays in the graph: adapter_up/adapter_down, input mixing's
// product with input_h, state_update, the gated delta net, attention and the conv
// states.
struct LoopCondVecs {
    // Per recurrent physical layer: one vector per k in 0..L-1.
    // Per output physical layer: a single entry at index 0, computed from
    // condition[L-1], because output layers are conditioned on the last loop only.
    std::vector<ggml_tensor *> gamma, beta, gate, agate;  // agate stays empty without an adapter
};
struct CondCache {
    std::vector<ggml_tensor *> cond;  // [L], the condition vectors themselves, [n_cond]
    // [L] each, [n_embd]; entry_scale/entry_beta/input_mix are used for k>0 only. The scales and gates here and
    // below are the finished factors, 1 + lin(condition); the exit gate has the 1 in the first loop only.
    std::vector<ggml_tensor *> entry_scale, entry_beta, input_mix, exit_gate;
    std::vector<LoopCondVecs> layers;  // by physical layer index
};
// What one build_layer call needs from the cache for one layer of one pass.
struct CondUse {
    ggml_tensor * gamma = nullptr, * beta = nullptr, * gate = nullptr, * agate = nullptr;
};

// The graph of one pass and the tensors run_chunk fills or reads.
struct GraphCtx {
    struct ggml_context * ctx0 = nullptr;
    struct ggml_cgraph * gf = nullptr;
    ggml_tensor * ids = nullptr, * logits = nullptr;
    int cells = 0;                 // width of the KV views
    ggml_tensor * mask = nullptr;  // filled after the allocation; none for a single word
    int mask_pos = 0, mask_nt = 0;
};

}  // namespace

struct td_engine {
    HParams hp;
    std::string architecture;
    // The model file, mapped read-only for the engine's lifetime. The weight tensors point into it on every backend.
    unsigned char * file = nullptr;
    size_t file_size = 0;
    ggml_context * weights_ctx = nullptr;
    std::map<std::string, ggml_tensor *> w;
    std::vector<LayerWeights> layers;  // by physical index
    Linear cond_up, cond_down, entry_gamma, entry_beta, exit_gate, input_mix, state_update;
    ggml_tensor * entry_norm = nullptr, * state_alpha = nullptr, * output_norm = nullptr;
    ggml_tensor * tok_embd = nullptr, * output = nullptr;
    int n_threads = 1, max_ctx = 512, snapshot_block = 16;
    // TD_KV_PAD: pad the attention KV-view and mask width the way the reference does
    // (llama_kv_cache::get_n_kv pads n_kv to max(pad, PAD(pos_end, pad)) so the graph shape
    // stays constant across batches; unused cells are masked with -inf there). 0 = exact
    // pos_end width (default, unchanged behaviour).
    int kv_pad = 0;
    std::vector<td_seq *> seqs;
    // Conditioning cache: one entry per loop count L in 1..max_loops, built at td_open.
    // The tensors live in the contexts in cond_ctxs, which are freed only in td_close -
    // never in a per-chunk arena. td_work is single-caller per engine and
    // the cache is read-only afterwards, so there are no races.
    std::vector<ggml_context *> cond_ctxs;         // the finished cond vectors (no_alloc = use_metal)
    std::vector<ggml_backend_buffer_t> cond_bufs;  // Metal: one buffer per loop count
    std::map<int, CondCache> cond_cache;
    // Metal (Apple GPU) execution. Set only when the engine really runs on Metal; the
    // CPU path never touches these and keeps its exact previous behaviour.
    bool use_metal = false;
    ggml_backend_dev_t metal_dev = nullptr;
    ggml_backend_t backend_metal = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_backend_buffer_t weights_buf = nullptr;  // Metal's view of the mapped file, no copy
    // The allocated one-word graph, kept from word to word: see one_word_graph. plan_cells is the KV width it has
    // room for, 0 when there is none, plan_loops its loops. Only the thread inside td_work or td_try touches it.
    GraphCtx plan;
    int plan_cells = 0, plan_loops = 0;
};

static void drop_plan(td_engine * e) {
    if (e->plan.ctx0) ggml_free(e->plan.ctx0);
    e->plan = GraphCtx();
    e->plan_cells = 0;
}

// Tears down everything the Metal path allocates. Safe to call with nothing set.
static void free_metal(td_engine * e) {
    drop_plan(e);
    if (e->sched) { ggml_backend_sched_free(e->sched); e->sched = nullptr; }
    if (e->backend_metal) { ggml_backend_free(e->backend_metal); e->backend_metal = nullptr; }
    if (e->backend_cpu) { ggml_backend_free(e->backend_cpu); e->backend_cpu = nullptr; }
    if (e->weights_buf) { ggml_backend_buffer_free(e->weights_buf); e->weights_buf = nullptr; }
    e->metal_dev = nullptr;
    e->use_metal = false;
}

// Brings up Metal when it was asked for (explicitly, or by AUTO on Apple) and the device
// is there. Returns false only for an explicit Metal request that cannot be served; AUTO
// falls back to the CPU path untouched. On non-Apple builds the whole block is inert.
static bool init_metal(td_engine * e, td_backend backend, char * err, int err_len) {
#ifdef __APPLE__
    if (backend == TD_BACKEND_METAL || backend == TD_BACKEND_AUTO) {
        ggml_backend_reg_t mreg = ggml_backend_metal_reg();
        e->metal_dev = mreg ? ggml_backend_reg_dev_get(mreg, 0) : nullptr;
    }
    if (!e->metal_dev && backend == TD_BACKEND_METAL) {
        set_err(err, err_len, "td_open: TD_BACKEND_METAL was requested but no Metal device is present");
        return false;
    }
#else
    if (backend == TD_BACKEND_METAL) {
        set_err(err, err_len, "td_open: Metal is only available on Apple hardware");
        return false;
    }
#endif
    if (e->metal_dev) {
        e->backend_metal = ggml_backend_dev_init(e->metal_dev, nullptr);
        if (!e->backend_metal) {
            if (backend == TD_BACKEND_METAL) {
                set_err(err, err_len, "td_open: Metal device init failed");
                return false;
            }
            e->metal_dev = nullptr;  // AUTO falls back to the CPU path
        }
    }
    if (e->metal_dev) {
        e->backend_cpu = ggml_backend_cpu_init();
        if (!e->backend_cpu) { set_err(err, err_len, "td_open: CPU backend init failed"); return false; }
        ggml_backend_cpu_set_n_threads(e->backend_cpu, e->n_threads);
        // Metal first: the scheduler pins graph inputs to the last backend, so ids and
        // mask stay host tensors the engine fills directly, on both paths.
        ggml_backend_t backends[2] = { e->backend_metal, e->backend_cpu };
        const size_t nv_max = (size_t) e->hp.n_input
                            + (size_t) e->hp.max_loops * (size_t) e->hp.n_recurrent
                            + (size_t) e->hp.n_output;
        // The plan needs room for the largest graph: about 1024 nodes plus 160 per
        // virtual layer, times the most loops the model allows, with slack.
        e->sched = ggml_backend_sched_new(backends, nullptr, 2, 2048 + nv_max * 256, false, false);
        if (!e->sched) { set_err(err, err_len, "td_open: scheduler allocation failed"); return false; }
        e->use_metal = true;
    }
    return true;
}

// physical index of virtual layer il for a sequence running L loops
static int physical_of(const HParams & hp, int L, int il) {
    if (il < hp.n_input) return il;
    if (il < hp.n_input + L * hp.n_recurrent) return hp.n_input + (il - hp.n_input) % hp.n_recurrent;
    return hp.n_input + hp.n_recurrent + (il - hp.n_input - L * hp.n_recurrent);
}
static int cache_layer_of(const HParams & hp, int L, int il) {
    const int p = physical_of(hp, L, il);
    const bool recurrent_attn = p >= hp.n_input && p < hp.n_input + hp.n_recurrent &&
                                hp.pattern[(size_t) p] == '*';
    return (recurrent_attn && !hp.per_loop) ? p : il;
}

static ggml_tensor * lin(struct ggml_context * ctx0, const Linear & l, ggml_tensor * cur) {
    ggml_tensor * r = ggml_mul_mat(ctx0, l.weight, cur);
    if (l.bias) r = ggml_add(ctx0, r, l.bias);
    return r;
}
static ggml_tensor * rms_weighted(struct ggml_context * ctx0, ggml_tensor * cur,
                                  ggml_tensor * mw, float eps) {
    ggml_tensor * r = ggml_rms_norm(ctx0, cur, eps);
    if (mw) r = ggml_mul(ctx0, r, mw);
    return r;
}
static ggml_tensor * linear_weight(struct ggml_context * ctx0, ggml_tensor * w,
                                   ggml_tensor * cur, ggml_tensor * bias) {
    ggml_tensor * r = ggml_mul_mat(ctx0, w, cur);
    if (bias) r = ggml_add(ctx0, r, bias);
    return r;
}

// The scratch comes from the heap: it grows with the threads, and ggml_graph_compute_with_ctx would take it from the
// graph's own pool, which has no room for it (it stops the process when that runs dry).
static enum ggml_status compute_on_cpu(struct ggml_cgraph * gf, int n_threads) {
    struct ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    return ggml_graph_compute(gf, &plan);
}

static ggml_tensor * build_condition(struct ggml_context * ctx0, const td_engine & e,
                                     float progress, float budget) {
    const int half = e.hp.n_cond / 2;
    ggml_tensor * freq = ggml_exp(ctx0,
        ggml_scale(ctx0, ggml_arange(ctx0, 0, half, 1), -std::log(100.0f) / half));
    auto embed = [&](float value) {
        ggml_tensor * args = ggml_scale(ctx0, freq, 100.0f * value);
        return ggml_concat(ctx0, ggml_cos(ctx0, args), ggml_sin(ctx0, args), 0);
    };
    ggml_tensor * cur = ggml_concat(ctx0, embed(progress), embed(budget), 0);
    cur = lin(ctx0, e.cond_up, cur);
    return lin(ctx0, e.cond_down, ggml_silu(ctx0, cur));
}

// L2 norm with the reference's eps/ne[0] scaling
static ggml_tensor * l2_norm(struct ggml_context * ctx0, ggml_tensor * x, float eps) {
    return ggml_scale(ctx0, ggml_rms_norm(ctx0, x, eps / x->ne[0]), 1.0f / std::sqrt((float) x->ne[0]));
}

// ---------------------------------------------------------------- sequence
struct td_seq {
    td_engine * eng = nullptr;
    int loops = 0;
    int position = 0;
    int max_snapshots = 0;
    std::atomic<int> busy{0};
    ggml_context * state_ctx = nullptr;
    ggml_backend_buffer_t state_buf = nullptr;       // Metal: holds every state tensor (CPU path: none)
    std::map<int, ggml_tensor *> ssm_states;          // virtual il -> [n_embd_s, 1]
    std::map<int, ggml_tensor *> conv_hists;          // virtual il -> [d_conv-1, cd]
    std::map<int, ggml_tensor *> kv_k;                // cache_layer id -> [n_head_kv*hd, max_ctx]
    std::map<int, ggml_tensor *> kv_v;                // the same turned, [max_ctx, n_head_kv*hd], as attention reads it
    // The running state at a position, to go back to. The KV is not in it: it only ever grows, so what stands before
    // the position is still there, and what stands behind it is not read and is written over.
    struct Saved { int position = -1; std::vector<std::vector<uint8_t>> data; };
    std::vector<Saved> snapshots;                     // oldest first, none beyond the position
    Saved mark;                                       // before a try; position -1: nothing to take back
};

namespace {
static int64_t state_bytes_for(const HParams & hp, int L, int max_ctx) {
    const int64_t sk = hp.ssm_d_state, sv = hp.ssm_d_inner / hp.ssm_dt_rank;
    const int64_t hv = hp.ssm_dt_rank, m = hp.ssm_n_householder;
    const int64_t kd = sk * hp.ssm_n_group, vd = sv * hv;
    const int64_t cd = m * vd + (m + 1) * kd;
    int64_t bytes = 0;
    std::vector<int> seen_cache;
    const int n_virtual = hp.n_input + L * hp.n_recurrent + hp.n_output;
    for (int il = 0; il < n_virtual; ++il) {
        const int p = physical_of(hp, L, il);
        if (hp.pattern[(size_t) p] == 'M') {
            bytes += (int64_t) sk * sv * hv * 4;               // SSD state (F32)
            bytes += (int64_t) (hp.ssm_d_conv - 1) * cd * 4;   // conv history (F32)
        }
        if (hp.pattern[(size_t) p] == '*') {
            const int cl = cache_layer_of(hp, L, il);
            if (std::find(seen_cache.begin(), seen_cache.end(), cl) == seen_cache.end()) {
                seen_cache.push_back(cl);
                bytes += (int64_t) ((int64_t) hp.n_head_kv * hp.head_dim * max_ctx * 4) * 2;
            }
        }
    }
    return bytes;
}

static std::vector<ggml_tensor *> running_state(const td_seq * s) {
    std::vector<ggml_tensor *> out;
    for (const auto & p : s->ssm_states) out.push_back(p.second);
    for (const auto & p : s->conv_hists) out.push_back(p.second);
    return out;
}

// Start from nothing. The KV is not written: a pass reads only the positions already filled, so on the CPU its memory
// is touched as the text grows (Metal holds the whole buffer from the first pass on). A padded view does read the
// rest, under the mask, and needs numbers there.
static void clear_state(td_seq * s) {
    for (ggml_tensor * t : running_state(s)) state_zero(t);
    if (s->eng->kv_pad <= 0) return;
    for (const auto & p : s->kv_k) state_zero(p.second);
    for (const auto & p : s->kv_v) state_zero(p.second);
}

static bool make_state_ctx(td_engine * e, int L, td_seq * s, char * err, int err_len) {
    const HParams & hp = e->hp;
    size_t total = 0;
    const int n_virtual = hp.n_input + L * hp.n_recurrent + hp.n_output;
    std::vector<int> cache_ids;
    for (int il = 0; il < n_virtual; ++il) {
        const int p = physical_of(hp, L, il);
        if (hp.pattern[(size_t) p] == 'M') {
            const int64_t sk = hp.ssm_d_state, sv = hp.ssm_d_inner / hp.ssm_dt_rank;
            const int64_t hv = hp.ssm_dt_rank, m = hp.ssm_n_householder;
            const int64_t kd = sk * hp.ssm_n_group, vd = sv * hv;
            const int64_t cd = m * vd + (m + 1) * kd;
            // 2048 B of overhead per tensor (object header + tensor struct + padding).
            total += (size_t) (sk * sv * hv * 4) + 2048;
            total += (size_t) ((hp.ssm_d_conv - 1) * cd * 4) + 2048;
        }
        if (hp.pattern[(size_t) p] == '*') {
            const int cl = cache_layer_of(hp, L, il);
            if (std::find(cache_ids.begin(), cache_ids.end(), cl) == cache_ids.end()) cache_ids.push_back(cl);
        }
    }
    total += cache_ids.size() * (size_t) hp.n_head_kv * hp.head_dim * e->max_ctx * 4 * 2
             + cache_ids.size() * 2048 * 2;
    ggml_context * ctx = ggml_init({ total, nullptr, e->use_metal });
    if (!ctx) { set_err(err, err_len, "state context allocation failed"); return false; }
    const int64_t sk = hp.ssm_d_state, sv = hp.ssm_d_inner / hp.ssm_dt_rank;
    const int64_t hv = hp.ssm_dt_rank, m = hp.ssm_n_householder;
    const int64_t kd = sk * hp.ssm_n_group, vd = sv * hv;
    const int64_t cd = m * vd + (m + 1) * kd;
    for (int il = 0; il < n_virtual; ++il) {
        const int p = physical_of(hp, L, il);
        if (hp.pattern[(size_t) p] != 'M') continue;
        ggml_tensor * st = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sk * sv * hv, 1);
        ggml_tensor * ch = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.ssm_d_conv - 1, cd);
        if (!st || !ch) { set_err(err, err_len, "state tensor allocation failed"); return false; }
        s->ssm_states[il] = st;
        s->conv_hists[il] = ch;
    }
    for (int cl : cache_ids) {
        ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_head_kv * hp.head_dim, e->max_ctx);
        ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, e->max_ctx, hp.n_head_kv * hp.head_dim);
        if (!k || !v) { set_err(err, err_len, "KV tensor allocation failed"); return false; }
        s->kv_k[cl] = k;
        s->kv_v[cl] = v;
    }
    if (e->use_metal) {
        s->state_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(e->metal_dev));
        if (!s->state_buf) { set_err(err, err_len, "state Metal buffer allocation failed"); ggml_free(ctx); return false; }
    }
    s->state_ctx = ctx;
    clear_state(s);
    return true;
}

static void free_state(td_seq * s) {
    if (s->state_buf) ggml_backend_buffer_free(s->state_buf);
    s->state_buf = nullptr;
    if (s->state_ctx) ggml_free(s->state_ctx);
    s->state_ctx = nullptr;
    s->ssm_states.clear();
    s->conv_hists.clear();
    s->kv_k.clear();
    s->kv_v.clear();
    s->snapshots.clear();
}

static void save(const td_seq * s, td_seq::Saved & to) {
    const std::vector<ggml_tensor *> state = running_state(s);
    to.data.resize(state.size());
    for (size_t i = 0; i < state.size(); ++i) {
        to.data[i].resize(ggml_nbytes(state[i]));
        state_read(state[i], to.data[i].data());
    }
    to.position = s->position;
}
static void restore(td_seq * s, const td_seq::Saved & from) {
    const std::vector<ggml_tensor *> state = running_state(s);
    for (size_t i = 0; i < state.size(); ++i) state_write(state[i], from.data[i].data());
    s->position = from.position;
}

// The state at this position, once. The words up to here must stand.
static void snapshot_if_due(td_engine * e, td_seq * s) {
    if (s->max_snapshots <= 0 || s->position == 0 || s->position % e->snapshot_block != 0) return;
    if (!s->snapshots.empty() && s->snapshots.back().position == s->position) return;
    s->snapshots.emplace_back();
    save(s, s->snapshots.back());
    if ((int) s->snapshots.size() > s->max_snapshots) s->snapshots.erase(s->snapshots.begin());
}

// ---------------------------------------------------------------- graph
static bool trace_wanted(const ggml_tensor * t) {
    const char * name = ggml_get_name(t);
    return name && (!std::strncmp(name, "l_out-", 6) ||
                    !std::strcmp(name, "result_norm") || !std::strcmp(name, "result_output"));
}

static void trace_tensor(const ggml_tensor * t, int pos, int nt) {
    if (!trace_wanted(t)) return;
    const bool host = t->buffer && ggml_backend_buffer_is_host(t->buffer);
    std::vector<unsigned char> storage;
    const void * data = t->data;
    if (!host) {
        storage.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, storage.data(), 0, storage.size());
        data = storage.data();
    }
    std::fprintf(stderr, "LIBTRACE pos=%d nt=%d name=%s type=%s ne=%ld,%ld,%ld,%ld nb=%zu,%zu,%zu,%zu",
        pos, nt, ggml_get_name(t), ggml_type_name(t->type),
        (long)t->ne[0], (long)t->ne[1], (long)t->ne[2], (long)t->ne[3],
        t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
    if (t->type == GGML_TYPE_F32 && data) {
        const float * values = static_cast<const float *>(data);
        const size_t n = (size_t) ggml_nelements(t);
        std::fprintf(stderr, " values=");
        for (size_t i = 0; i < n; ++i) std::fprintf(stderr, "%.9g,", values[i]);
    }
    std::fprintf(stderr, "\n");
}

static ggml_tensor * build_attn(td_engine * e, td_seq * s, GraphCtx & gc,
                                const LayerWeights & l, ggml_tensor * q, ggml_tensor * k,
                                ggml_tensor * v, int cache_id, int pos, int nt) {
    struct ggml_context * ctx0 = gc.ctx0;
    const int hd = e->hp.head_dim, nh = e->hp.n_head, nhk = e->hp.n_head_kv;
    // write k and v into the cache at pos..pos+nt-1
    if (std::getenv("TD_DEBUG")) std::fprintf(stderr, "KV k view: ne=%ld,%ld nb1=%zu offs=%zu src_ne=%ld,%ld src_nb1=%zu src_nbytes=%zu\n",
        (long)(nhk*hd), (long)nt, s->kv_k[cache_id]->nb[1], (size_t) pos * s->kv_k[cache_id]->nb[1],
        (long)s->kv_k[cache_id]->ne[0], (long)s->kv_k[cache_id]->ne[1], s->kv_k[cache_id]->nb[1],
        ggml_nbytes(s->kv_k[cache_id]));
    ggml_tensor * k_dst = ggml_view_2d(ctx0, s->kv_k[cache_id], nhk * hd, nt,
                                       s->kv_k[cache_id]->nb[1], (size_t) pos * s->kv_k[cache_id]->nb[1]);
    ggml_build_forward_expand(gc.gf, ggml_cpy(ctx0, ggml_reshape_2d(ctx0, k, nhk * hd, nt), k_dst));
    ggml_tensor * v_cache = s->kv_v[cache_id];
    ggml_tensor * v_dst = ggml_view_2d(ctx0, v_cache, nt, nhk * hd, v_cache->nb[1], (size_t) pos * v_cache->nb[0]);
    ggml_build_forward_expand(gc.gf, ggml_cpy(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, v, nhk * hd, nt)), v_dst));
    const int64_t w = gc.cells;
    // K lies as [hd*nhk, pos] row-major: head stride hd*4, position stride nhk*hd*4. V lies turned, one row of
    // positions per channel, so that no pass has to turn the whole cache again.
    const size_t hd_step = (size_t) hd * ggml_element_size(s->kv_k[cache_id]);
    const size_t pos_step = (size_t) (nhk * hd) * ggml_element_size(s->kv_k[cache_id]);
    ggml_tensor * k_pre = ggml_view_4d(ctx0, s->kv_k[cache_id], hd, nhk, w, 1,
                                       hd_step, pos_step, 0, 0);
    ggml_tensor * v_pre = ggml_view_3d(ctx0, v_cache, w, hd, nhk, v_cache->nb[1], hd * v_cache->nb[1], 0);
    k_pre = ggml_permute(ctx0, k_pre, 0, 2, 1, 3);
    // Explicit softmax attention, as the reference computes it (flash_attn is DISABLED there). Flash attention with
    // the F16 mask drifted on prefill and went NaN from decode step 3 against the reference's F32 softmax path.
    // The softmax takes the scale and the mask in the same step.
    ggml_tensor * mask = nullptr;
    if (nt == 1 && e->kv_pad <= 0) {
        // One word sees every cell, so there is nothing to mask, and the queries that share a key head go through
        // K side by side instead of reading it once each: [hd, nh/nhk, nhk].
        q = ggml_reshape_3d(ctx0, q, hd, nh / nhk, nhk);
    } else {
        // One F32 causal mask shared by every attention layer of the pass: it depends only on pos and nt, and
        // run_chunk fills the one in gc.mask after the graph allocator has placed it. A mask of its own per layer
        // left all but the last with whatever was in memory.
        q = ggml_permute(ctx0, q, 0, 2, 1, 3);
        if (!gc.mask) {
            gc.mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, w, nt);
            ggml_set_input(gc.mask);
            gc.mask_pos = pos;
            gc.mask_nt = nt;
        }
        mask = gc.mask;
    }
    ggml_tensor * scores = ggml_mul_mat(ctx0, k_pre, q);
    ggml_tensor * attn = ggml_soft_max_ext(ctx0, scores, mask, 1.0f / std::sqrt((float) hd), 0.0f);
    // v_pre is [w, hd, nhk] and attn [w, .., ..] like the scores: mul_mat contracts over the positions.
    ggml_tensor * out = ggml_mul_mat(ctx0, v_pre, attn);
    if (nt > 1) out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3));  // one word lies in order already
    out = ggml_reshape_2d(ctx0, out, hd * nh, nt);
    return linear_weight(ctx0, l.wo, out, nullptr);
}

static ggml_tensor * build_gdp(td_engine * e, td_seq * s, GraphCtx & gc,
                               const LayerWeights & l, ggml_tensor * cur, int il, int nt) {
    struct ggml_context * ctx0 = gc.ctx0;
    const HParams & hp = e->hp;
    const int64_t sk = hp.ssm_d_state, hk = hp.ssm_n_group, hv = hp.ssm_dt_rank;
    const int64_t sv = hp.ssm_d_inner / hv, m = hp.ssm_n_householder;
    const int64_t kd = sk * hk, vd = sv * hv;
    const int64_t ns = 1;

    ggml_tensor * q = linear_weight(ctx0, l.wq, cur, nullptr);
    ggml_tensor * k = linear_weight(ctx0, l.wk, cur, nullptr);
    ggml_tensor * v = linear_weight(ctx0, l.wv, cur, nullptr);
    ggml_tensor * z = linear_weight(ctx0, l.wqkv_gate, cur, nullptr);
    // The causal convolution over v, k and q, with the last d_conv-1 inputs from the sequence state. The reference
    // joins the three, convolves once and cuts the result apart again; each channel stands alone, so taking the
    // three parts one by one gives the same numbers and leaves out the copies.
    int64_t channel = 0;
    auto conv = [&](ggml_tensor * x, int64_t count) {
        const int64_t d = hp.ssm_d_conv;
        ggml_tensor * whole = s->conv_hists[il];
        ggml_tensor * hist = ggml_view_2d(ctx0, whole, d - 1, count, whole->nb[1], channel * whole->nb[1]);
        ggml_tensor * taps = ggml_view_2d(ctx0, l.ssm_conv1d, d, count, l.ssm_conv1d->nb[1], channel * l.ssm_conv1d->nb[1]);
        channel += count;
        ggml_tensor * in = ggml_concat(ctx0, hist, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, x, count, nt)), 0);
        ggml_tensor * out = ggml_silu(ctx0, ggml_ssm_conv(ctx0, in, taps));
        ggml_tensor * tail = ggml_view_2d(ctx0, in, d - 1, count, in->nb[1], ggml_row_size(in->type, nt));
        ggml_build_forward_expand(gc.gf, ggml_cpy(ctx0, tail, hist));
        return out;
    };
    v = ggml_reshape_4d(ctx0, conv(v, m * vd), sv, hv, m * nt, ns);
    k = ggml_reshape_4d(ctx0, conv(k, m * kd), sk, hk, m * nt, ns);
    q = ggml_reshape_4d(ctx0, conv(q, kd), sk, hk, nt, ns);
    k = l2_norm(ctx0, k, 1e-6f);
    q = l2_norm(ctx0, q, 1e-6f);
    q = ggml_reshape_4d(ctx0, q, kd, 1, nt, ns);
    q = ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, q, kd, m, nt, ns), sk, hk, m * nt, ns);
    auto repeat_heads = [&](ggml_tensor * x) {
        x = ggml_reshape_4d(ctx0, x, sk, 1, hk, m * nt * ns);
        return ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, x, sk, hv / hk, hk, m * nt * ns), sk, hv, m * nt, ns);
    };
    q = repeat_heads(q);
    k = repeat_heads(k);

    ggml_tensor * a = ggml_add(ctx0, linear_weight(ctx0, l.ssm_alpha, cur, nullptr), l.ssm_dt);
    ggml_tensor * g = ggml_mul(ctx0, ggml_softplus(ctx0, a), l.ssm_a);
    g = ggml_reshape_4d(ctx0, g, hv, 1, nt, ns);
    g = ggml_reshape_4d(ctx0, ggml_pad(ctx0, g, 0, m - 1, 0, 0), 1, hv, m * nt, ns);
    ggml_tensor * b = ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, linear_weight(ctx0, l.ssm_beta, cur, nullptr)),
                                      1, hv, m * nt, ns);
    ggml_tensor * state = ggml_reshape_4d(ctx0, s->ssm_states[il], sk, sv, hv, ns);

    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, state,
                                                    nullptr, nullptr, nullptr, nullptr, false);
    // result's token axis is folded by the householder count: m * nt.
    ggml_tensor * out = ggml_view_4d(ctx0, result, sv, hv, m * nt, ns,
        ggml_row_size(result->type, sv), ggml_row_size(result->type, sv * hv),
        ggml_row_size(result->type, sv * hv * m * nt), 0);
    ggml_tensor * new_state = ggml_view_4d(ctx0, result, sk, sv, hv, ns,
        ggml_row_size(result->type, sk), ggml_row_size(result->type, sk * sv),
        ggml_row_size(result->type, sk * sv * hv),
        ggml_row_size(result->type, sv * hv * m * nt * ns));
    {
        if (std::getenv("TD_DEBUG")) std::fprintf(stderr, "dst2 view: ne=%ld,1 nb1=%zu src_ne=%ld,%ld,%ld,%ld src_nb=[%zu,%zu,%zu,%zu] src_nbytes=%zu\n",
            (long)(sk*sv*hv), new_state->nb[1],
            (long)new_state->ne[0], (long)new_state->ne[1], (long)new_state->ne[2], (long)new_state->ne[3],
            new_state->nb[0], new_state->nb[1], new_state->nb[2], new_state->nb[3], ggml_nbytes(new_state));
        ggml_tensor * dst2 = ggml_view_2d(ctx0, new_state, sk * sv * hv, 1, new_state->nb[1], 0);
        ggml_build_forward_expand(gc.gf, ggml_cpy(ctx0, dst2, s->ssm_states[il]));
    }
    out = ggml_view_4d(ctx0, out, sv, hv, nt, ns, out->nb[1], m * out->nb[2], out->nb[3],
                       (size_t) (m - 1) * out->nb[2]);
    out = nt == 1 ? ggml_reshape_2d(ctx0, out, vd, nt) : ggml_cont_2d(ctx0, out, vd, nt);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, z));
    out = ggml_reshape_3d(ctx0, out, vd / hk, hk, nt);
    out = ggml_rms_norm(ctx0, out, hp.rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, vd, nt), l.ssm_norm);
    return linear_weight(ctx0, l.ssm_out, out, nullptr);
}

static ggml_tensor * build_layer(td_engine * e, td_seq * s, GraphCtx & gc,
                                 ggml_tensor * cur, const CondUse * cu, int il, int pos, int nt) {
    struct ggml_context * ctx0 = gc.ctx0;
    const HParams & hp = e->hp;
    const int p = physical_of(hp, s->loops, il);
    const LayerWeights & l = e->layers[(size_t) p];
    ggml_tensor * residual = cur;
    cur = rms_weighted(ctx0, cur, l.attn_norm, hp.rms_eps);
    ggml_tensor * gate = nullptr;
    if (cu) {
        // The conditioning matmuls are cached (token-invariant); the graph keeps the
        // same downstream ops on the same shapes as before.
        cur = ggml_add(ctx0, ggml_mul(ctx0, cur, cu->gamma), cu->beta);
        gate = cu->gate;
        if (l.adapter_down) {
            ggml_tensor * adapter = ggml_mul(ctx0, linear_weight(ctx0, l.adapter_down, cur, nullptr),
                                             cu->agate);
            cur = ggml_add(ctx0, cur, linear_weight(ctx0, l.adapter_up, adapter, nullptr));
        }
    }
    switch (hp.pattern[(size_t) p]) {
        case '-': {
            ggml_tensor * h = linear_weight(ctx0, l.ffn_up, cur, nullptr);
            cur = linear_weight(ctx0, l.ffn_down, ggml_sqr(ctx0, ggml_relu(ctx0, h)), nullptr);
            break;
        }
        case '*': {
            ggml_tensor * q = ggml_reshape_3d(ctx0, linear_weight(ctx0, l.wq, cur, nullptr),
                                              hp.head_dim, hp.n_head, nt);
            ggml_tensor * k = ggml_reshape_3d(ctx0, linear_weight(ctx0, l.wk, cur, nullptr),
                                              hp.head_dim, hp.n_head_kv, nt);
            ggml_tensor * vv = ggml_reshape_3d(ctx0, linear_weight(ctx0, l.wv, cur, nullptr),
                                               hp.head_dim, hp.n_head_kv, nt);
            cur = build_attn(e, s, gc, l, q, k, vv, cache_layer_of(hp, s->loops, il), pos, nt);
            break;
        }
        case 'M':
            cur = build_gdp(e, s, gc, l, cur, il, nt);
            break;
    }
    if (gate) cur = ggml_mul(ctx0, cur, gate);
    cur = ggml_add(ctx0, residual, cur);
    if (std::getenv("TD_TRACE")) ggml_format_name(cur, "l_out-%d", il);
    return cur;
}

// ---------------------------------------------------------------- loading
// The file is mapped, not read: its pages are the weights, so opening never holds the model twice. It must stay as it
// is while the engine is open: a page that is gone later (file shortened, disk removed) stops the process.
static bool map_file(td_engine * e, const char * path, char * err, int err_len) {
#ifdef _WIN32  // neither compiled nor tested yet
    std::FILE * f = std::fopen(path, "rb");
    if (!f) { set_err(err, err_len, "cannot open GGUF file"); return false; }
    _fseeki64(f, 0, SEEK_END);
    const long long sz = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); set_err(err, err_len, "empty GGUF file"); return false; }
    e->file = (unsigned char *) _aligned_malloc((size_t) sz, 4096);
    const bool ok = e->file && std::fread(e->file, 1, (size_t) sz, f) == (size_t) sz;
    std::fclose(f);
    if (!ok) { set_err(err, err_len, "cannot read the GGUF file into memory"); return false; }
    e->file_size = (size_t) sz;
#else
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { set_err(err, err_len, "cannot open GGUF file"); return false; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); set_err(err, err_len, "empty GGUF file"); return false; }
    void * p = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        set_err(err, err_len, "the model file cannot be mapped into memory: copy it to an ordinary local disk");
        return false;
    }
    e->file = (unsigned char *) p;
    e->file_size = (size_t) st.st_size;
    madvise(p, e->file_size, MADV_WILLNEED);
#endif
    return true;
}
static void unmap_file(td_engine * e) {
    if (!e->file) return;
#ifdef _WIN32
    _aligned_free(e->file);
#else
    munmap(e->file, e->file_size);
#endif
    e->file = nullptr;
}

static bool load_weights(td_engine * e, struct gguf_context * gctx, char * err, int err_len) {
    const size_t base = gguf_get_data_offset(gctx);
    const int64_t n = gguf_get_n_tensors(gctx);
    e->weights_ctx = ggml_init({ (size_t) n * ggml_tensor_overhead(), nullptr, true });
    if (!e->weights_ctx) { set_err(err, err_len, "weights context allocation failed"); return false; }
    size_t largest = 0;
    for (int64_t i = 0; i < n; ++i) {
        const size_t off = base + gguf_get_tensor_offset(gctx, i), size = gguf_get_tensor_size(gctx, i);
        if (off > e->file_size || size > e->file_size - off) {
            set_err(err, err_len, "the model file is too short: its end is missing, copy it again");
            return false;
        }
        largest = std::max(largest, size);
    }
    if (e->use_metal) {
        // Flagged WEIGHTS so the scheduler knows where the weights live.
        e->weights_buf = ggml_backend_dev_buffer_from_host_ptr(e->metal_dev, e->file, e->file_size, largest);
        if (!e->weights_buf) { set_err(err, err_len, "Metal cannot use the mapped file"); return false; }
        ggml_backend_buffer_set_usage(e->weights_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    for (int64_t i = 0; i < n; ++i) {
        ggml_tensor * t = ggml_new_tensor(e->weights_ctx, gguf_get_tensor_type(gctx, i), 4, gguf_get_tensor_ne(gctx, i));
        if (!t) { set_err(err, err_len, "weight tensor allocation failed"); return false; }
        unsigned char * data = e->file + base + gguf_get_tensor_offset(gctx, i);
        if (!e->use_metal) {
            t->data = data;
        } else if (ggml_backend_tensor_alloc(e->weights_buf, t, data) != GGML_STATUS_SUCCESS) {
            set_err(err, err_len, "weight tensor placement failed");
            return false;
        }
        e->w[gguf_get_tensor_name(gctx, i)] = t;
    }
    return true;
}

// Finds every weight by its name. The shapes follow from the metadata; where they do not, the file is damaged, and ggml
// would stop the process while building the first graph.
static bool bind_weights(td_engine * e, char * err, int err_len) {
    const HParams & hp = e->hp;
    const int64_t n = hp.n_embd, nc = hp.n_cond, hv = hp.ssm_dt_rank, m = hp.ssm_n_householder;
    const int64_t kd = (int64_t) hp.ssm_d_state * hp.ssm_n_group, vd = hp.ssm_d_inner / hv * hv;
    bool ok = true;  // the message names the first tensor that is wrong
    auto mat = [&](const std::string & name, int64_t in, int64_t out) -> ggml_tensor * {
        if (!ok) return nullptr;
        const auto it = e->w.find(name);
        ok = it != e->w.end();
        if (!ok) { set_err(err, err_len, ("missing tensor " + name).c_str()); return nullptr; }
        ggml_tensor * t = it->second;
        ok = t->ne[0] == in && t->ne[1] == out && t->ne[2] == 1 && t->ne[3] == 1;
        if (!ok) set_err(err, err_len, ("wrong shape of tensor " + name).c_str());
        return t;
    };
    auto plain = [&](const std::string & name, int64_t in, int64_t out) {  // not through a matrix product: F32 only
        ggml_tensor * t = mat(name, in, out);
        if (ok && t->type != GGML_TYPE_F32) { ok = false; set_err(err, err_len, ("wrong type of tensor " + name).c_str()); }
        return t;
    };
    auto linear = [&](const std::string & base, int64_t in, int64_t out) {
        Linear l;
        l.weight = mat(base + ".weight", in, out);
        l.bias = plain(base + ".bias", out, 1);
        return l;
    };
    e->tok_embd = mat("token_embd.weight", n, hp.n_vocab);
    e->output = e->w.count("output.weight") ? mat("output.weight", n, hp.n_vocab) : e->tok_embd;
    e->output_norm = plain("output_norm.weight", n, 1);
    e->cond_up = linear("loop_cond_up", 2 * nc, nc);
    e->cond_down = linear("loop_cond_down", nc, nc);
    e->entry_gamma = linear("loop_entry_gamma", nc, n);
    e->entry_beta = linear("loop_entry_beta", nc, n);
    e->entry_norm = plain("loop_entry_norm.weight", n, 1);
    e->exit_gate = linear("loop_exit_gate", nc, n);
    e->state_update = linear("state_update", n, n);
    e->state_alpha = plain("state_alpha.weight", n, 1);
    if (hp.input_mixing) e->input_mix = linear("loop_input_mix", nc, n);
    e->layers.assign((size_t) hp.n_layer_phys(), {});
    for (int p = 0; p < hp.n_layer_phys(); ++p) {
        const std::string prefix = "blk." + std::to_string(p) + ".";
        LayerWeights & l = e->layers[(size_t) p];
        l.attn_norm = plain(prefix + "attn_norm.weight", n, 1);
        switch (hp.pattern[(size_t) p]) {
            case '-':
                l.ffn_up = mat(prefix + "ffn_up.weight", n, hp.n_ff);
                l.ffn_down = mat(prefix + "ffn_down.weight", hp.n_ff, n);
                break;
            case '*': {
                const int64_t q = (int64_t) hp.head_dim * hp.n_head, kv = (int64_t) hp.head_dim * hp.n_head_kv;
                l.wq = mat(prefix + "attn_q.weight", n, q);
                l.wk = mat(prefix + "attn_k.weight", n, kv);
                l.wv = mat(prefix + "attn_v.weight", n, kv);
                l.wo = mat(prefix + "attn_output.weight", q, n);
                break;
            }
            case 'M':
                l.wq = mat(prefix + "attn_q.weight", n, kd);
                l.wk = mat(prefix + "attn_k.weight", n, m * kd);
                l.wv = mat(prefix + "attn_v.weight", n, m * vd);
                l.wqkv_gate = mat(prefix + "attn_gate.weight", n, vd);
                l.ssm_alpha = mat(prefix + "ssm_alpha.weight", n, hv);
                l.ssm_beta = mat(prefix + "ssm_beta.weight", n, m * hv);
                l.ssm_a = plain(prefix + "ssm_a", hv, 1);
                l.ssm_dt = plain(prefix + "ssm_dt.bias", hv, 1);
                l.ssm_conv1d = plain(prefix + "ssm_conv1d.weight", hp.ssm_d_conv, m * vd + (m + 1) * kd);
                l.ssm_norm = plain(prefix + "ssm_norm.weight", vd, 1);
                l.ssm_out = mat(prefix + "ssm_out.weight", vd, n);
                break;
        }
        if (p >= hp.n_input) {
            l.loop_gamma = linear(prefix + "loop_gamma", nc, n);
            l.loop_beta = linear(prefix + "loop_beta", nc, n);
            l.loop_gate = linear(prefix + "loop_gate", nc, n);
            if (hp.adapter_rank > 0) {
                l.adapter_gate = linear(prefix + "loop_adapter_gate", nc, hp.adapter_rank);
                l.adapter_up = mat(prefix + "loop_adapter_up.weight", hp.adapter_rank, n);
                l.adapter_down = mat(prefix + "loop_adapter_down.weight", n, hp.adapter_rank);
            }
        }
    }
    return ok;
}

// Build every cached conditioning vector for every L in 1..max_loops, once, here at
// td_open. Each vector is the very op sequence run_chunk used to build in its
// per-chunk graph - build_condition plus lin() for each conditioning matmul - on the
// same weight tensors and the same shapes, computed with the engine's thread count, so the floats are bit-identical to what the graph
// computed before. The vectors are copied into a context owned by the engine
// (cond_ctxs), never a per-chunk arena, and live until td_close; the pool they were
// computed in is freed at once.
static bool build_cond_cache(td_engine * e, char * err, int err_len) {
    const HParams & hp = e->hp;
    const bool adapter = hp.adapter_rank > 0;
    const int vecs = adapter ? 4 : 3;  // cached vectors per conditioned layer per k
    // Upper bound on the largest vector dimension anywhere in the cached graph, read from
    // the weights bind_weights already loaded: every conditioning linear's output dim is its
    // weight's ne[0]; build_condition's intermediates are at most 2*n_cond (the two concats)
    // and n_cond/2 (arange/scale/exp/cos/sin). No tensor this graph creates can exceed max_dim.
    size_t max_dim = (size_t) hp.n_embd;
    auto wdim = [](const Linear & l) -> size_t { return l.weight ? (size_t) l.weight->ne[0] : 0; };
    max_dim = std::max(max_dim, wdim(e->cond_up));
    max_dim = std::max(max_dim, wdim(e->cond_down));
    max_dim = std::max(max_dim, wdim(e->entry_gamma));
    max_dim = std::max(max_dim, wdim(e->entry_beta));
    max_dim = std::max(max_dim, wdim(e->exit_gate));
    if (hp.input_mixing) max_dim = std::max(max_dim, wdim(e->input_mix));
    for (int p = hp.n_input; p < hp.n_layer_phys(); ++p) {
        const LayerWeights & lw = e->layers[(size_t) p];
        max_dim = std::max(max_dim, wdim(lw.loop_gamma));
        max_dim = std::max(max_dim, wdim(lw.loop_beta));
        max_dim = std::max(max_dim, wdim(lw.loop_gate));
        max_dim = std::max(max_dim, wdim(lw.adapter_gate));
    }
    max_dim = std::max(max_dim, (size_t) 2 * hp.n_cond);
    e->cond_cache.clear();
    for (int L = 1; L <= hp.max_loops; ++L) {
        const float budget = std::min(L, hp.max_loops) / (float) hp.max_loops;
        // Node accounting: build_condition is 17 nodes per k (arange, scale, exp,
        // 2x [scale, cos, sin, concat], concat, mul_mat, add, silu, mul_mat, add);
        // entry/exit conditioning is 8 nodes per k (6 without input mixing); every
        // cached lin() is 2 nodes (mul_mat + add), and a scale or a gate one more (its 1 +).
        const int n_nodes = L * 17 + L * (hp.input_mixing ? 10 : 8)
                          + (hp.n_recurrent * L + hp.n_output) * (2 * vecs + 2);
        // Arena bound: each of the n_nodes nodes makes exactly one output tensor (every
        // conditioning lin carries a bias, so lin() is mul_mat + add), each tensor is a
        // vector of at most max_dim floats, and ggml bills ggml_tensor_overhead() + data
        // per tensor object. n_nodes*per_tensor + the graph + 1 MiB slack is an upper bound
        // on real use, so the pool cannot run out. The previous per-term byte count omitted
        // the mul_mat temp each lin() leaves in the pool and aborted on the real model
        // (ggml.c: "not enough space in the context's memory pool").
        const size_t per_tensor = max_dim * 4 + ggml_tensor_overhead() + 64;
        const size_t size = (size_t) n_nodes * per_tensor
                          + ggml_graph_overhead_custom((size_t) n_nodes + 8, false)
                          + (1u << 20);
        const std::unique_ptr<ggml_context, decltype(&ggml_free)> pool(ggml_init({ size, nullptr, false }), ggml_free);
        struct ggml_context * ctx = pool.get();
        if (!ctx) { set_err(err, err_len, "conditioning cache context allocation failed"); return false; }
        struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, (size_t) n_nodes + 8, false);
        if (!gf) { set_err(err, err_len, "conditioning cache graph allocation failed"); return false; }

        CondCache cc;
        cc.layers.assign((size_t) hp.n_layer_phys(), LoopCondVecs());
        std::vector<ggml_tensor *> finals;
        auto one_plus = [ctx](ggml_tensor * t) { return ggml_scale_bias(ctx, t, 1.0f, 1.0f); };
        for (int k = 0; k < L; ++k) {
            ggml_tensor * c = build_condition(ctx, *e, (k + 1) / (float) L, budget);
            if (!c) { set_err(err, err_len, "conditioning cache allocation failed"); return false; }
            cc.cond.push_back(c);
            finals.push_back(c);
            // Entry conditioning (used for k>0), input mixing's matmul and the exit
            // vector: all pure functions of the condition, so all cached. The scale_bias
            // and the products with the running value stay in the graph.
            ggml_tensor * es = one_plus(lin(ctx, e->entry_gamma, c));
            ggml_tensor * eb = lin(ctx, e->entry_beta, c);
            finals.push_back(es);
            finals.push_back(eb);
            cc.entry_scale.push_back(es);
            cc.entry_beta.push_back(eb);
            if (hp.input_mixing) {
                finals.push_back(lin(ctx, e->input_mix, c));
                cc.input_mix.push_back(finals.back());
            }
            finals.push_back(k == 0 ? one_plus(lin(ctx, e->exit_gate, c)) : lin(ctx, e->exit_gate, c));
            cc.exit_gate.push_back(finals.back());
        }
        for (int p = hp.n_input; p < hp.n_layer_phys(); ++p) {
            const LayerWeights & lw = e->layers[(size_t) p];
            const bool recurrent = p < hp.n_input + hp.n_recurrent;
            LoopCondVecs & lv = cc.layers[(size_t) p];
            // Recurrent layers are conditioned on every k; output layers only on the
            // last loop, so they cache a single entry built from condition[L-1].
            const int kn = recurrent ? L : 1;
            for (int j = 0; j < kn; ++j) {
                ggml_tensor * c = cc.cond[(size_t) (recurrent ? j : L - 1)];
                finals.push_back(one_plus(lin(ctx, lw.loop_gamma, c))); lv.gamma.push_back(finals.back());
                finals.push_back(lin(ctx, lw.loop_beta, c));  lv.beta.push_back(finals.back());
                finals.push_back(one_plus(lin(ctx, lw.loop_gate, c)));  lv.gate.push_back(finals.back());
                if (adapter) {
                    finals.push_back(lin(ctx, lw.adapter_gate, c)); lv.agate.push_back(finals.back());
                }
            }
        }
        // A null here means the context ran out of room: fail loudly, not in the graph.
        for (ggml_tensor * t : finals) {
            if (!t) { set_err(err, err_len, "conditioning cache allocation failed"); return false; }
        }
        for (ggml_tensor * t : finals) ggml_build_forward_expand(gf, t);
        const enum ggml_status st = compute_on_cpu(gf, e->n_threads);
        if (st != GGML_STATUS_SUCCESS) {
            set_err(err, err_len, "conditioning cache compute failed");
            return false;
        }
        // The cache tensors are the outputs of the conditioning graph: op nodes whose
        // src history ggml_build_forward_expand would drag into every chunk graph
        // (ggml_visit_parents_graph walks src[] unconditionally), dragging the whole
        // conditioning subgraph - down to its arange - along, and leaving the Metal
        // backend nothing to encode against. Materialize every cached vector as a plain
        // data tensor instead, exactly like the state and weight tensors: a new op-NONE
        // tensor in a context of its own, in one Metal buffer on the Metal path, the
        // computed bytes copied in. The chunk graph then sees leaves that already
        // have a home on the right backend, and the conditioning subgraph stays out of
        // it on every backend.
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> swaps;
        // The materialized copies get their own context, no_alloc exactly when Metal will
        // take them (the state and weight contexts do the same): with no_alloc the tensors
        // start without data, which is what the Metal buffer allocation requires; on the
        // CPU path the pool data is memcpy'd into.
        size_t msize = 0;
        for (ggml_tensor * t : finals) {
            msize += ggml_nbytes(t) + ggml_tensor_overhead() + 64;
        }
        struct ggml_context * mctx = ggml_init({ msize, nullptr, e->use_metal });
        if (!mctx) {
            set_err(err, err_len, "conditioning cache materialization context allocation failed");
            return false;
        }
        e->cond_ctxs.push_back(mctx);
        for (ggml_tensor * t : finals) {
            ggml_tensor * nt = ggml_new_tensor(mctx, t->type, ggml_n_dims(t), t->ne);
            if (!nt) {
                set_err(err, err_len, "conditioning cache materialization failed");
                return false;
            }
            swaps.emplace_back(t, nt);
        }
        if (e->use_metal) {
            ggml_backend_buffer_t b =
                ggml_backend_alloc_ctx_tensors_from_buft(mctx, ggml_backend_dev_buffer_type(e->metal_dev));
            if (!b) {
                set_err(err, err_len, "conditioning cache Metal buffer allocation failed");
                return false;
            }
            e->cond_bufs.push_back(b);
        }
        for (auto & kv : swaps) state_write(kv.second, kv.first->data);
        auto rep = [&swaps](ggml_tensor * & slot) {
            for (const auto & kv : swaps) {
                if (kv.first == slot) { slot = kv.second; return; }
            }
        };
        for (ggml_tensor * & c : cc.cond) rep(c);
        for (ggml_tensor * & c : cc.entry_scale) rep(c);
        for (ggml_tensor * & c : cc.entry_beta) rep(c);
        for (ggml_tensor * & c : cc.input_mix) rep(c);
        for (ggml_tensor * & c : cc.exit_gate) rep(c);
        for (auto & lp : cc.layers) {
            for (ggml_tensor * & v : lp.gamma) rep(v);
            for (ggml_tensor * & v : lp.beta) rep(v);
            for (ggml_tensor * & v : lp.gate) rep(v);
            for (ggml_tensor * & v : lp.agate) rep(v);
        }
        e->cond_cache[L] = std::move(cc);
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------- API
extern "C" {

TD_API uint32_t td_abi_version(void) { return TD_ABI_VERSION; }

TD_API int td_open(const char * gguf_path, td_backend backend, int n_threads,
                   int max_ctx, int snapshot_block, td_engine ** out,
                   char * err, int err_len) {
    if (!gguf_path || !out) { set_err(err, err_len, "td_open: null argument"); return -1; }
    if (backend != TD_BACKEND_CPU && backend != TD_BACKEND_AUTO && backend != TD_BACKEND_METAL) {
        set_err(err, err_len, "td_open: only CPU/AUTO/METAL backends are implemented in this build");
        return -1;
    }
    if (n_threads < 1) n_threads = 1;
    if (max_ctx < 1 || snapshot_block < 1) { set_err(err, err_len, "td_open: max_ctx/snapshot_block must be >= 1"); return -1; }
    std::unique_ptr<td_engine, decltype(&td_close)> opened(new td_engine(), td_close);
    td_engine * e = opened.get();
    if (!map_file(e, gguf_path, err, err_len)) return -1;
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
        gguf_init_from_buffer(e->file, e->file_size, { true, nullptr }), gguf_free);
    struct gguf_context * gctx = meta.get();
    if (!gctx) { set_err(err, err_len, "not a GGUF file, or its beginning is damaged or cut off"); return -1; }
    std::string arch;
    if (!meta_req_str(gctx, "general.architecture", &arch)) {
        set_err(err, err_len, "GGUF has no general.architecture");
        return -1;
    }
    auto get_u32 = [&](const char * suffix, uint32_t * v) {
        return meta_req_u32(gctx, arch_key(arch, suffix), v);
    };
    HParams hp;
    uint32_t v;
    bool ok = get_u32("embedding_length", &v) && (hp.n_embd = (int) v, true);
    ok = ok && get_u32("block_count", &v) && (hp.n_output = (int) v, true);  // placeholder, fixed below
    if (!get_u32("input_layer_count", &v)) ok = false; else hp.n_input = (int) v;
    if (!get_u32("recurrent_layer_count", &v)) ok = false; else hp.n_recurrent = (int) v;
    if (!get_u32("output_layer_count", &v)) ok = false; else hp.n_output = (int) v;
    if (!get_u32("num_loops", &v)) ok = false; else hp.n_loops = (int) v;
    if (!meta_req_u32_opt(gctx, arch_key(arch, "loop_conditioning.max_loops"), (uint32_t) hp.n_loops, &v)) ok = false;
    else hp.max_loops = (int) v;
    if (!get_u32("loop_conditioning.hidden_size", &v)) ok = false; else hp.n_cond = (int) v;
    if (!meta_req_u32_opt(gctx, arch_key(arch, "loop_adapter_rank"), 0, &v)) ok = false;
    else hp.adapter_rank = (int) v;
    if (const int64_t id = meta_find(gctx, arch_key(arch, "loop_input_mixing"), GGUF_TYPE_BOOL); id >= 0)
        hp.input_mixing = gguf_get_val_bool(gctx, id);
    if (!get_u32("attention.head_count", &v)) ok = false; else hp.n_head = (int) v;
    if (!get_u32("attention.head_count_kv", &v)) ok = false; else hp.n_head_kv = (int) v;
    if (!meta_req_u32_opt(gctx, arch_key(arch, "attention.key_length"), 0, &v)) ok = false;
    else hp.head_dim = v ? (int) v : hp.n_embd / (hp.n_head ? hp.n_head : 1);
    if (!get_u32("feed_forward_length", &v)) ok = false; else hp.n_ff = (int) v;
    if (!get_u32("ssm.conv_kernel", &v)) ok = false; else hp.ssm_d_conv = (int) v;
    if (!get_u32("ssm.inner_size", &v)) ok = false; else hp.ssm_d_inner = (int) v;
    if (!get_u32("ssm.state_size", &v)) ok = false; else hp.ssm_d_state = (int) v;
    if (!get_u32("ssm.time_step_rank", &v)) ok = false; else hp.ssm_dt_rank = (int) v;
    if (!get_u32("ssm.group_count", &v)) ok = false; else hp.ssm_n_group = (int) v;
    if (!get_u32("ssm.householder_count", &v)) ok = false; else hp.ssm_n_householder = (int) v;
    if (!meta_req_f32(gctx, arch_key(arch, "attention.layer_norm_rms_epsilon"), &hp.rms_eps)) ok = false;
    if (!meta_req_str(gctx, arch_key(arch, "layer_pattern"), &hp.pattern)) ok = false;
    if (!meta_req_u32_opt(gctx, arch_key(arch, "vocab_size"), 0, &v)) ok = false;
    else if (v > 0) hp.n_vocab = (int) v;
    {
        const int64_t id = meta_find(gctx, "tokenizer.ggml.tokens", GGUF_TYPE_ARRAY);
        if (id >= 0) hp.n_vocab = (int) gguf_get_arr_n(gctx, id);
    }
    if (!ok) {
        set_err(err, err_len, "GGUF is not a Dory 2.0 model (missing metadata)");
        return -1;
    }
    if (arch != "dory2") {
        set_err(err, err_len, "GGUF architecture is not dory2");
        return -1;
    }
    if ((int) hp.pattern.size() != hp.n_layer_phys() ||
        hp.pattern.find_first_not_of("M*-") != std::string::npos ||
        hp.n_input < 0 || hp.n_recurrent < 0 || hp.n_output < 0 || hp.n_loops < 1 ||
        hp.max_loops < hp.n_loops || hp.max_loops > 64 ||  // td_open prepares every loop count up to max_loops
        hp.n_embd <= 0 || hp.n_ff <= 0 || hp.n_cond <= 0 || hp.n_cond % 4 != 0 || hp.adapter_rank < 0 ||
        hp.head_dim <= 0 || hp.n_head_kv <= 0 || hp.n_head <= 0 || hp.n_head % hp.n_head_kv != 0 || hp.n_vocab <= 0 ||
        hp.ssm_d_conv < 2 || hp.ssm_d_state <= 0 || hp.ssm_n_householder <= 0 || hp.ssm_n_group <= 0 ||
        hp.ssm_dt_rank <= 0 || hp.ssm_dt_rank % hp.ssm_n_group != 0 || hp.ssm_d_inner < hp.ssm_dt_rank) {
        set_err(err, err_len, "GGUF Dory metadata is inconsistent");
        return -1;
    }
    {
        std::string mode;
        meta_req_str(gctx, arch_key(arch, "recurrent_kv_cache_mode"), &mode);
        hp.per_loop = mode != "last_loop";
    }

    e->hp = std::move(hp);
    e->architecture = arch;
    e->n_threads = n_threads;
    e->max_ctx = max_ctx;
    e->snapshot_block = snapshot_block;
    if (const char * kp = std::getenv("TD_KV_PAD")) e->kv_pad = std::atoi(kp);
    if (!init_metal(e, backend, err, err_len) || !load_weights(e, gctx, err, err_len) ||
        !bind_weights(e, err, err_len) || !build_cond_cache(e, err, err_len)) return -1;
    *out = opened.release();
    return 0;
}

TD_API void td_close(td_engine * e) {
    if (!e) return;
    while (!e->seqs.empty()) {
        td_seq * s = e->seqs.back();
        e->seqs.pop_back();
        free_state(s);
        delete s;
    }
    // The conditioning cache tensors live in these; nothing may run after td_close.
    for (ggml_backend_buffer_t b : e->cond_bufs) ggml_backend_buffer_free(b);
    e->cond_bufs.clear();
    for (ggml_context * c : e->cond_ctxs) ggml_free(c);
    e->cond_ctxs.clear();
    if (e->weights_ctx) ggml_free(e->weights_ctx);
    free_metal(e);
    unmap_file(e);
    delete e;
}

TD_API int td_get_info(td_engine * e, td_info * info) {
    if (!e || !info) return -1;
    info->vocab_size = e->hp.n_vocab;
    info->hidden_size = e->hp.n_embd;
    info->n_input_layers = e->hp.n_input;
    info->n_recurrent_layers = e->hp.n_recurrent;
    info->n_output_layers = e->hp.n_output;
    info->max_loops = e->hp.max_loops;
    info->cache_per_loop = e->hp.per_loop ? 1 : 0;
    info->state_bytes_per_seq = state_bytes_for(e->hp, e->hp.max_loops, e->max_ctx);
    info->snapshot_bytes_per_seq = state_bytes_for(e->hp, e->hp.max_loops, 0);  // no KV
    info->architecture = e->architecture.c_str();
    return 0;
}

TD_API int td_open_seq(td_engine * e, int loops, int max_snapshots, td_seq ** out,
                       char * err, int err_len) {
    if (!e || !out) { set_err(err, err_len, "td_open_seq: null argument"); return -1; }
    if (loops < 1 || loops > e->hp.max_loops) {
        set_err(err, err_len, "td_open_seq: loops outside 1..max_loops");
        return -1;
    }
    if (max_snapshots < 0) max_snapshots = 0;
    td_seq * s = new td_seq();
    s->eng = e;
    s->loops = loops;
    s->max_snapshots = max_snapshots;
    if (!make_state_ctx(e, loops, s, err, err_len)) { delete s; return -1; }
    e->seqs.push_back(s);
    *out = s;
    return 0;
}

static int detach_seq(td_engine * e, td_seq * s) {
    auto & vec = e->seqs;
    for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] == s) { vec.erase(vec.begin() + (long) i); return 0; }
    }
    return -1;
}

TD_API int td_drop_seq(td_seq * s, char * err, int err_len) {
    if (!s) return 0;
    if (s->busy.load() != 0) { set_err(err, err_len, "td_drop_seq: sequence is being worked on"); return -1; }
    if (detach_seq(s->eng, s) != 0) return -1;
    free_state(s);
    delete s;
    return 0;
}

TD_API int td_copy_seq(td_seq * src, td_seq ** dst, char * err, int err_len) {
    if (!src || !dst) { set_err(err, err_len, "td_copy_seq: null argument"); return -1; }
    if (src->busy.load() != 0) { set_err(err, err_len, "td_copy_seq: source is being worked on"); return -1; }
    td_engine * e = src->eng;
    td_seq * d = new td_seq();
    d->eng = e;
    d->loops = src->loops;
    d->position = src->position;
    d->max_snapshots = src->max_snapshots;      // the copy can not take back a try of the original
    if (!make_state_ctx(e, src->loops, d, err, err_len)) { delete d; return -1; }
    std::vector<unsigned char> tmp;
    auto copy = [&tmp](const ggml_tensor * from, ggml_tensor * to, size_t off, size_t n) {
        if (n == 0) return;
        tmp.resize(n);
        state_read(from, tmp.data(), off, n);
        state_write(to, tmp.data(), off, n);
    };
    const std::vector<ggml_tensor *> from = running_state(src), to = running_state(d);
    for (size_t i = 0; i < from.size(); ++i) copy(from[i], to[i], 0, ggml_nbytes(from[i]));
    for (const auto & p : src->kv_k) copy(p.second, d->kv_k[p.first], 0, (size_t) src->position * p.second->nb[1]);
    for (const auto & p : src->kv_v)
        for (int64_t i = 0; i < p.second->ne[1]; ++i)
            copy(p.second, d->kv_v[p.first], (size_t) i * p.second->nb[1], (size_t) src->position * p.second->nb[0]);
    d->snapshots = src->snapshots;
    e->seqs.push_back(d);
    *dst = d;
    return 0;
}

TD_API int td_reset_seq(td_seq * s, char * err, int err_len) {
    if (!s) return 0;
    if (s->busy.load() != 0) { set_err(err, err_len, "td_reset_seq: sequence is being worked on"); return -1; }
    clear_state(s);
    s->position = 0;
    s->snapshots.clear();
    s->mark.position = -1;
    return 0;
}

TD_API int td_truncate_seq(td_seq * s, int pos, int * reached, char * err, int err_len) {
    if (!s || !reached) { set_err(err, err_len, "td_truncate_seq: null argument"); return -1; }
    if (s->busy.load() != 0) { set_err(err, err_len, "td_truncate_seq: sequence is being worked on"); return -1; }
    if (pos < 0) pos = 0;
    s->mark.position = -1;
    if (pos >= s->position) { *reached = s->position; return 0; }
    // Snapshots behind the cut hold words that no longer stand.
    while (!s->snapshots.empty() && s->snapshots.back().position > pos) s->snapshots.pop_back();
    if (s->snapshots.empty()) {
        clear_state(s);
        s->position = 0;
    } else {
        restore(s, s->snapshots.back());
    }
    *reached = s->position;
    return 0;
}

namespace {

// The graph of one pass over nt words at pos, with KV views of `cells` positions. False when there is no memory for it.
static bool build_pass(td_engine * e, td_seq * s, int pos, int nt, int cells, bool all_rows, GraphCtx & gc) {
    // The plan grows with the layers and the loops (the real 4B model at 4 loops: about 7,700 nodes). The graph and
    // its tensors come from this pool even in no_alloc mode: room for each node, its views and its constants.
    const int n_virtual = e->hp.n_input + s->loops * e->hp.n_recurrent + e->hp.n_output;
    const size_t max_nodes = 1024 + (size_t) n_virtual * 160;
    struct ggml_context * ctx0 = ggml_init({ ggml_graph_overhead_custom(max_nodes, false) + 2 * max_nodes * ggml_tensor_overhead(), nullptr, true });
    if (!ctx0) return false;
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, max_nodes, false);
    gc = GraphCtx();
    gc.ctx0 = ctx0;
    gc.gf = gf;
    gc.cells = cells;
    ggml_tensor * ids = gc.ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, nt);
    ggml_set_input(ids);
    ggml_tensor * cur = ggml_get_rows(ctx0, e->tok_embd, ids);
    const int L = s->loops;
    // The conditioning depends only on L and the loop index k, so its vectors were
    // computed once at td_open (build_cond_cache) with the same ops; the graph
    // references them instead of rebuilding the matmuls per chunk.
    const CondCache & cc = e->cond_cache[(size_t) L];
    ggml_tensor * alpha = ggml_softplus(ctx0, e->state_alpha);
    int il = 0;
    for (int i = 0; i < e->hp.n_input; ++i) cur = build_layer(e, s, gc, cur, nullptr, il++, pos, nt);
    ggml_tensor * input_h = cur;
    ggml_tensor * state = cur;
    for (int k = 0; k < L; ++k) {
        ggml_tensor * loop_input = ggml_add(ctx0, state, input_h);
        cur = loop_input;
        if (k > 0) {
            cur = rms_weighted(ctx0, cur, e->entry_norm, e->hp.rms_eps);
            cur = ggml_add(ctx0, ggml_mul(ctx0, cur, cc.entry_scale[(size_t) k]),
                           cc.entry_beta[(size_t) k]);
            if (e->hp.input_mixing) {
                cur = ggml_add(ctx0, cur,
                    ggml_mul(ctx0, input_h, cc.input_mix[(size_t) k]));
            }
        }
        for (int i = 0; i < e->hp.n_recurrent; ++i) {
            const int p = physical_of(e->hp, L, il);
            const LoopCondVecs & lv = cc.layers[(size_t) p];
            CondUse cu;
            cu.gamma = lv.gamma[(size_t) k];
            cu.beta = lv.beta[(size_t) k];
            cu.gate = lv.gate[(size_t) k];
            if (e->hp.adapter_rank > 0) cu.agate = lv.agate[(size_t) k];
            cur = build_layer(e, s, gc, cur, &cu, il++, pos, nt);
        }
        ggml_tensor * beta = ggml_mul(ctx0,
            ggml_sigmoid(ctx0, lin(ctx0, e->state_update, loop_input)), alpha);
        ggml_tensor * new_state = ggml_add(ctx0, state,
            ggml_mul(ctx0, beta, ggml_sub(ctx0, cur, state)));
        state = ggml_add(ctx0, state, ggml_mul(ctx0, ggml_sub(ctx0, new_state, state), cc.exit_gate[(size_t) k]));
    }
    cur = state;
    for (int i = 0; i < e->hp.n_output; ++i) {
        const int p = physical_of(e->hp, L, il);
        const LoopCondVecs & lv = cc.layers[(size_t) p];  // single entry, from condition[L-1]
        CondUse cu;
        cu.gamma = lv.gamma[0];
        cu.beta = lv.beta[0];
        cu.gate = lv.gate[0];
        if (e->hp.adapter_rank > 0) cu.agate = lv.agate[0];
        cur = build_layer(e, s, gc, cur, &cu, il++, pos, nt);
    }
    // Only the rows somebody reads: the output matrix is the widest of the model.
    if (!all_rows && nt > 1) cur = ggml_view_2d(ctx0, cur, cur->ne[0], 1, cur->nb[1], (size_t) (nt - 1) * cur->nb[1]);
    cur = rms_weighted(ctx0, cur, e->output_norm, e->hp.rms_eps);
    if (std::getenv("TD_TRACE")) ggml_set_name(cur, "result_norm");
    ggml_tensor * logits = gc.logits = ggml_mul_mat(ctx0, e->output, cur);
    if (std::getenv("TD_TRACE")) ggml_set_name(logits, "result_output");
    ggml_set_output(logits);
    // set_output only flags the tensor; the graph gets its nodes from here.
    ggml_build_forward_expand(gf, logits);
    if (std::getenv("TD_DEBUG")) std::fprintf(stderr, "plan: %d nodes of %zu, pool %zu of %zu\n", ggml_graph_n_nodes(gf), max_nodes, ggml_used_mem(ctx0), ggml_get_mem_size(ctx0));
    return true;
}

static bool alloc_on_metal(td_engine * e, GraphCtx & gc) {
    ggml_backend_sched_reset(e->sched);
    return ggml_backend_sched_alloc_graph(e->sched, gc.gf);
}

// Writing goes word by word, and from one word to the next the graph differs only in the KV width, in where the new K
// and V go and in whose state it works on. So the graph is allocated once with room for the next 256 positions, and
// each word only writes the sizes, offsets and state tensors of its own graph into it, tensor by tensor in the order
// both were created. Between two words the state tensors in it may be gone already: nothing looks at them before that.
static bool one_word_graph(td_engine * e, td_seq * s, int pos) {
    if (e->plan_cells <= pos || e->plan_loops != s->loops) {
        drop_plan(e);
        const int cells = std::min(e->max_ctx, (pos / 256 + 1) * 256);
        if (!build_pass(e, s, pos, 1, cells, false, e->plan) || !alloc_on_metal(e, e->plan)) { drop_plan(e); return false; }
        e->plan_cells = cells;
        e->plan_loops = s->loops;
    }
    GraphCtx now;
    if (!build_pass(e, s, pos, 1, pos + 1, false, now)) return false;
    // Tensors outside the graph's own pool: the sequence's state (and the weights, which are the same).
    const char * pool = (const char *) ggml_get_mem_buffer(now.ctx0), * pool_end = pool + ggml_get_mem_size(now.ctx0);
    auto outside = [&](const ggml_tensor * t) { return t && ((const char *) t < pool || (const char *) t >= pool_end); };
    ggml_tensor * to = ggml_get_first_tensor(e->plan.ctx0), * from = ggml_get_first_tensor(now.ctx0);
    while (to && from && to->op == from->op && to->type == from->type) {
        std::memcpy(to->ne, from->ne, sizeof to->ne);
        std::memcpy(to->nb, from->nb, sizeof to->nb);
        std::memcpy(to->op_params, from->op_params, sizeof to->op_params);
        to->view_offs = from->view_offs;
        for (int i = 0; i < GGML_MAX_SRC; ++i) if (outside(from->src[i])) to->src[i] = from->src[i];
        if (outside(from->view_src)) {
            to->view_src = from->view_src;
            to->buffer = from->view_src->buffer;
        }
        if (to->view_src) to->data = (char *) to->view_src->data + to->view_offs;
        to = ggml_get_next_tensor(e->plan.ctx0, to);
        from = ggml_get_next_tensor(now.ctx0, from);
    }
    ggml_free(now.ctx0);
    if (!to && !from) return true;
    drop_plan(e);  // cannot happen: the same code built both
    return false;
}

// Run one chunk of a sequence's tokens. On success s->position advances and `out_logits` receives the logits after the
// chunk's last token (vocab floats), or with `all_rows` after each of them (nt rows). A try takes no snapshot.
bool run_chunk(td_engine * e, td_seq * s, int pos, const int32_t * tokens, int nt,
               float * out_logits, bool all_rows, char * err, int err_len) {
    int cells = pos + nt;
    // TD_KV_PAD: the reference computes attention over max(pad, PAD(pos_end, pad)) cells
    // (llama_kv_cache::get_n_kv, n_pad = 256) so the graph shape stays constant across
    // batches; the unused cells are masked with -inf there. The width changes which softmax
    // vectorization path runs (ggml_vec_soft_max_f32: 8-wide chunks plus a leftover routine),
    // which is last-bit noise that the 8-bit-rounded Q4_K dot products can amplify. The cells
    // past the end hold zeros or words that were cut off, so under the -inf mask they contribute exactly 0.
    if (e->kv_pad > 0) cells = std::min(e->max_ctx, (cells + e->kv_pad - 1) / e->kv_pad * e->kv_pad);
    const bool keep = e->use_metal && nt == 1 && e->kv_pad <= 0;
    GraphCtx gc;
    ggml_gallocr_t galloc = nullptr;
    auto release = [&] {
        if (galloc) ggml_gallocr_free(galloc);
        if (!keep && gc.ctx0) ggml_free(gc.ctx0);
    };
    bool ready;
    if (keep) {
        ready = one_word_graph(e, s, pos);
        gc = e->plan;
    } else {
        drop_plan(e);
        ready = build_pass(e, s, pos, nt, cells, all_rows, gc);
        if (ready && e->use_metal) {
            ready = alloc_on_metal(e, gc);
        } else if (ready) {
            galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
            ready = ggml_gallocr_alloc_graph(galloc, gc.gf);
        }
    }
    if (!ready) {
        set_err(err, err_len, "graph allocation failed");
        release();
        return false;
    }
    struct ggml_cgraph * gf = gc.gf;
    ggml_tensor * ids = gc.ids, * logits = gc.logits;
    if (std::getenv("TD_DEBUG")) std::fprintf(stderr, "after alloc_graph: logits->data=%p ids->data=%p\n", logits->data, ids->data);
    {
        int32_t * dst = (int32_t *) ids->data;
        for (int i = 0; i < nt; ++i) dst[i] = tokens[i];
    }
    if (gc.mask) {
        // F32 causal mask [cells, nt]: cells past a word's own position get -inf.
        float * m = (float *) gc.mask->data;
        for (int q = 0; q < gc.mask_nt; ++q) {
            for (int64_t kpos = 0; kpos < gc.cells; ++kpos)
                m[kpos + (int64_t) q * gc.cells] = (kpos <= gc.mask_pos + q) ? 0.0f : -INFINITY;
        }
    }
    const enum ggml_status status = e->use_metal ? ggml_backend_sched_graph_compute(e->sched, gf)
                                                 : compute_on_cpu(gf, e->n_threads);
    if (status != GGML_STATUS_SUCCESS) {
        set_err(err, err_len, "graph compute failed");
        release();
        drop_plan(e);
        return false;
    }
    if (std::getenv("TD_TRACE")) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) trace_tensor(ggml_graph_node(gf, i), pos, nt);
    }
    if (std::getenv("TD_DEBUG")) std::fprintf(stderr, "logits: data=%p ne=%ld,%ld,%ld,%ld nb=[%zu,%zu,%zu,%zu] nt=%d pos=%d\n",
        logits->data, (long)logits->ne[0], (long)logits->ne[1], (long)logits->ne[2], (long)logits->ne[3],
        logits->nb[0], logits->nb[1], logits->nb[2], logits->nb[3], nt, pos);
    if (out_logits) {
        // logits live on Metal when Metal is in use; tensor_get blits them out. The CPU
        // path takes the same memcpy it always took, over the same byte count.
        const size_t nbytes = sizeof(float) * (size_t) e->hp.n_vocab * (size_t) (all_rows ? nt : 1);
        if (state_is_device(logits)) {
            std::vector<unsigned char> tmp(nbytes);
            ggml_backend_tensor_get(logits, tmp.data(), 0, nbytes);
            std::memcpy(out_logits, tmp.data(), nbytes);
        } else {
            std::memcpy(out_logits, logits->data, nbytes);
        }
    }
    s->position = pos + nt;
    release();
    return true;
}

}  // namespace

TD_API int td_work(td_engine * e, int n_req, td_seq ** seqs, const int32_t * tokens,
                   const int32_t * n_tokens, const int32_t * want_logits,
                   float * logits, char * err, int err_len) {
    if (!e || n_req < 1 || !seqs || !tokens || !n_tokens || !want_logits ||
        (!logits && std::any_of(want_logits, want_logits + n_req, [](int32_t w) { return w != 0; }))) {
        set_err(err, err_len, "td_work: null or empty argument");
        return -1;
    }
    // Validate every request before any pass starts; name the bad one.
    std::vector<int> positions((size_t) n_req);
    for (int r = 0; r < n_req; ++r) {
        if (!seqs[r]) { char buf[96]; std::snprintf(buf, sizeof(buf), "td_work: request %d has a null sequence", r); set_err(err, err_len, buf); return -1; }
        if (seqs[r]->busy.load() != 0) { char buf[96]; std::snprintf(buf, sizeof(buf), "td_work: request %d sequence is being worked on", r); set_err(err, err_len, buf); return -1; }
        for (int q = 0; q < r; ++q) {
            if (seqs[q] == seqs[r]) { char buf[96]; std::snprintf(buf, sizeof(buf), "td_work: request %d reuses the sequence of request %d", r, q); set_err(err, err_len, buf); return -1; }
        }
        if (n_tokens[r] < 1) { char buf[96]; std::snprintf(buf, sizeof(buf), "td_work: request %d has n_tokens < 1", r); set_err(err, err_len, buf); return -1; }
        positions[(size_t) r] = seqs[r]->position;
        if (positions[(size_t) r] + n_tokens[r] > e->max_ctx) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "td_work: request %d would pass max_ctx (%d + %d > %d)",
                          r, positions[(size_t) r], n_tokens[r], e->max_ctx);
            set_err(err, err_len, buf);
            return -1;
        }
        const int32_t * row = tokens;
        size_t off = 0;
        for (int q = 0; q < r; ++q) off += (size_t) n_tokens[q];
        row += off;
        for (int i = 0; i < n_tokens[r]; ++i) {
            if (row[i] < 0 || row[i] >= e->hp.n_vocab) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "td_work: request %d token %d is outside the vocabulary", r, (int) row[i]);
                set_err(err, err_len, buf);
                return -1;
            }
        }
    }
    for (int r = 0; r < n_req; ++r) {
        td_seq * s = seqs[r];
        size_t off = 0;
        for (int q = 0; q < r; ++q) off += (size_t) n_tokens[q];
        const int32_t * row = tokens + off;
        // chunk at snapshot_block boundaries so snapshots land on multiples
        int done = 0;
        while (done < n_tokens[r]) {
            int remaining = n_tokens[r] - done;
            int want = e->snapshot_block - ((positions[(size_t) r] + done) % e->snapshot_block);
            if (want == 0) want = e->snapshot_block;
            int nt = std::min(remaining, want);
            const bool last = done + nt == n_tokens[r];
            const bool want_out = last && want_logits[r] != 0;
            s->busy.store(1);
            s->mark.position = -1;
            if (n_tokens[r] > 1) snapshot_if_due(e, s);
            const bool ok = run_chunk(e, s, positions[(size_t) r] + done, row + done, nt,
                                      want_out ? logits + (size_t) r * e->hp.n_vocab : nullptr, false,
                                      err, err_len);
            if (ok && n_tokens[r] > 1) snapshot_if_due(e, s);
            s->busy.store(0);
            if (!ok) return -1;
            done += nt;
        }
    }
    return 0;
}

TD_API int td_try(td_engine * e, td_seq * s, const int32_t * tokens, int n,
                  float * logits, char * err, int err_len) {
    if (!e || !s || s->eng != e || !tokens || !logits) { set_err(err, err_len, "td_try: null argument or a sequence of another engine"); return -1; }
    if (n < 1 || n > TD_MAX_TRY) { set_err(err, err_len, "td_try: the number of words is outside 1..TD_MAX_TRY"); return -1; }
    if (s->position + n > e->max_ctx) { set_err(err, err_len, "td_try: would pass max_ctx"); return -1; }
    for (int i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= e->hp.n_vocab) { set_err(err, err_len, "td_try: a token is outside the vocabulary"); return -1; }
    int idle = 0;
    if (!s->busy.compare_exchange_strong(idle, 1)) { set_err(err, err_len, "td_try: sequence is being worked on"); return -1; }
    save(s, s->mark);
    const bool ok = run_chunk(e, s, s->position, tokens, n, logits, true, err, err_len);
    s->busy.store(0);
    if (ok) return 0;
    char again[8];
    td_take_back(s, again, (int) sizeof(again));       // a pass that broke off may have written a part of the state
    return -1;
}

TD_API int td_take_back(td_seq * s, char * err, int err_len) {
    if (!s) { set_err(err, err_len, "td_take_back: null argument"); return -1; }
    int idle = 0;
    if (!s->busy.compare_exchange_strong(idle, 1)) { set_err(err, err_len, "td_take_back: sequence is being worked on"); return -1; }
    const bool can = s->mark.position >= 0;
    if (can) {
        restore(s, s->mark);
        s->mark.position = -1;
    }
    s->busy.store(0);
    if (!can) { set_err(err, err_len, "td_take_back: there is no try to take back"); return -1; }
    return 0;
}

}  // extern "C"
