// td_*: a Jag (LFM3) runner behind the plain C door in td_api.h.
// The graph follows shan18/llama.cpp (branch nemotron-academia),
// src/models/lfm3.cpp and src/models/lfm-base.cpp, under the MIT licence;
// ggml is used under its own MIT licence.
//
// The Jag body is the causal, stateful path of the reference graph only:
// every layer is RMS-normed, then either a gated shortconv block or an
// attention block (full or sliding-window), an optional post norm, a residual
// add, an RMS-normed dense SwiGLU feed-forward, an optional post norm and a
// residual add. There are no loops and no conditioning: a sequence opens
// with loops=1 and td_get_info reports max_loops=1.
//
// State per sequence: the shortconv history of every shortconv layer
// ((l_cache-1) x n_embd F32, row 0 = oldest) and one K and one V tensor
// [n_head_kv*head_dim, max_ctx] per attention layer. They are F16 and the
// attention is one flash operation, the reference's own defaults;
// TD_FLASH=0 TD_KV_F16=0 gives the explicit F32 path for exact comparisons.
// TD_KV_PAD pads the
// attention view and mask width the way the reference does
// (llama_kv_cache::get_n_kv, n_pad = 256), exactly as in the Dory runner.
// RoPE is NEOX over the full head dimension. Full layers use rope.freq_base and
// the GGUF's rope_freqs tensor as the factors override; it switches the upper
// half of the frequencies off. Sliding-window layers use rope.freq_base_swa and
// NO factors: all their frequencies turn (tests/jag/rope_kind_test.cpp).
//
// One ggml backend runs the whole graph: the processor, or Metal on Apple.
// There is no per-operation fallback; td_open checks nothing, the first pass
// refuses with the operation's name if the backend lacks one. Weights, state
// and work space live in buffers of that backend, and the engine reaches them
// through ggml_backend_tensor_set/get only.

#include "td_api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#ifdef __APPLE__
#include "ggml-metal.h"
#endif

namespace {

void set_err(char * err, int err_len, const char * msg) {
    if (err && err_len > 0) std::snprintf(err, (size_t) err_len, "%s", msg ? msg : "error");
}

// Metadata by name, -1 unless it is there with this type: reading it as another one would stop the process.
int64_t meta_find(struct gguf_context * ctx, const char * key, enum gguf_type type) {
    const int64_t id = gguf_find_key(ctx, key);
    return id >= 0 && gguf_get_kv_type(ctx, id) == type ? id : -1;
}
bool meta_req_u32(struct gguf_context * ctx, const char * key, uint32_t * out) {
    const int64_t id = meta_find(ctx, key, GGUF_TYPE_UINT32);
    if (id < 0) return false;
    *out = gguf_get_val_u32(ctx, id);
    return true;
}
bool meta_req_u32_opt(struct gguf_context * ctx, const char * key, uint32_t def, uint32_t * out) {
    *out = def;
    return gguf_find_key(ctx, key) < 0 || meta_req_u32(ctx, key, out);
}
bool meta_req_f32(struct gguf_context * ctx, const char * key, float * out) {
    const int64_t id = meta_find(ctx, key, GGUF_TYPE_FLOAT32);
    if (id < 0) return false;
    *out = gguf_get_val_f32(ctx, id);
    return true;
}
bool meta_req_arr_u32(struct gguf_context * ctx, const char * key, std::vector<uint32_t> * out,
                      size_t want) {
    const int64_t id = meta_find(ctx, key, GGUF_TYPE_ARRAY);
    if (id < 0 || gguf_get_arr_n(ctx, id) != want) return false;
    const void * data = gguf_get_arr_data(ctx, id);
    out->clear();
    switch (gguf_get_arr_type(ctx, id)) {
        case GGUF_TYPE_UINT32: {
            const uint32_t * d = (const uint32_t *) data;
            out->assign(d, d + want);
            break;
        }
        case GGUF_TYPE_INT32: {
            const int32_t * d = (const int32_t *) data;
            for (size_t i = 0; i < want; ++i) out->push_back((uint32_t) d[i]);
            break;
        }
        case GGUF_TYPE_BOOL: {  // one byte per element (0/1)
            const uint8_t * d = (const uint8_t *) data;
            for (size_t i = 0; i < want; ++i) out->push_back(d[i] ? 1u : 0u);
            break;
        }
        default: return false;
    }
    return true;
}

const char * arch_key(const std::string & arch, const char * suffix) {
    static thread_local std::string buf;
    buf = arch + "." + suffix;
    return buf.c_str();
}

// ---------------------------------------------------------------- hparams
struct HParams {
    int n_embd = 0, n_vocab = 0;
    int n_layer = 0;             // all layers
    int n_head = 0, head_dim = 0;
    std::vector<int> head_count_kv;   // per layer, 0 = shortconv layer
    std::vector<int> is_swa;          // per layer, 1 = sliding-window attention
    int n_swa = 0;                    // sliding_window (positions), 0 = none
    int n_ff = 0;
    int l_cache = 0;                  // shortconv kernel length
    float rms_eps = 1e-5f;
    float rope_freq_base = 1.0e6f;
    float rope_freq_base_swa = 1.0e4f;
    int n_rot = 0;                    // rope.dimension_count
    bool is_shortconv(int il) const { return head_count_kv[(size_t) il] == 0; }
    int d_conv() const { return l_cache - 1; }
};

struct LayerWeights {
    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * post_attn_norm = nullptr;
    ggml_tensor * ffn_norm = nullptr;
    ggml_tensor * post_ffn_norm = nullptr;
    ggml_tensor * ffn_gate = nullptr, * ffn_up = nullptr, * ffn_down = nullptr;
    // shortconv
    ggml_tensor * sc_in = nullptr, * sc_out = nullptr, * sc_conv = nullptr;
    // attention
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
    ggml_tensor * q_norm = nullptr, * k_norm = nullptr;
    ggml_tensor * attn_gate = nullptr;
};

}  // namespace

struct td_engine {
    HParams hp;
    ggml_context * weights_ctx = nullptr;
    std::map<std::string, ggml_tensor *> w;
    std::vector<LayerWeights> layers;
    ggml_tensor * tok_embd = nullptr, * output_norm = nullptr, * rope_freqs = nullptr;
    int n_threads = 1, max_ctx = 512, snapshot_block = 16;
    int kv_pad = 0;  // TD_KV_PAD, see header comment
    bool flash = true;  // attention as one GGML_OP_FLASH_ATTN_EXT; TD_FLASH=0 = explicit softmax
    ggml_type kv_type = GGML_TYPE_F16;  // kept keys and values; TD_KV_F16=0 = F32, twice the size
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t weights_buf = nullptr;
    ggml_gallocr_t galloc = nullptr;  // work space, kept between passes
    std::vector<td_seq *> seqs;
    std::string architecture = "lfm3";
};

namespace {

static int64_t running_state_bytes(const HParams & hp) {
    int64_t total = 0;
    for (int il = 0; il < hp.n_layer; ++il)
        if (hp.is_shortconv(il)) total += (int64_t) hp.d_conv() * hp.n_embd * 4;
    return total;
}

static int64_t state_bytes_for(const HParams & hp, int max_ctx, ggml_type kv_type) {
    int64_t total = running_state_bytes(hp);
    for (int il = 0; il < hp.n_layer; ++il)
        if (!hp.is_shortconv(il)) total += 2 * (int64_t) ggml_row_size(kv_type, (int64_t) hp.head_count_kv[(size_t) il] * hp.head_dim) * max_ctx;
    return total;
}

static ggml_tensor * rms_weighted(struct ggml_context * ctx0, ggml_tensor * cur,
                                  ggml_tensor * mw, float eps) {
    ggml_tensor * r = ggml_rms_norm(ctx0, cur, eps);
    if (mw) r = ggml_mul(ctx0, r, mw);
    return r;
}

}  // namespace

// ---------------------------------------------------------------- sequence
struct td_seq {
    td_engine * eng = nullptr;
    int loops = 1;
    int position = 0;
    int max_snapshots = 0;
    std::atomic<int> busy{0};
    ggml_context * state_ctx = nullptr;
    ggml_backend_buffer_t state_buf = nullptr;
    std::map<int, ggml_tensor *> conv_hists;   // shortconv layer -> [d_conv, n_embd]
    std::map<int, ggml_tensor *> kv_k;         // attention layer -> [n_head_kv*hd, max_ctx]
    std::map<int, ggml_tensor *> kv_v;
    int kv_clean = 0;                          // positions of kv_k/kv_v that have been zeroed or written
    // The running state (shortconv histories) at a position. Keys and values
    // need no copy: they stay where they are until the text is cut before them.
    struct Snapshot { int position; std::vector<std::vector<uint8_t>> data; };
    std::vector<Snapshot> snapshots;           // ascending positions, all within the present text
    int mark_position = -1;
    std::vector<std::vector<uint8_t>> mark;
};

namespace {

static void get_bytes(const ggml_tensor * t, void * dst) { ggml_backend_tensor_get(t, dst, 0, ggml_nbytes(t)); }
static void set_bytes(ggml_tensor * t, const void * src) { ggml_backend_tensor_set(t, src, 0, ggml_nbytes(t)); }

// Opens the backend the caller asked for. AUTO is Metal where there is a Metal
// device, the processor everywhere else.
static bool open_backend(td_engine * e, td_backend want, char * err, int err_len) {
#ifdef __APPLE__
    if (want != TD_BACKEND_CPU && ggml_backend_reg_dev_count(ggml_backend_metal_reg()) > 0) e->backend = ggml_backend_metal_init();
#endif
    const bool metal = e->backend != nullptr;
    if (!metal && want == TD_BACKEND_METAL) { set_err(err, err_len, "td_open: no Metal device"); return false; }
    if (!metal) {
        e->backend = ggml_backend_cpu_init();
        if (!e->backend) { set_err(err, err_len, "td_open: no processor backend"); return false; }
        ggml_backend_cpu_set_n_threads(e->backend, e->n_threads);
    }
    // Metal keeps the attention width in steps, so the graph (and its buffers)
    // stays the same for many words.
    e->kv_pad = metal ? 256 : 0;
    if (const char * v = std::getenv("TD_KV_PAD")) e->kv_pad = std::atoi(v);
    if (const char * v = std::getenv("TD_FLASH")) e->flash = std::atoi(v) != 0;
    if (const char * v = std::getenv("TD_KV_F16")) e->kv_type = std::atoi(v) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    e->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(e->backend));
    return true;
}

static void free_engine(td_engine * e) {
    if (e->galloc) ggml_gallocr_free(e->galloc);
    if (e->weights_buf) ggml_backend_buffer_free(e->weights_buf);
    if (e->weights_ctx) ggml_free(e->weights_ctx);
    if (e->backend) ggml_backend_free(e->backend);
    delete e;
}

static void rewind_to_start(td_seq * s) {
    for (const auto & p : s->conv_hists) ggml_backend_tensor_memset(p.second, 0, 0, ggml_nbytes(p.second));
    s->position = 0;
    s->mark_position = -1;
    s->snapshots.clear();
}

// Zeroes the keys and values up to position `upto` in steps, just before they
// are first used: a short conversation then never touches the memory a long one
// would need.
static void clean_kv(td_seq * s, int upto) {
    if (upto <= s->kv_clean) return;
    const int to = std::min((upto + 1023) / 1024 * 1024, s->eng->max_ctx);
    for (const auto * kv : { &s->kv_k, &s->kv_v })
        for (const auto & p : *kv) {
            const size_t row = p.second->nb[1];
            ggml_backend_tensor_memset(p.second, 0, (size_t) s->kv_clean * row, (size_t) (to - s->kv_clean) * row);
        }
    s->kv_clean = to;
}

static bool make_state_ctx(td_engine * e, td_seq * s, char * err, int err_len) {
    const HParams & hp = e->hp;
    ggml_context * ctx = ggml_init({ (size_t) hp.n_layer * 2 * ggml_tensor_overhead(), nullptr, true });
    if (!ctx) { set_err(err, err_len, "state context allocation failed"); return false; }
    s->state_ctx = ctx;
    for (int il = 0; il < hp.n_layer; ++il) {
        if (hp.is_shortconv(il)) {
            ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.d_conv(), hp.n_embd);
            if (!h) { set_err(err, err_len, "state tensor allocation failed"); return false; }
            s->conv_hists[il] = h;
        } else {
            const int64_t dim = (int64_t) hp.head_count_kv[(size_t) il] * hp.head_dim;
            ggml_tensor * k = ggml_new_tensor_2d(ctx, e->kv_type, dim, e->max_ctx);
            ggml_tensor * v = ggml_new_tensor_2d(ctx, e->kv_type, dim, e->max_ctx);
            if (!k || !v) { set_err(err, err_len, "KV tensor allocation failed"); return false; }
            s->kv_k[il] = k;
            s->kv_v[il] = v;
        }
    }
    s->state_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(e->backend));
    if (!s->state_buf) { set_err(err, err_len, "state buffer allocation failed"); return false; }
    rewind_to_start(s);
    return true;
}

static void free_state(td_seq * s) {
    if (s->state_buf) ggml_backend_buffer_free(s->state_buf);
    s->state_buf = nullptr;
    if (s->state_ctx) ggml_free(s->state_ctx);
    s->state_ctx = nullptr;
    s->conv_hists.clear();
    s->kv_k.clear();
    s->kv_v.clear();
    s->snapshots.clear();
}

static std::vector<ggml_tensor *> running_state(const td_seq * s) {
    std::vector<ggml_tensor *> out;
    for (const auto & p : s->conv_hists) out.push_back(p.second);
    return out;
}

static void take_snapshot(td_seq * s) {
    if (s->max_snapshots <= 0) return;
    td_seq::Snapshot snap;
    snap.position = s->position;
    for (const ggml_tensor * t : running_state(s)) {
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        get_bytes(t, bytes.data());
        snap.data.push_back(std::move(bytes));
    }
    s->snapshots.push_back(std::move(snap));
    if ((int) s->snapshots.size() > s->max_snapshots) s->snapshots.erase(s->snapshots.begin());
}

static void snapshot_if_due(td_engine * e, td_seq * s) {
    if (s->position == 0 || s->position % e->snapshot_block != 0) return;
    if (!s->snapshots.empty() && s->snapshots.back().position >= s->position) return;
    take_snapshot(s);
}

// ---------------------------------------------------------------- graph
struct GraphCtx {
    struct ggml_context * ctx0 = nullptr;
    struct ggml_cgraph * gf = nullptr;
    ggml_tensor * pos = nullptr;            // input [nt] I32, filled after alloc
    // one mask per kind of attention layer, [w, nt], filled after alloc;
    // column 0 stands for position `first`
    struct Mask { ggml_tensor * t = nullptr; int64_t first = 0; } causal, swa;
};

static ggml_tensor * ensure_mask(GraphCtx & gc, bool swa, bool flash, int nt, int64_t first, int64_t w) {
    GraphCtx::Mask & m = swa ? gc.swa : gc.causal;
    if (!m.t) {
        m.t = ggml_new_tensor_2d(gc.ctx0, flash ? GGML_TYPE_F16 : GGML_TYPE_F32, w, nt);
        ggml_set_input(m.t);
        m.first = first;
    }
    return m.t;
}

// Word pos+q may read the positions up to itself, a sliding-window layer only
// the last `window` of them.
static void fill_mask(const GraphCtx::Mask & m, int pos, int window) {
    if (!m.t) return;
    const int64_t w = m.t->ne[0], nt = m.t->ne[1];
    std::vector<float> f((size_t) (w * nt));
    for (int64_t q = 0; q < nt; ++q)
        for (int64_t c = 0; c < w; ++c) {
            const int64_t at = m.first + c;
            const bool ok = at <= pos + q && (window <= 0 || at > pos + q - window);
            f[(size_t) (c + q * w)] = ok ? 0.0f : -INFINITY;
        }
    if (m.t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(f.size());
        ggml_fp32_to_fp16_row(f.data(), h.data(), (int64_t) f.size());
        set_bytes(m.t, h.data());
    } else {
        set_bytes(m.t, f.data());
    }
}

static void fill_inputs(td_engine * e, const GraphCtx & gc, int pos, int nt) {
    std::vector<int32_t> at((size_t) nt);
    for (int i = 0; i < nt; ++i) at[(size_t) i] = pos + i;
    set_bytes(gc.pos, at.data());
    fill_mask(gc.causal, pos, 0);
    fill_mask(gc.swa, pos, e->hp.n_swa);
}

// Places the graph on the engine's backend. The caller fills the inputs next.
static bool place_graph(td_engine * e, struct ggml_cgraph * gf, char * err, int err_len) {
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (ggml_backend_supports_op(e->backend, ggml_graph_node(gf, i))) continue;
        set_err(err, err_len, (std::string("this backend has no ") + ggml_op_desc(ggml_graph_node(gf, i))).c_str());
        return false;
    }
    if (!ggml_gallocr_alloc_graph(e->galloc, gf)) { set_err(err, err_len, "graph allocation failed"); return false; }
    return true;
}

static ggml_tensor * build_shortconv(td_engine * e, td_seq * s, GraphCtx & gc,
                                     const LayerWeights & l, ggml_tensor * cur, int il, int nt) {
    struct ggml_context * ctx0 = gc.ctx0;
    const int n_embd = e->hp.n_embd;
    const int d_conv = e->hp.d_conv();
    auto * bcx = ggml_mul_mat(ctx0, l.sc_in, cur);  // [3*n_embd, nt]
    auto * b = ggml_view_2d(ctx0, bcx, n_embd, nt, bcx->nb[1], 0 * n_embd * ggml_element_size(bcx));
    auto * c = ggml_view_2d(ctx0, bcx, n_embd, nt, bcx->nb[1], 1 * n_embd * ggml_element_size(bcx));
    auto * x = ggml_view_2d(ctx0, bcx, n_embd, nt, bcx->nb[1], 2 * n_embd * ggml_element_size(bcx));
    // bx: [nt, n_embd], the gated input rows for this chunk
    auto * bx = ggml_transpose(ctx0, ggml_mul(ctx0, b, x));
    // prepend the stored history (rows 0..d_conv-1, oldest first)
    auto * full = ggml_concat(ctx0, s->conv_hists[il], bx, 0);  // [d_conv+nt, n_embd]
    // store the new history: the last d_conv positions of the concatenated
    // tensor, ending at the last processed token (first row of the tail is
    // row nt along dim 0, one position costs full->nb[1] bytes).
    auto * tail = ggml_view_2d(ctx0, full, d_conv, n_embd, full->nb[1],
                               (size_t) nt * full->nb[0]);
    ggml_build_forward_expand(gc.gf, ggml_cpy(ctx0, tail, s->conv_hists[il]));
    auto * conv_out = ggml_ssm_conv(ctx0, full, l.sc_conv);  // [n_embd, nt]
    auto * y = ggml_mul(ctx0, c, conv_out);
    ggml_tensor * out = ggml_mul_mat(ctx0, l.sc_out, y);
    return out;
}

static ggml_tensor * build_attention(td_engine * e, td_seq * s, GraphCtx & gc,
                                     const LayerWeights & l, ggml_tensor * cur_in,
                                     int il, int pos, int nt) {
    struct ggml_context * ctx0 = gc.ctx0;
    const HParams & hp = e->hp;
    const int hd = hp.head_dim, nh = hp.n_head;
    const int nhk = hp.head_count_kv[(size_t) il];
    const bool swa = hp.is_swa[(size_t) il] != 0;

    auto * q = ggml_mul_mat(ctx0, l.wq, cur_in);
    auto * k = ggml_mul_mat(ctx0, l.wk, cur_in);
    auto * v = ggml_mul_mat(ctx0, l.wv, cur_in);
    // q/k norms run per head over head_dim, not over the whole vector
    q = ggml_reshape_2d(ctx0, rms_weighted(ctx0, ggml_reshape_3d(ctx0, q, hd, nh, nt),
                                            l.q_norm, hp.rms_eps), nh * hd, nt);
    k = ggml_reshape_2d(ctx0, rms_weighted(ctx0, ggml_reshape_3d(ctx0, k, hd, nhk, nt),
                                            l.k_norm, hp.rms_eps), nhk * hd, nt);

    // RoPE over the chunk positions, NEOX over the full head dimension, base
    // and factors per layer kind: rope_freqs belongs to the full layers only.
    // ggml_rope_ext wants the heads split (tokens along ne[2]); reshape in
    // and out around the rotation.
    const float freq_base = swa ? hp.rope_freq_base_swa : hp.rope_freq_base;
    ggml_tensor * freq_factors = swa ? nullptr : e->rope_freqs;
    q = ggml_rope_ext(ctx0, ggml_reshape_3d(ctx0, q, hd, nh, nt),
                      gc.pos, freq_factors, hp.n_rot, GGML_ROPE_TYPE_NEOX, 0,
                      freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    q = ggml_reshape_2d(ctx0, q, nh * hd, nt);
    k = ggml_rope_ext(ctx0, ggml_reshape_3d(ctx0, k, hd, nhk, nt),
                      gc.pos, freq_factors, hp.n_rot, GGML_ROPE_TYPE_NEOX, 0,
                      freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    k = ggml_reshape_2d(ctx0, k, nhk * hd, nt);

    // write k and v into the cache at pos..pos+nt-1
    ggml_tensor * k_dst = ggml_view_2d(ctx0, s->kv_k[il], nhk * hd, nt,
                                       s->kv_k[il]->nb[1], (size_t) pos * s->kv_k[il]->nb[1]);
    ggml_build_forward_expand(gc.gf, ggml_cpy(ctx0, ggml_reshape_2d(ctx0, k, nhk * hd, nt), k_dst));
    ggml_tensor * v_dst = ggml_view_2d(ctx0, s->kv_v[il], nhk * hd, nt,
                                       s->kv_v[il]->nb[1], (size_t) pos * s->kv_v[il]->nb[1]);
    ggml_build_forward_expand(gc.gf, ggml_cpy(ctx0, ggml_reshape_2d(ctx0, v, nhk * hd, nt), v_dst));

    const int64_t pos_end = pos + nt;
    // TD_KV_PAD: the reference computes attention over
    // max(pad, PAD(pos_end, pad)) cells (llama_kv_cache::get_n_kv, n_pad = 256)
    // so the graph shape stays constant; unused cells are masked with -inf
    // and the cache is zero past the sequence end, so they contribute 0.
    int64_t w = pos_end;
    if (e->kv_pad > 0) {
        w = ((pos_end + e->kv_pad - 1) / e->kv_pad) * e->kv_pad;
        if (w < e->kv_pad) w = e->kv_pad;
        if (w > e->max_ctx) w = e->max_ctx;
    }
    // A sliding-window layer never looks further back than the window: hand it
    // only those cells. The width stays the same once the text is longer.
    int64_t first = 0;
    if (swa) {
        const int64_t need = (hp.n_swa - 1 + nt + 255) / 256 * 256;
        if (pos_end > need) { w = need; first = pos_end - need; }
    }
    // Cache layout is [hd*nhk, pos] row-major: head stride hd*4, position stride nhk*hd*4.
    const size_t hd_step = (size_t) hd * ggml_element_size(s->kv_k[il]);
    const size_t pos_step = (size_t) (nhk * hd) * ggml_element_size(s->kv_k[il]);
    ggml_tensor * k_pre = ggml_view_4d(ctx0, s->kv_k[il], hd, nhk, w, 1,
                                       hd_step, pos_step, 0, (size_t) first * pos_step);
    ggml_tensor * v_pre = ggml_view_4d(ctx0, s->kv_v[il], hd, nhk, w, 1,
                                       hd_step, pos_step, 0, (size_t) first * pos_step);
    q = ggml_permute(ctx0, ggml_reshape_4d(ctx0, q, hd, nh, nt, 1), 0, 2, 1, 3);
    k_pre = ggml_permute(ctx0, k_pre, 0, 2, 1, 3);
    v_pre = ggml_permute(ctx0, v_pre, 0, 2, 1, 3);
    // GQA: mul_mat broadcasts dim 2 in consecutive groups: query head h reads
    // KV head h / (nh / nhk), as in the reference. No repeat is needed.
    // One mask shared by every layer of the same kind in the pass.
    ggml_tensor * mf = ensure_mask(gc, swa, e->flash, nt, first, w);
    ggml_tensor * out;
    if (e->flash) {
        // the same attention as one operation; its result is [hd, nh, nt]
        out = ggml_flash_attn_ext(ctx0, q, k_pre, v_pre, mf, 1.0f / std::sqrt((float) hd), 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
    } else {
        // q,k,v are permuted [hd, nt/pos, nh, 1]; mul_mat(k, q) gives [w, nt, nh].
        ggml_tensor * scores = ggml_mul_mat(ctx0, k_pre, q);
        scores = ggml_add(ctx0, ggml_scale(ctx0, scores, 1.0f / std::sqrt((float) hd)), mf);
        ggml_tensor * attn = ggml_soft_max(ctx0, scores);
        // attn is [w, nt, nh]; mul_mat contracts dim 0, so transpose v_pre
        // [hd, w] -> [w, hd] and contract over p.
        out = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, v_pre)), attn);
        out = ggml_permute(ctx0, out, 0, 2, 1, 3);
        out = ggml_cont(ctx0, out);
    }
    out = ggml_reshape_2d(ctx0, out, hd * nh, nt);
    // wqkv_gate: sigmoid gate on the attention output, per head.
    auto * gate = ggml_sigmoid(ctx0, ggml_mul_mat(ctx0, l.attn_gate, cur_in));
    ggml_tensor * out_3d = ggml_reshape_3d(ctx0, out, hd, nh, nt);
    ggml_tensor * gate_3d = ggml_reshape_3d(ctx0, gate, 1, nh, nt);
    out = ggml_reshape_2d(ctx0, ggml_mul(ctx0, out_3d, gate_3d), hd * nh, nt);
    return ggml_mul_mat(ctx0, l.wo, out);
}

static ggml_tensor * build_dense_ffn(struct ggml_context * ctx0, const LayerWeights & l, ggml_tensor * cur) {
    ggml_tensor * gate = ggml_mul_mat(ctx0, l.ffn_gate, cur);
    ggml_tensor * up = ggml_mul_mat(ctx0, l.ffn_up, cur);
    auto * hidden = ggml_mul(ctx0, ggml_silu(ctx0, gate), up);
    return ggml_mul_mat(ctx0, l.ffn_down, hidden);
}

// Run one chunk of a sequence's tokens. On success s->position advances and
// `out_logits` receives the logits after the chunk's last token (vocab
// floats), or with `all_rows` after each of them (nt rows). A try takes no
// snapshot.
static bool run_chunk(td_engine * e, td_seq * s, int pos, const int32_t * tokens, int nt,
                      float * out_logits, bool all_rows, char * err, int err_len) {
    const size_t max_nodes = 1024 + (size_t) e->hp.n_layer * 160;
    struct ggml_context * ctx0 = ggml_init({ ggml_graph_overhead_custom(max_nodes, false) + 2 * max_nodes * ggml_tensor_overhead(), nullptr, true });
    if (!ctx0) { set_err(err, err_len, "graph context allocation failed"); return false; }
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, max_nodes, false);

    GraphCtx gc;
    gc.ctx0 = ctx0;
    gc.gf = gf;
    ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, nt);
    ggml_set_input(ids);
    ggml_tensor * cur = ggml_get_rows(ctx0, e->tok_embd, ids);

    gc.pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, nt);
    ggml_set_input(gc.pos);

    for (int il = 0; il < e->hp.n_layer; ++il) {
        const LayerWeights & l = e->layers[(size_t) il];
        ggml_tensor * prev = cur;
        cur = rms_weighted(ctx0, cur, l.attn_norm, e->hp.rms_eps);
        // the reference feeds the post-norm tensor (not prev) to q/k/v and to
        // the attention gate
        cur = e->hp.is_shortconv(il) ? build_shortconv(e, s, gc, l, cur, il, nt)
                                     : build_attention(e, s, gc, l, cur, il, pos, nt);
        if (l.post_attn_norm) cur = rms_weighted(ctx0, cur, l.post_attn_norm, e->hp.rms_eps);
        cur = ggml_add(ctx0, cur, prev);

        ggml_tensor * ffn_out = build_dense_ffn(ctx0, l, rms_weighted(ctx0, cur, l.ffn_norm, e->hp.rms_eps));
        if (l.post_ffn_norm) ffn_out = rms_weighted(ctx0, ffn_out, l.post_ffn_norm, e->hp.rms_eps);
        cur = ggml_add(ctx0, ffn_out, cur);
    }
    // Only the rows somebody reads: the output matrix is the widest of the model.
    if (!all_rows) cur = ggml_view_2d(ctx0, cur, cur->ne[0], 1, cur->nb[1], (size_t) (nt - 1) * cur->nb[1]);
    cur = rms_weighted(ctx0, cur, e->output_norm, e->hp.rms_eps);
    ggml_tensor * logits = ggml_mul_mat(ctx0, e->tok_embd, cur);
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);

    clean_kv(s, e->kv_pad > 0 ? pos + nt + e->kv_pad : pos + nt);
    bool ok = place_graph(e, gf, err, err_len);
    if (ok) {
        set_bytes(ids, tokens);
        fill_inputs(e, gc, pos, nt);
        ok = ggml_backend_graph_compute(e->backend, gf) == GGML_STATUS_SUCCESS;
        if (!ok) set_err(err, err_len, "graph compute failed");
    }
    if (ok && out_logits) get_bytes(logits, out_logits);
    ggml_free(ctx0);
    if (!ok) return false;
    s->position = pos + nt;
    return true;
}

// ---------------------------------------------------------------- loading
// One tensor at a time, so that the file never stands in memory a second time.
static bool read_tensor(std::FILE * f, size_t at, ggml_tensor * t) {
    std::vector<unsigned char> part(std::min<size_t>(ggml_nbytes(t), 8u << 20));
    if (std::fseek(f, (long) at, SEEK_SET) != 0) return false;
    for (size_t done = 0; done < ggml_nbytes(t);) {
        const size_t n = std::fread(part.data(), 1, std::min(part.size(), ggml_nbytes(t) - done), f);
        if (n == 0) return false;
        ggml_backend_tensor_set(t, part.data(), done, n);
        done += n;
    }
    return true;
}

static bool load_weights(td_engine * e, struct gguf_context * gctx,
                         const char * path, char * err, int err_len) {
    const size_t base = gguf_get_data_offset(gctx);
    std::FILE * f = std::fopen(path, "rb");
    const long end = f && std::fseek(f, 0, SEEK_END) == 0 ? std::ftell(f) : -1;
    const std::unique_ptr<std::FILE, int (*)(std::FILE *)> closing(f, std::fclose);
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
        const size_t off = base + gguf_get_tensor_offset(gctx, i), size = gguf_get_tensor_size(gctx, i);
        if (end >= 0 && off <= (size_t) end && size <= (size_t) end - off) continue;
        set_err(err, err_len, "the model file is too short: its end is missing, copy it again");
        return false;
    }
    e->weights_ctx = ggml_init({ (size_t) gguf_get_n_tensors(gctx) * ggml_tensor_overhead(), nullptr, true });
    if (!e->weights_ctx) { set_err(err, err_len, "weights context allocation failed"); return false; }
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        const int64_t * ne = gguf_get_tensor_ne(gctx, i);
        ggml_tensor * t = ggml_new_tensor(e->weights_ctx, gguf_get_tensor_type(gctx, i), 4, ne);
        if (!t) { set_err(err, err_len, "weight tensor allocation failed"); return false; }
        ggml_set_name(t, name);
        e->w[name] = t;
    }
    e->weights_buf = ggml_backend_alloc_ctx_tensors_from_buft(e->weights_ctx, ggml_backend_get_default_buffer_type(e->backend));
    if (!e->weights_buf) { set_err(err, err_len, "weights buffer allocation failed"); return false; }
    ggml_backend_buffer_set_usage(e->weights_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    bool ok = true;
    for (int64_t i = 0; ok && i < gguf_get_n_tensors(gctx); ++i)
        ok = read_tensor(f, base + gguf_get_tensor_offset(gctx, i), e->w[gguf_get_tensor_name(gctx, i)]);
    if (!ok) set_err(err, err_len, "cannot read the weights from the GGUF file");
    return ok;
}

// Finds every weight by its name. The shapes follow from the metadata; where they do not, the file is damaged, and ggml
// would stop the process while building the first graph.
static bool bind_weights(td_engine * e, char * err, int err_len) {
    const HParams & hp = e->hp;
    const int64_t n = hp.n_embd;
    bool ok = true;  // the message names the first tensor that is wrong
    auto mat = [&](const std::string & name, int64_t in, int64_t out) -> ggml_tensor * {
        if (!ok) return nullptr;
        const auto it = e->w.find(name);
        const char * wrong = nullptr;
        if (it == e->w.end()) wrong = "missing tensor ";
        else {
            const ggml_tensor * t = it->second;
            if (t->ne[0] != in || t->ne[1] != out || t->ne[2] != 1 || t->ne[3] != 1) wrong = "wrong shape of tensor ";
            else if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16 && !ggml_is_quantized(t->type)) wrong = "wrong type of tensor ";
        }
        ok = !wrong;
        if (!ok) { set_err(err, err_len, (wrong + name).c_str()); return nullptr; }
        return it->second;
    };
    auto plain = [&](const std::string & name, int64_t in, int64_t out) -> ggml_tensor * {  // not through a matrix product: F32 only
        ggml_tensor * t = mat(name, in, out);
        if (t && t->type != GGML_TYPE_F32) { ok = false; set_err(err, err_len, ("wrong type of tensor " + name).c_str()); }
        return t;
    };
    auto plain_opt = [&](const std::string & name) { return e->w.count(name) ? plain(name, n, 1) : nullptr; };
    e->tok_embd = mat("token_embd.weight", n, hp.n_vocab);
    e->output_norm = plain("output_norm.weight", n, 1);
    e->rope_freqs = plain("rope_freqs.weight", hp.n_rot / 2, 1);
    e->layers.assign((size_t) hp.n_layer, {});
    for (int il = 0; il < hp.n_layer; ++il) {
        const std::string prefix = "blk." + std::to_string(il) + ".";
        LayerWeights & l = e->layers[(size_t) il];
        l.attn_norm = plain(prefix + "attn_norm.weight", n, 1);
        l.ffn_norm = plain(prefix + "ffn_norm.weight", n, 1);
        l.post_attn_norm = plain_opt(prefix + "post_attention_norm.weight");
        l.post_ffn_norm = plain_opt(prefix + "post_ffw_norm.weight");
        l.ffn_gate = mat(prefix + "ffn_gate.weight", n, hp.n_ff);
        l.ffn_up = mat(prefix + "ffn_up.weight", n, hp.n_ff);
        l.ffn_down = mat(prefix + "ffn_down.weight", hp.n_ff, n);
        if (hp.is_shortconv(il)) {
            l.sc_in = mat(prefix + "shortconv.in_proj.weight", n, 3 * n);
            l.sc_out = mat(prefix + "shortconv.out_proj.weight", n, n);
            l.sc_conv = plain(prefix + "shortconv.conv.weight", hp.l_cache, n);
        } else {
            const int64_t q = (int64_t) hp.head_dim * hp.n_head, kv = (int64_t) hp.head_dim * hp.head_count_kv[(size_t) il];
            l.wq = mat(prefix + "attn_q.weight", n, q);
            l.wk = mat(prefix + "attn_k.weight", n, kv);
            l.wv = mat(prefix + "attn_v.weight", n, kv);
            l.wo = mat(prefix + "attn_output.weight", q, n);
            l.q_norm = plain(prefix + "attn_q_norm.weight", hp.head_dim, 1);
            l.k_norm = plain(prefix + "attn_k_norm.weight", hp.head_dim, 1);
            l.attn_gate = mat(prefix + "attn_gate.weight", n, hp.n_head);
        }
    }
    return ok;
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
        set_err(err, err_len, "td_open: only the CPU, METAL and AUTO backends are implemented");
        return -1;
    }
    if (n_threads < 1) n_threads = 1;
    if (max_ctx < 1 || snapshot_block < 1) { set_err(err, err_len, "td_open: max_ctx/snapshot_block must be >= 1"); return -1; }
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(gguf_path, { true, nullptr }), gguf_free);
    struct gguf_context * gctx = meta.get();
    if (!gctx) { set_err(err, err_len, "cannot open the file, or it is not a GGUF file, or its beginning is damaged or cut off"); return -1; }
    std::string arch;
    if (const int64_t id = meta_find(gctx, "general.architecture", GGUF_TYPE_STRING); id >= 0) arch = gguf_get_val_str(gctx, id);
    auto get_u32 = [&](const char * suffix, uint32_t * v) {
        return meta_req_u32(gctx, arch_key(arch, suffix), v);
    };
    HParams hp;
    uint32_t v;
    bool ok = get_u32("embedding_length", &v) && (hp.n_embd = (int) v, true);
    ok = ok && get_u32("block_count", &v) && (hp.n_layer = (int) v, true);
    ok = ok && get_u32("attention.head_count", &v) && (hp.n_head = (int) v, true);
    ok = ok && get_u32("attention.key_length", &v) && (hp.head_dim = (int) v, true);
    ok = ok && get_u32("feed_forward_length", &v) && (hp.n_ff = (int) v, true);
    ok = ok && get_u32("shortconv.l_cache", &v) && (hp.l_cache = (int) v, true);
    ok = ok && meta_req_f32(gctx, arch_key(arch, "attention.layer_norm_rms_epsilon"), &hp.rms_eps);
    ok = ok && get_u32("rope.dimension_count", &v) && (hp.n_rot = (int) v, true);
    ok = ok && meta_req_f32(gctx, arch_key(arch, "rope.freq_base"), &hp.rope_freq_base);
    ok = ok && meta_req_f32(gctx, arch_key(arch, "rope.freq_base_swa"), &hp.rope_freq_base_swa);
    ok = ok && meta_req_u32_opt(gctx, arch_key(arch, "attention.sliding_window"), 0, &v) &&
              (hp.n_swa = (int) v, true);
    if (ok) {  // per-layer arrays
        std::vector<uint32_t> hk, sw;
        ok = meta_req_arr_u32(gctx, arch_key(arch, "attention.head_count_kv"), &hk, (size_t) hp.n_layer) &&
             meta_req_arr_u32(gctx, arch_key(arch, "attention.sliding_window_pattern"), &sw, (size_t) hp.n_layer);
        if (ok) {
            hp.head_count_kv.assign(hk.begin(), hk.end());
            hp.is_swa.assign(sw.begin(), sw.end());
        }
    }
    {
        const int64_t id = meta_find(gctx, "tokenizer.ggml.tokens", GGUF_TYPE_ARRAY);
        if (id >= 0) hp.n_vocab = (int) gguf_get_arr_n(gctx, id);
    }
    if (!ok || arch != "lfm3" || hp.n_embd <= 0 || hp.n_layer <= 0 || hp.n_head <= 0 ||
        hp.head_dim <= 0 || hp.head_dim % 2 != 0 || hp.n_ff <= 0 || hp.l_cache < 2 || hp.n_rot != hp.head_dim ||
        hp.n_vocab <= 0 || !(hp.rms_eps >= 0)) {
        set_err(err, err_len, "GGUF is not an LFM3 (Jag) model (missing or inconsistent metadata)");
        return -1;
    }
    // An attention layer needs a KV head count; a shortconv layer needs none.
    for (int il = 0; il < hp.n_layer; ++il) {
        const bool swa = hp.is_swa[(size_t) il] != 0;
        const int kv = hp.head_count_kv[(size_t) il];
        const char * wrong = kv < 0 || (kv > 0 && hp.n_head % kv != 0) ? "the KV heads of a layer do not divide its heads"
                           : swa && kv == 0 ? "SWA marked on a shortconv layer"
                           : swa && (hp.n_swa <= 0 || hp.n_swa > 1 << 24) ? "SWA layers but no usable sliding_window" : nullptr;
        if (wrong) { set_err(err, err_len, wrong); return -1; }
    }

    td_engine * e = new td_engine();
    e->hp = std::move(hp);
    e->architecture = arch;
    e->n_threads = n_threads;
    e->max_ctx = max_ctx;
    e->snapshot_block = snapshot_block;
    if (!open_backend(e, backend, err, err_len) || !load_weights(e, gctx, gguf_path, err, err_len) || !bind_weights(e, err, err_len)) {
        free_engine(e);
        return -1;
    }
    *out = e;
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
    free_engine(e);
}

TD_API int td_get_info(td_engine * e, td_info * info) {
    if (!e || !info) return -1;
    info->vocab_size = e->hp.n_vocab;
    info->hidden_size = e->hp.n_embd;
    // Jag has no input/output split: all layers are sequence-stateful
    // (shortconv history or KV). The architecture field says which model.
    info->n_input_layers = 0;
    info->n_recurrent_layers = e->hp.n_layer;
    info->n_output_layers = 0;
    info->max_loops = 1;
    info->cache_per_loop = 1;
    info->state_bytes_per_seq = state_bytes_for(e->hp, e->max_ctx, e->kv_type);
    info->snapshot_bytes_per_seq = running_state_bytes(e->hp);
    info->architecture = e->architecture.c_str();
    return 0;
}

TD_API int td_open_seq(td_engine * e, int loops, int max_snapshots, td_seq ** out,
                       char * err, int err_len) {
    if (!e || !out) { set_err(err, err_len, "td_open_seq: null argument"); return -1; }
    if (loops != 1) {
        set_err(err, err_len, "td_open_seq: Jag (LFM3) runs one pass per word (loops must be 1)");
        return -1;
    }
    if (max_snapshots < 0) max_snapshots = 0;
    td_seq * s = new td_seq();
    s->eng = e;
    s->loops = 1;
    s->max_snapshots = max_snapshots;
    if (!make_state_ctx(e, s, err, err_len)) { free_state(s); delete s; return -1; }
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
    d->loops = 1;
    d->max_snapshots = src->max_snapshots;
    if (!make_state_ctx(e, d, err, err_len)) { free_state(d); delete d; return -1; }
    d->position = src->position;
    clean_kv(d, src->position);
    std::vector<uint8_t> part;
    const auto copy = [&part](const std::map<int, ggml_tensor *> & from, const std::map<int, ggml_tensor *> & to, int64_t rows) {
        for (const auto & p : from) {
            part.resize(rows < 0 ? ggml_nbytes(p.second) : (size_t) rows * p.second->nb[1]);
            ggml_backend_tensor_get(p.second, part.data(), 0, part.size());
            ggml_backend_tensor_set(to.at(p.first), part.data(), 0, part.size());
        }
    };
    copy(src->conv_hists, d->conv_hists, -1);
    copy(src->kv_k, d->kv_k, src->position);
    copy(src->kv_v, d->kv_v, src->position);
    d->snapshots = src->snapshots;
    e->seqs.push_back(d);
    *dst = d;
    return 0;
}

TD_API int td_reset_seq(td_seq * s, char * err, int err_len) {
    if (!s) return 0;
    if (s->busy.load() != 0) { set_err(err, err_len, "td_reset_seq: sequence is being worked on"); return -1; }
    rewind_to_start(s);
    return 0;
}

TD_API int td_truncate_seq(td_seq * s, int pos, int * reached, char * err, int err_len) {
    if (!s || !reached) { set_err(err, err_len, "td_truncate_seq: null argument"); return -1; }
    if (s->busy.load() != 0) { set_err(err, err_len, "td_truncate_seq: sequence is being worked on"); return -1; }
    if (pos < 0) pos = 0;
    s->mark_position = -1;
    if (pos >= s->position) { *reached = s->position; return 0; }
    // later snapshots belong to the text that is cut off here
    while (!s->snapshots.empty() && s->snapshots.back().position > pos) s->snapshots.pop_back();
    if (s->snapshots.empty()) {
        rewind_to_start(s);
    } else {
        const td_seq::Snapshot & snap = s->snapshots.back();
        const std::vector<ggml_tensor *> state = running_state(s);
        for (size_t i = 0; i < state.size(); ++i) set_bytes(state[i], snap.data[i].data());
        s->position = snap.position;
    }
    *reached = s->position;
    return 0;
}

TD_API int td_work(td_engine * e, int n_req, td_seq ** seqs, const int32_t * tokens,
                   const int32_t * n_tokens, const int32_t * want_logits,
                   float * logits, char * err, int err_len) {
    if (!e || n_req < 1 || !seqs || !tokens || !n_tokens || !want_logits ||
        (!logits && std::any_of(want_logits, want_logits + n_req, [](int32_t w) { return w != 0; }))) {
        set_err(err, err_len, "td_work: null or empty argument");
        return -1;
    }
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
        // Passes of up to 512 words, ending on multiples of snapshot_block so
        // that a snapshot can be taken after each of them.
        const int widest = std::max(512 / e->snapshot_block, 1) * e->snapshot_block;
        int done = 0;
        while (done < n_tokens[r]) {
            int remaining = n_tokens[r] - done;
            const int room = widest - (positions[(size_t) r] + done) % widest;
            int nt = std::min(remaining, room);
            const bool last = done + nt == n_tokens[r];
            const bool want_out = last && want_logits[r] != 0;
            s->busy.store(1);
            s->mark_position = -1;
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
    const std::vector<ggml_tensor *> state = running_state(s);
    s->mark.resize(state.size());
    for (size_t i = 0; i < state.size(); ++i) {
        s->mark[i].resize(ggml_nbytes(state[i]));
        get_bytes(state[i], s->mark[i].data());
    }
    const int before = s->position;
    s->mark_position = before;
    const bool ok = run_chunk(e, s, before, tokens, n, logits, true, err, err_len);
    s->busy.store(0);
    if (ok) return 0;
    char again[8];
    td_take_back(s, again, (int) sizeof(again));       // a pass that broke off may have written part of the state
    return -1;
}

TD_API int td_take_back(td_seq * s, char * err, int err_len) {
    if (!s) { set_err(err, err_len, "td_take_back: null argument"); return -1; }
    int idle = 0;
    if (!s->busy.compare_exchange_strong(idle, 1)) { set_err(err, err_len, "td_take_back: sequence is being worked on"); return -1; }
    const std::vector<ggml_tensor *> state = running_state(s);
    const bool can = s->mark_position >= 0 && s->mark.size() == state.size();
    if (can) {
        for (size_t i = 0; i < state.size(); ++i) set_bytes(state[i], s->mark[i].data());
        s->position = s->mark_position;
        s->mark_position = -1;
    }
    s->busy.store(0);
    if (!can) { set_err(err, err_len, "td_take_back: there is no try to take back"); return -1; }
    return 0;
}

}  // extern "C"
