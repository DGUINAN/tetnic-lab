// vt_*: the step API tetnic-vllm's `vllm-veltra` plugin calls (one vLLM scheduler step = one vt_step).
//
// Ownership: vLLM owns BLOCK IDS (allocation, prefix-cache hashing, sharing, eviction); Veltra owns the BYTES. The plugin hands
// Veltra the buffer vLLM allocated for its virtual attention layer. Block b's int8 K/V live entirely in page b of that buffer
// ([k|v][layer][kv_head][block_size][head_dim], KvCache::init_paged_page): vLLM overlays attention and state pages in one buffer and may
// zero or copy whole pages, so a block owns nothing outside its page. The per-row fp32 scales stay in a Veltra-owned side array of the
// same page shape (info "scale_bytes_per_position" per position, outside vLLM's accounting). vLLM never interprets the contents.
//
// P1 scope: exact routing, greedy or sampled by vLLM (Veltra returns logits), requests run one after the other inside a step.
// Hybrid models (Qwen4) keep their recurrent DeltaNet / PLE / QSA state in Veltra-owned state slots chosen by the caller
// (vLLM's state slot index); prefix caching of that state is the next step.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define VT_API __declspec(dllexport)
#else
#define VT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vt_engine vt_engine;

// threads <= 0: physical cores. max_ctx: the largest context one request may reach (sizes per-slot QSA caches).
VT_API vt_engine* vt_open(const char* vlt_path, int threads, int max_ctx, char* err, int err_len);
VT_API void vt_close(vt_engine* e);
// {"vocab":..,"hidden":..,"kv_layers":..,"kv_heads":..,"head_dim":..,"nb":..,"hybrid":true|false,"block_align":128,...}
VT_API int vt_info_json(vt_engine* e, char* out, int cap);
// The .vlt file's own metadata JSON (architecture fields, max_position_embeddings, token ids). Returns the full length.
VT_API int vt_meta_json(vt_engine* e, char* out, int cap);
// Bytes of one vLLM page = one block of `block_size` positions (all KV layers, K+V int8; = page_heads * block_size * head_dim).
// block_size % 128 == 0. A vLLM AttentionSpec(num_kv_heads=page_heads, head_size=head_dim, head_size_v=0, dtype=int8) has this page.
VT_API int64_t vt_kv_bytes_per_block(vt_engine* e, int block_size);
// Use `raw` (>= num_blocks * vt_kv_bytes_per_block) as the KV pool. 0 = ok.
VT_API int vt_bind_kv(vt_engine* e, void* raw, int64_t bytes, int num_blocks, int block_size, char* err, int err_len);
// Hybrid models: number of independent state slots (one per running request). Non-hybrid: no-op. 0 = ok.
VT_API int vt_set_state_slots(vt_engine* e, int n_slots, char* err, int err_len);
// Reset a state slot (a new request, or a request that restarts from position 0).
VT_API void vt_reset_slot(vt_engine* e, int slot);

// One scheduler step over n_req requests. Request r runs tokens[q_start[r] .. q_start[r+1]) at positions start_pos[r] + i,
// with block table block_tables[r * bt_stride .. + n_blocks[r]) and state slot slots[r] (hybrid only; may be NULL otherwise).
// logits: n_req rows of `vocab` floats, the logits after the LAST token of each request. 0 = ok.
VT_API int vt_step(vt_engine* e, int n_req, const int32_t* q_start, const int32_t* tokens, const int32_t* start_pos,
                   const int32_t* block_tables, int bt_stride, const int32_t* n_blocks, const int32_t* slots,
                   float* logits, char* err, int err_len);

// Hybrid prefix cache: vt_step keeps the recurrent state at the end of every completed block (keyed by its block id, budget
// VELTRA_SNAP_MB). A request whose first `pos` positions (a multiple of block_size) are served from vLLM's prefix cache starts with
// vt_restore on its fresh slot. A snapshot that was evicted is rebuilt from the stored block tokens (one prefill of the prefix, into
// scratch pages). 0 = ok, 2 = neither snapshot nor tokens for that prefix, 1 = error.
VT_API int vt_restore(vt_engine* e, int slot, const int32_t* table, int n_blocks, int pos, char* err, int err_len);
// Snapshot budget in MB (0 = keep none: prefix caching off).
VT_API void vt_set_snapshot_budget(vt_engine* e, int64_t mb);
// Drop every state snapshot (block tokens stay: the next cache hit recomputes). Tests / memory pressure.
VT_API void vt_drop_snapshots(vt_engine* e);
// {"snapshots":..,"snapshot_mb":..,"saved":..,"hits":..,"misses":..,"evicted":..}
VT_API int vt_stats_json(vt_engine* e, char* out, int cap);

#ifdef __cplusplus
}
#endif
