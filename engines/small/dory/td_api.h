// td_*: one plain C door for the small runners. libtetnic_dory (Dory 2.0, this
// folder) and libtetnic_jag (Jag, LFM3, ../jag) both implement this header; what
// the two do differently is said at the call. The model graphs follow
// shan18/llama.cpp (branch nemotron-academia), src/models/dory2.cpp and lfm3.cpp,
// and are used under the MIT licence; ggml is used under its own MIT licence. The
// door is the only contract: the caller supplies token ids and loop counts, and
// samples from the returned logits; the library owns the weights, the attention
// KV and the other state of each sequence.
//
// The caller owns the sequences' positions and prefix cache bookkeeping; the
// library owns the bytes. A sequence is one td_seq: its state advances on
// td_work, and can be copied, cut back and dropped without touching any
// other sequence.
//
// Loops belong to the sequence, fixed at td_open_seq: the conditioning of a
// pass depends on its total loop count, and a sequence that ran some words at
// 2 loops and others at 4 would leave loops 3 and 4 with missed updates. Jag
// has no loops: its only count is 1.
//
// A td_work call groups requests by their sequence's loop count and runs
// one pass per request within each group; sequences with different loop
// counts never share a pass. Batching several requests into a single graph
// pass is a later step.
//
// Threads: only one thread may call td_work on one engine at a time (a ggml
// context computes one graph at a time). Lifecycle calls (open_seq, copy,
// get_info, and close on an engine whose work thread is idle) may come from
// any thread; drop, reset and truncate of a sequence being worked on
// return an error rather than waiting or freeing under a running pass.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define TD_API __declspec(dllexport)
#else
#define TD_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TD_ABI_VERSION 3

/* The header's version, so a caller can check its copy against the library.
 * It grows with every change of a struct or of a call. */
TD_API uint32_t td_abi_version(void);

/* Backends are chosen by ggml underneath and discovered at start, so one
 * build per system is enough: a CPU build already carries both AVX2 and
 * AVX-512 kernels, and the GPU backends are picked from whatever the
 * machine offers. CPU is always available; METAL, CUDA and VULKAN are
 * available only where the platform offers them, and AUTO picks METAL on
 * Apple and otherwise the best GPU backend present, CPU as the floor. */
typedef enum td_backend {
    TD_BACKEND_CPU = 0,
    TD_BACKEND_METAL,
    TD_BACKEND_CUDA,
    TD_BACKEND_VULKAN,
    TD_BACKEND_AUTO
} td_backend;

typedef struct td_engine td_engine;  /* one opened model */
typedef struct td_seq td_seq;        /* one running sequence, its own state */

/* Open a GGUF of the library's model and load its weights onto the backend.
 * max_ctx is the largest position one sequence may reach. Saved states of a
 * sequence lie on multiples of snapshot_block and are taken while text is read:
 * where a td_work of more than one word begins or ends on such a multiple. Which
 * ones a longer td_work takes on its way depends on the passes it is cut into
 * (Dory: at every multiple; Jag: up to 512 words apart), so a caller that wants
 * one in a certain place ends its td_work there. A td_work of a single word and a
 * td_try take none: writing an answer does not push out the state at the end of
 * the prompt, which the next prompt needs when a part of the answer falls away.
 * Dory maps the file and reads it while it runs, so the file must not be cut
 * short before td_close; Jag has read all of it when td_open returns. */
TD_API int td_open(const char *gguf_path, td_backend backend, int n_threads,
                   int max_ctx, int snapshot_block, td_engine **out,
                   char *err, int err_len);
/* Free the engine and every sequence still attached to it. */
TD_API void td_close(td_engine *e);

typedef struct td_info {
    int vocab_size;
    int hidden_size;
    /* Jag counts all its layers as recurrent, the other two are 0 */
    int n_input_layers;
    int n_recurrent_layers;
    int n_output_layers;
    int max_loops;
    /* attention KV kept per loop (1) or shared across loops on the physical layer (0) */
    int cache_per_loop;
    /* bytes of state a sequence holds while it is running, for the file's
     * maximum loop count (a sequence opened with fewer loops holds less) */
    int64_t state_bytes_per_seq;
    /* bytes of one stored snapshot of a sequence: its running state without
     * the KV, which stays in place */
    int64_t snapshot_bytes_per_seq;
    /* the GGUF's general.architecture ("dory2", "lfm3"); a string owned by the
     * engine, valid until td_close */
    const char * architecture;
} td_info;

/* Fill info from the file's metadata and the state it implies. */
TD_API int td_get_info(td_engine *e, td_info *info);

/* Make a new empty sequence at position 0, state zeroed. Loops is its loop
 * count for every word it ever runs (1 to the file's maximum); keeping at
 * most max_snapshots snapshots per sequence (0 keeps none: cutting back
 * then rewinds to position 0 only). */
TD_API int td_open_seq(td_engine *e, int loops, int max_snapshots, td_seq **out,
                       char *err, int err_len);
/* Free one sequence's state without touching any other. An error, not a
 * silent free, if the sequence is currently being worked on: a cancelled
 * request calling here must not free memory under a running pass. */
TD_API int td_drop_seq(td_seq *s, char *err, int err_len);
/* Duplicate a sequence's state, position and loop count, and return the copy. */
TD_API int td_copy_seq(td_seq *src, td_seq **dst, char *err, int err_len);
/* Zero a sequence's state and rewind it to position 0. An error if the
 * sequence is currently being worked on. */
TD_API int td_reset_seq(td_seq *s, char *err, int err_len);
/* Cut a sequence back to at most position pos by restoring the newest
 * snapshot at or before pos (position 0 when none is stored) and returning
 * it in *reached. The caller prefills the inputs between *reached and pos
 * itself, so cutting back and prefilling are the one computation. */
TD_API int td_truncate_seq(td_seq *s, int pos, int *reached,
                           char *err, int err_len);

/* One call for all the work: each request brings n >= 1 tokens (a chunk or
 * one word) and gets its own loop count from its sequence. Tokens are
 * packed in request order: request r reads tokens[q_start[r] .. q_start[r] +
 * n_tokens[r]) with q_start the sum of the counts before it. If
 * want_logits[r] is set, row r of the logits buffer (n_req rows of vocab
 * floats) is written with the logits after the request's last token; without
 * any wanted row logits may be NULL.
 * Every request is checked (position inside max_ctx, token ids inside the
 * vocabulary, one sequence each) before the pass starts; a bad request
 * aborts the call and the error names its index, so one bad request never
 * spoils the others. */
TD_API int td_work(td_engine *e, int n_req, td_seq **seqs, const int32_t *tokens,
                   const int32_t *n_tokens, const int32_t *want_logits,
                   float *logits, char *err, int err_len);

/* Try words that are only guessed. Runs n words of one sequence in one pass and
 * writes a row of logits for EVERY word (n rows of vocab floats): row i is what
 * comes after word i, so the caller sees how far its guesses were right. The
 * pass goes over n words at once, which costs little more than one word on most
 * machines.
 *
 * If all n words stand, there is nothing more to do. If not, td_take_back puts
 * the sequence back to where it was before the try; the caller hands the right
 * words in again, best at the front of its next try. The running state can not
 * be cut in the middle of a pass, so there is no "keep the first m".
 * Words to repeat pile up while guesses stay wrong: after some (8, say) try
 * the certain words alone, without a guess, and nothing is left to repeat.
 *
 * The words are the same as one by one only if the file keeps the KV of each
 * loop (cache_per_loop) or the sequence runs one loop. With one KV for all
 * loops the numbers depend on how the words are cut into passes.
 *
 * n is at most TD_MAX_TRY. Any other call that changes the sequence ends the
 * possibility to take back. */
#define TD_MAX_TRY 64
TD_API int td_try(td_engine *e, td_seq *s, const int32_t *tokens, int n,
                  float *logits, char *err, int err_len);
TD_API int td_take_back(td_seq *s, char *err, int err_len);

#ifdef __cplusplus
}
#endif
