// Tokenizer for GPT-2 byte-level BPE GGUFs. The pre-tokenizer split is
// a hand-written scanner matching llama.cpp (src/llama-vocab.cpp in
// shan18/llama.cpp, nemotron-academia, MIT), selected by
// tokenizer.ggml.pre: pixtral -> TEKKEN; lfm2 and the other LLAMA3
// presets (llama3, llama-bpe, ...) -> the LLAMA3 regex set. Merges are
// ordered by tokenizer.ggml.scores (ignore_merges); the whole word is
// used when it is already a token.
//
// Dory's vocab is byte-level BPE: token strings hold raw UTF-8 bytes
// and decoding is plain concatenation.
#pragma once
#include "gguf_meta.h"
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace doryd {

class Tokenizer {
public:
    struct Spec {
        int bos_id = -1, eos_id = -1, unk_id = -1;
        bool add_bos = false, add_eos = false;
        std::string template_text;
        std::vector<int> eog_ids;  // eos + CONTROL tokens that end a turn
    };

    bool load(const GgufMeta & meta, std::string * error);
    const Spec & spec() const { return spec_; }
    int vocab_size() const { return (int) tokens_.size(); }
    bool has_token(int id) const { return id >= 0 && id < (int) tokens_.size(); }

    // Encode text (UTF-8) to token ids. `add_special` applies the
    // add_bos_token flag; callers encode prompt text with it and chat
    // generation without. Special tokens embedded in the text are
    // matched as single tokens (llama.cpp tokenizer_st_partition).
    std::vector<int> encode(const std::string & text, bool add_special = true) const;
    // Decode token ids to text (byte concatenation).
    std::string decode(const std::vector<int> & ids) const;
    std::string decode_one(int id) const;
    const std::string & token_text(int id) const { return tokens_.at(id); }
    // The id of a token by its exact text, -1 if there is none.
    int find_token(const std::string & text) const { auto it = token_to_id_.find(text); return it == token_to_id_.end() ? -1 : it->second; }

    // Byte-length of a single token's text (for text-stream accounting).
    size_t token_byte_len(int id) const { return tokens_.at(id).size(); }

private:
    struct Entry { std::string text; float score; int type; };
    std::vector<Entry> entries_;
    std::vector<std::string> tokens_;
    std::map<std::string, int> token_to_id_;
    std::map<std::pair<std::string, std::string>, int> merge_rank_;  // pair -> merges index
    bool use_merge_ranks_ = false;
    bool use_llama3_ = false;  // tokenizer.ggml.pre maps to the LLAMA3 regex
                               // (lfm2, llama3, llama-bpe, ...); else TEKKEN
    std::vector<std::string> specials_;  // sorted longest first
    std::array<bool, 256> special_first_{};  // bytes a special token can start with
    Spec spec_;

    // Encode text that contains no special token (pre-tokenizer split + BPE).
    void encode_regular(const std::string & text, std::vector<int> & out) const;
    void merge(const std::string & piece, std::vector<int> & out) const;
};

} // namespace doryd
