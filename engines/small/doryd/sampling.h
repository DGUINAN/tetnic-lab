// The sampling fields of a chat request (names and meaning as in vLLM) and the
// choice of the next token from a row of logits.
#pragma once
#include "msgpack.h"
#include <cstdint>
#include <string>
#include <vector>

namespace doryd {

struct Sampling {
    double temperature = 1.0;
    double top_p = 1.0;
    int64_t top_k = -1;          // <= 0: off
    double min_p = 0.0;
    double presence_penalty = 0.0, frequency_penalty = 0.0, repetition_penalty = 1.0;
    int64_t max_tokens = 8192;
    int64_t seed = -1;           // < 0: a new one per chat
    bool ignore_eos = false;
    std::vector<std::string> stop;
    std::vector<int> stop_token_ids;
};

// PCG32: small, portable, the same words for the same seed everywhere.
class Pcg {
public:
    explicit Pcg(uint64_t seed) : state_(seed) { next(); }
    uint32_t next();
    double uniform() { return (next() >> 8) * (1.0 / 16777216.0); }  // [0, 1)
private:
    uint64_t state_;
};

// Reads the request's fields over `defaults`; false and `error` on a bad value.
bool parse_sampling(const MpValue * map, const Sampling & defaults, Sampling * out, std::string * error);

// `prompt` and `output` are the chat's tokens so far, for the penalties.
// `logits` is changed in place. -1 if its best value is no finite number.
int32_t sample(std::vector<float> & logits, const Sampling & sp, const std::vector<int32_t> & prompt,
               const std::vector<int32_t> & output, Pcg & rng);

} // namespace doryd
