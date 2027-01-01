#include "sampling.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>

namespace doryd {

uint32_t Pcg::next() {
    const uint64_t old = state_;
    state_ = old * 6364136223846793005ULL + 0xDA3E39CB94B95BDBULL;
    const uint32_t x = (uint32_t) (((old >> 18) ^ old) >> 27), rot = (uint32_t) (old >> 59);
    return (x >> rot) | (x << ((-rot) & 31));
}

bool parse_sampling(const MpValue * map, const Sampling & defaults, Sampling * out, std::string * error) {
    *out = defaults;
    if (!map || map->kind == MpValue::NIL) return true;
    if (map->kind != MpValue::MAP) { *error = "sampling must be a map"; return false; }
    const auto field = [&](const char * key) -> const MpValue * {
        const auto it = map->map.find(key);
        return it == map->map.end() || it->second.kind == MpValue::NIL ? nullptr : &it->second;
    };
    const auto number = [&](const char * key, double lo, double hi, double * to) {
        const MpValue * v = field(key);
        if (!v) return true;
        if (v->kind != MpValue::INT && v->kind != MpValue::FLOAT) { *error = std::string(key) + " must be a number"; return false; }
        const double d = v->kind == MpValue::INT ? (double) v->i : v->d;
        if (!(d >= lo && d <= hi)) { *error = std::string(key) + " is out of range"; return false; }
        *to = d;
        return true;
    };
    const auto whole = [&](const char * key, int64_t * to) {
        const MpValue * v = field(key);
        if (!v) return true;
        if (v->kind != MpValue::INT) { *error = std::string(key) + " must be a whole number"; return false; }
        *to = v->i;
        return true;
    };
    if (!number("temperature", 0, 100, &out->temperature) || !number("top_p", 0, 1, &out->top_p) || !number("min_p", 0, 1, &out->min_p) ||
        !number("presence_penalty", -2, 2, &out->presence_penalty) || !number("frequency_penalty", -2, 2, &out->frequency_penalty) ||
        !number("repetition_penalty", 0.01, 10, &out->repetition_penalty) || !whole("top_k", &out->top_k) || !whole("seed", &out->seed) ||
        !whole("max_tokens", &out->max_tokens)) return false;
    if (out->max_tokens < 1) { *error = "max_tokens must be at least 1"; return false; }
    if (const MpValue * v = field("ignore_eos")) out->ignore_eos = v->kind == MpValue::BOOL && v->b;
    if (const MpValue * v = field("stop")) {
        if (v->kind == MpValue::STR && !v->s.empty()) out->stop.push_back(v->s);
        for (const MpValue & e : v->arr) if (e.kind == MpValue::STR && !e.s.empty()) out->stop.push_back(e.s);
    }
    if (const MpValue * v = field("stop_token_ids"))
        for (const MpValue & e : v->arr) if (e.kind == MpValue::INT) out->stop_token_ids.push_back((int) e.i);
    return true;
}

int32_t sample(std::vector<float> & logits, const Sampling & sp, const std::vector<int32_t> & prompt,
               const std::vector<int32_t> & output, Pcg & rng) {
    // Quantized weights turn NaN into 0 on a processor: a row of one and the same number says as little as NaN.
    if (std::all_of(logits.begin(), logits.end(), [&](float x) { return x == logits[0]; })) return -1;
    if (sp.repetition_penalty != 1.0) {
        std::vector<bool> seen(logits.size());
        for (const auto * ids : { &prompt, &output })
            for (int32_t t : *ids) {
                if (seen[(size_t) t]) continue;
                seen[(size_t) t] = true;
                float & x = logits[(size_t) t];
                x = (float) (x > 0 ? x / sp.repetition_penalty : x * sp.repetition_penalty);
            }
    }
    if (sp.presence_penalty != 0 || sp.frequency_penalty != 0) {
        std::map<int32_t, int> times;
        for (int32_t t : output) ++times[t];
        for (const auto & p : times) logits[(size_t) p.first] -= (float) (sp.presence_penalty + sp.frequency_penalty * p.second);
    }
    size_t top = 0;
    for (size_t i = 1; i < logits.size(); ++i) if (logits[i] > logits[top] || std::isnan(logits[top])) top = i;
    if (!std::isfinite(logits[top])) return -1;
    if (sp.temperature <= 0) return (int32_t) top;

    // Probabilities relative to the best token; all tokens below 1e-13 of it
    // together weigh less than the last of the 24 random bits.
    struct Item { double p; int32_t id; bool operator>(const Item & o) const { return p > o.p || (p == o.p && id < o.id); } };
    std::vector<Item> items;
    const float best = logits[top];
    const float floor = (float) (best - 30.0 * sp.temperature);
    for (size_t i = 0; i < logits.size(); ++i)
        if (logits[i] >= floor) items.push_back({ std::exp(((double) logits[i] - best) / sp.temperature), (int32_t) i });
    std::sort(items.begin(), items.end(), std::greater<Item>());
    if (sp.top_k > 0 && items.size() > (size_t) sp.top_k) items.resize((size_t) sp.top_k);
    double sum = 0;
    for (const Item & it : items) sum += it.p;
    double kept = 0;
    size_t n = 0;
    while (n < items.size() && (n == 0 || (kept < sp.top_p * sum && items[n].p >= sp.min_p))) kept += items[n++].p;
    double at = rng.uniform() * kept;
    for (size_t i = 0; i < n; ++i) if ((at -= items[i].p) < 0) return items[i].id;
    return items[n - 1].id;
}

} // namespace doryd
