#include "tokenizer.h"
#include "unicode_ln.h"
#include <algorithm>
#include <array>
#include <limits>
#include <queue>

namespace doryd {
namespace {

// ---- UTF-8 helpers ---------------------------------------------------
bool utf8_decode(const char * p, size_t avail, uint32_t * cp, size_t * len) {
    if (avail == 0) return false;
    unsigned char c = (unsigned char) p[0];
    if (c < 0x80) { *cp = c; *len = 1; return true; }
    int need; uint32_t v;
    if ((c & 0xE0) == 0xC0) { need = 1; v = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { need = 2; v = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { need = 3; v = c & 0x07; }
    else return false;
    if (avail < (size_t) (need + 1)) return false;
    for (int i = 1; i <= need; ++i) {
        unsigned char cc = (unsigned char) p[i];
        if ((cc & 0xC0) != 0x80) return false;
        v = (v << 6) | (cc & 0x3F);
    }
    *cp = v; *len = (size_t) need + 1; return true;
}
struct CpOff { uint32_t cp; size_t off; };
std::vector<CpOff> decode_utf8(const std::string & s) {
    std::vector<CpOff> out; size_t i = 0;
    while (i < s.size()) {
        uint32_t cp; size_t len;
        if (utf8_decode(s.data() + i, s.size() - i, &cp, &len)) { out.push_back({cp, i}); i += len; }
        else { out.push_back({0xFFFD, i}); ++i; }
    }
    return out;
}

bool is_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f'
        || cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A)
        || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
} // namespace

bool Tokenizer::load(const GgufMeta & meta, std::string * error) {
    auto get_arr = [&](const char * key, bool * ok) {
        auto it = meta.kv.find(key);
        if (it == meta.kv.end() || it->second.kind != KvValue::ARRAY) { *ok = false; return KvValue(); }
        *ok = true; return it->second;
    };
    bool ok = false;
    KvValue vtok = get_arr("tokenizer.ggml.tokens", &ok);
    if (!ok || vtok.strs.empty()) { *error = "tokenizer.ggml.tokens missing"; return false; }
    KvValue vscore = get_arr("tokenizer.ggml.scores", &ok);
    bool have_scores = ok && vscore.floats.size() == vtok.strs.size();
    KvValue vtype = get_arr("tokenizer.ggml.token_type", &ok);
    if (!ok) { *error = "tokenizer.ggml.token_type missing"; return false; }
    KvValue vmerges = get_arr("tokenizer.ggml.merges", &ok);
    bool have_merges = ok && !vmerges.strs.empty();
    // Dory's GGUF carries merges but no scores: BPE then follows merge
    // order (what llama.cpp does when scores are absent).
    if (!have_scores && !have_merges) { *error = "neither tokenizer.ggml.scores nor merges present"; return false; }
    use_merge_ranks_ = !have_scores && have_merges;
    if (use_merge_ranks_) {
        for (size_t r = 0; r < vmerges.strs.size(); ++r) {
            const std::string & m = vmerges.strs[r];
            size_t sp = m.find(' ');
            if (sp == std::string::npos) continue;
            merge_rank_[{m.substr(0, sp), m.substr(sp + 1)}] = (int) r;
        }
    }
    tokens_ = vtok.strs;
    entries_.resize(tokens_.size());
    for (size_t i = 0; i < tokens_.size(); ++i) {
        entries_[i].text = tokens_[i];
        entries_[i].score = (vscore.floats.size() == tokens_.size()) ? (float) vscore.floats[i] : 0.f;
        entries_[i].type = (vtype.ints.size() == tokens_.size()) ? (int) vtype.ints[i] : 1;
        token_to_id_[entries_[i].text] = (int) i;
    }
    const std::string pre = gguf_get_str(meta, "tokenizer.ggml.pre");
    use_llama3_ = pre == "lfm2" || pre == "llama3" || pre == "llama-v3" ||
                  pre == "llama-bpe" || pre == "falcon3" || pre == "falcon-h1" ||
                  pre == "midm-2.0" || pre == "jina-v5-nano";
    spec_.bos_id = gguf_get_int(meta, "tokenizer.ggml.bos_token_id", -1);
    spec_.eos_id = gguf_get_int(meta, "tokenizer.ggml.eos_token_id", -1);
    spec_.unk_id = gguf_get_int(meta, "tokenizer.ggml.unknown_token_id", -1);
    spec_.add_bos = gguf_get_bool(meta, "tokenizer.ggml.add_bos_token", false);
    spec_.add_eos = gguf_get_bool(meta, "tokenizer.ggml.add_eos_token", false);
    spec_.template_text = gguf_get_str(meta, "tokenizer.chat_template");
    for (size_t i = 0; i < tokens_.size(); ++i) {
        if (entries_[i].type == 3 /*CONTROL*/ || entries_[i].type == 4 /*USER_DEFINED*/) {
            specials_.push_back(tokens_[i]);
            if (entries_[i].type == 3 && (int) i != spec_.eos_id) spec_.eog_ids.push_back((int) i);
        }
    }
    if (spec_.eos_id >= 0) spec_.eog_ids.push_back(spec_.eos_id);
    std::sort(spec_.eog_ids.begin(), spec_.eog_ids.end());
    spec_.eog_ids.erase(std::unique(spec_.eog_ids.begin(), spec_.eog_ids.end()), spec_.eog_ids.end());
    std::sort(specials_.begin(), specials_.end(),
              [](const std::string & a, const std::string & b) { return a.size() > b.size(); });
    for (const auto & sp : specials_) if (!sp.empty()) special_first_[(unsigned char) sp[0]] = true;
    return true;
}

namespace {
template <size_t N> bool in_ranges(const uint32_t (&runs)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp > runs[mid][1]) lo = mid + 1; else hi = mid;
    }
    return lo < N && cp >= runs[lo][0];
}
// Cuts text into the pieces that are merged on their own: half-open ranges of
// code points. The two patterns of llama.cpp, arms in this order:
// LLAMA3 (pre=llama3, lfm2, llama-bpe, ...)
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
//   | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3}
//   |  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// TEKKEN (pre=pixtral), X = a letter or mark but a-z, x = a letter or mark but A-Z
//   [^\r\n\p{L}\p{N}]?X*x+ | [^\r\n\p{L}\p{N}]?X+x* | \p{N}
//   |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::pair<size_t, size_t>> pieces(const std::vector<CpOff> & cps, bool llama3) {
    std::vector<std::pair<size_t, size_t>> out;
    const size_t n = cps.size();
    const auto cp = [&](size_t k) { return k < n ? cps[k].cp : 0; };
    const auto letter = [&](size_t k) { return k < n && in_ranges(kLetters, cps[k].cp); };
    const auto word_part = [&](size_t k) { return letter(k) || (!llama3 && k < n && in_ranges(kMarks, cps[k].cp)); };
    const auto number = [&](size_t k) { return k < n && in_ranges(kNumbers, cps[k].cp); };
    const auto space = [&](size_t k) { return k < n && is_space_cp(cps[k].cp); };
    const auto newline = [&](size_t k) { return k < n && (cps[k].cp == '\r' || cps[k].cp == '\n'); };
    const auto symbol = [&](size_t k) { return k < n && !space(k) && !letter(k) && !number(k); };
    const auto small = [&](size_t k) { return cp(k) >= 'a' && cp(k) <= 'z'; };
    const auto capital = [&](size_t k) { return cp(k) >= 'A' && cp(k) <= 'Z'; };
    const auto lower = [&](size_t k) { return capital(k) ? cp(k) + 32 : cp(k); };
    for (size_t i = 0; i < n;) {
        const size_t start = i;
        const uint32_t a = llama3 && cp(i) == '\'' ? lower(i + 1) : 0, b = a ? lower(i + 2) : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') {
            i += 2;
        } else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
            i += 3;
        } else if (word_part(i) || (!newline(i) && !number(i) && word_part(i + 1))) {
            if (!word_part(i)) ++i;
            const size_t word = i;
            if (llama3) {
                while (letter(i)) ++i;
            } else {
                while (word_part(i) && !small(i)) ++i;
                const size_t head = i;
                while (word_part(i) && !capital(i)) ++i;
                if (i == head) {  // X*x+ gives letters back until its x+ has one
                    while (i > word && capital(i - 1)) --i;
                    if (i == word) i = head;
                }
            }
        } else if (number(i)) {
            while (i < start + (llama3 ? 3 : 1) && number(i)) ++i;
        } else if (symbol(i) || (cp(i) == ' ' && symbol(i + 1))) {
            for (++i; symbol(i);) ++i;
            while (newline(i) || (!llama3 && cp(i) == '/')) ++i;
        } else {
            size_t end = i, after_newline = 0;
            for (; space(end); ++end) if (newline(end)) after_newline = end + 1;
            if (after_newline) i = after_newline;
            else i = end < n && end - start > 1 ? end - 1 : end;   // the last space belongs to the next word
        }
        out.emplace_back(start, i);
    }
    return out;
}
} // namespace

// GPT-2 bytes_to_unicode table: bytes 33-126, 161-172, 174-255 map
// to the same codepoint; other bytes get codepoints 256 and up in
// order. Token strings are written in this mapped space.
std::array<uint32_t, 256> bytes_to_unicode_table() {
    std::array<uint32_t, 256> bs{}; size_t n = 0;
    for (uint32_t b = 0; b < 256; ++b)
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) bs[b] = b;
    for (uint32_t b = 0; b < 256; ++b) {
        bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (!printable) bs[b] = 256 + (uint32_t) n++;
    }
    return bs;
}
std::string bytes_to_unicode(const std::string & text) {
    static const auto table = bytes_to_unicode_table();
    std::string out;
    for (unsigned char b : text) {
        uint32_t cp = table[b];
        if (cp < 0x80) out += (char) cp;
        else if (cp < 0x800) { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
        else { out += (char) (0xE0 | (cp >> 12)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
    }
    return out;
}
std::string unicode_to_bytes(const std::string & text) {
    static const auto reverse = [] {
        const auto table = bytes_to_unicode_table();
        std::array<int, 1024> r;
        r.fill(-1);
        for (int i = 0; i < 256; ++i) r[table[(size_t) i]] = i;
        return r;
    }();
    std::string out;
    size_t j = 0;
    while (j < text.size()) {
        uint32_t cp; size_t len = 0;
        if (!utf8_decode(text.data() + j, text.size() - j, &cp, &len)) { out += text[j]; ++j; continue; }
        if (cp < 1024 && reverse[cp] >= 0) out += (char) reverse[cp];
        else out.append(text, j, len);  // not in the table: as it stands
        j += len;
    }
    return out;
}

void Tokenizer::encode_regular(const std::string & raw, std::vector<int> & out) const {
    if (raw.empty()) return;
    // chunk on the RAW text's codepoints (bytes_to_unicode maps multibyte
    // sequences to codepoints like © that are not \p{L}, which would split
    // letter runs), then map each chunk through bytes_to_unicode.
    std::vector<CpOff> cps = decode_utf8(raw);
    for (auto & chk : pieces(cps, use_llama3_)) {
        size_t begin = cps[chk.first].off;
        size_t end = chk.second < cps.size() ? cps[chk.second].off : raw.size();
        std::string piece = bytes_to_unicode(raw.substr(begin, end - begin));
        auto it = token_to_id_.find(piece);
        if (it != token_to_id_.end()) { out.push_back(it->second); continue; }  // whole-word fast path
        merge(piece, out);
    }
}

// BPE: the best pair of neighbours is joined first, the leftmost of equals, until no pair is a token. A queue holds
// the pairs, so a long piece (text without spaces) takes n log n steps.
void Tokenizer::merge(const std::string & piece, std::vector<int> & out) const {
    struct Part { size_t at, len; int prev, next; };  // len 0: joined to the one before
    struct Pair { double rank; int left, right; size_t len; };
    const auto later = [](const Pair & a, const Pair & b) { return a.rank > b.rank || (a.rank == b.rank && a.left > b.left); };
    std::vector<Part> parts;
    std::priority_queue<Pair, std::vector<Pair>, decltype(later)> queue(later);
    for (size_t j = 0; j < piece.size();) {
        uint32_t cp;
        size_t len = 1;
        if (!utf8_decode(piece.data() + j, piece.size() - j, &cp, &len)) len = 1;
        parts.push_back({ j, len, (int) parts.size() - 1, (int) parts.size() + 1 });
        j += len;
    }
    parts.back().next = -1;
    const auto text = [&](int k) { return piece.substr(parts[(size_t) k].at, parts[(size_t) k].len); };
    const auto look = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        double rank;
        if (use_merge_ranks_) {
            const auto it = merge_rank_.find({ text(left), text(right) });
            if (it == merge_rank_.end()) return;
            rank = it->second;
        } else {
            const auto it = token_to_id_.find(text(left) + text(right));
            if (it == token_to_id_.end() || !(entries_[(size_t) it->second].score > -std::numeric_limits<float>::infinity())) return;
            rank = -(double) entries_[(size_t) it->second].score;
        }
        queue.push({ rank, left, right, parts[(size_t) left].len + parts[(size_t) right].len });
    };
    for (int k = 0; k + 1 < (int) parts.size(); ++k) look(k, k + 1);
    while (!queue.empty()) {
        const Pair p = queue.top();
        queue.pop();
        Part & l = parts[(size_t) p.left], & r = parts[(size_t) p.right];
        if (!l.len || !r.len || l.len + r.len != p.len) continue;  // one of them was joined meanwhile
        l.len += r.len;
        r.len = 0;
        l.next = r.next;
        if (r.next >= 0) parts[(size_t) r.next].prev = p.left;
        look(l.prev, p.left);
        look(p.left, l.next);
    }
    for (int k = 0; k >= 0; k = parts[(size_t) k].next) {
        const auto it = token_to_id_.find(text(k));
        if (it != token_to_id_.end()) out.push_back(it->second);  // a byte without a token is left out
    }
}

std::vector<int> Tokenizer::encode(const std::string & text, bool add_special) const {
    std::vector<int> out;
    if (add_special && spec_.add_bos && spec_.bos_id >= 0) out.push_back(spec_.bos_id);
    size_t plain = 0;  // start of the text not yet encoded
    for (size_t at = 0; at < text.size();) {
        const std::string * hit = nullptr;
        if (special_first_[(unsigned char) text[at]])
            for (const auto & sp : specials_)  // longest first
                if (text.compare(at, sp.size(), sp) == 0) { hit = &sp; break; }
        if (!hit) { ++at; continue; }
        encode_regular(text.substr(plain, at - plain), out);
        out.push_back(token_to_id_.at(*hit));
        plain = at += hit->size();
    }
    encode_regular(text.substr(plain), out);
    if (add_special && spec_.add_eos && spec_.eos_id >= 0) out.push_back(spec_.eos_id);
    return out;
}

std::string Tokenizer::decode(const std::vector<int> & ids) const {
    std::string out;
    for (int id : ids) out += decode_one(id);
    return out;
}
// Special tokens stand in the vocabulary as they are, all others in the table's letters.
std::string Tokenizer::decode_one(int id) const {
    if (!has_token(id)) return "";
    const Entry & e = entries_[(size_t) id];
    return e.type == 3 || e.type == 4 ? e.text : unicode_to_bytes(e.text);
}

} // namespace doryd
