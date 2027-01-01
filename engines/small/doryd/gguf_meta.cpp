#include "gguf_meta.h"
#include <cstdio>
#include <cstring>

namespace doryd {

namespace {

struct Reader {
    FILE * f;
    bool ok = true;
    std::string error;
    bool rd(void * dst, size_t n) {
        if (!f || std::fread(dst, 1, n, f) != n) { ok = false; error = "short read in GGUF header"; return false; }
        return true;
    }
    template <typename T> bool u(T * out) { return rd(out, sizeof(T)); }
    bool str(std::string * out) {
        uint64_t n = 0; if (!u(&n)) return false;
        if (n > (uint64_t) (1 << 28)) { ok = false; error = "implausible string length"; return false; }
        out->resize((size_t) n);
        return n ? rd(&(*out)[0], (size_t) n) : true;
    }
};

bool read_value(Reader & r, int type, KvValue * v) {
    switch (type) {
        case 0: { uint8_t x; if (!r.u(&x)) return false; v->kind = KvValue::UINT8; v->u = x; v->i = x; break; }
        case 1: { int8_t x; if (!r.u(&x)) return false; v->kind = KvValue::INT8; v->i = x; v->u = (uint64_t) x; break; }
        case 2: { uint16_t x; if (!r.u(&x)) return false; v->kind = KvValue::UINT16; v->u = x; v->i = x; break; }
        case 3: { int16_t x; if (!r.u(&x)) return false; v->kind = KvValue::INT16; v->i = x; v->u = (uint64_t) x; break; }
        case 4: { uint32_t x; if (!r.u(&x)) return false; v->kind = KvValue::UINT32; v->u = x; v->i = x; break; }
        case 5: { int32_t x; if (!r.u(&x)) return false; v->kind = KvValue::INT32; v->i = x; v->u = (uint64_t) x; break; }
        case 6: { float x; if (!r.u(&x)) return false; v->kind = KvValue::FLOAT32; v->d = x; break; }
        case 7: { uint8_t x; if (!r.u(&x)) return false; v->kind = KvValue::BOOL; v->b = x != 0; break; }
        case 8: v->kind = KvValue::STRING; if (!r.str(&v->s)) return false; break;
        case 9: {
            int et = 0; if (!r.u(&et)) return false;
            uint64_t cnt = 0; if (!r.u(&cnt)) return false;
            if (cnt > (uint64_t) (1 << 26)) { r.ok = false; r.error = "implausible array length"; return false; }
            v->kind = KvValue::ARRAY;
            switch (et) {
                case 0: v->elem_kind = KvValue::UINT8; v->bytes.resize((size_t) cnt);
                    if (cnt && !r.rd(v->bytes.data(), (size_t) cnt)) return false;
                    break;
                case 1: case 2: case 3: case 4: case 5: case 10: case 11: {
                    v->elem_kind = KvValue::INT32;
                    for (uint64_t k = 0; k < cnt; ++k) {
                        // read into int64 via the right width
                        int64_t x = 0;
                        switch (et) {
                            case 1: { int8_t t; if (!r.u(&t)) return false; x = t; break; }
                            case 2: { uint16_t t; if (!r.u(&t)) return false; x = t; break; }
                            case 3: { int16_t t; if (!r.u(&t)) return false; x = t; break; }
                            case 4: { uint32_t t; if (!r.u(&t)) return false; x = t; break; }
                            case 5: { int32_t t; if (!r.u(&t)) return false; x = t; break; }
                            case 10: { uint64_t t; if (!r.u(&t)) return false; x = (int64_t) t; break; }
                            case 11: if (!r.u(&x)) return false; break;
                        }
                        v->ints.push_back(x);
                    } break; }
                case 6: case 12: {
                    v->elem_kind = KvValue::FLOAT32;
                    for (uint64_t k = 0; k < cnt; ++k) {
                        double x; if (et == 6) { float t; if (!r.u(&t)) return false; x = t; }
                        else if (!r.u(&x)) return false;
                        v->floats.push_back(x);
                    } break; }
                case 8:
                    v->elem_kind = KvValue::STRING;
                    for (uint64_t k = 0; k < cnt; ++k) { std::string s2; if (!r.str(&s2)) return false; v->strs.push_back(std::move(s2)); }
                    break;
                case 7:
                    v->elem_kind = KvValue::BOOL;
                    for (uint64_t k = 0; k < cnt; ++k) { uint8_t t; if (!r.u(&t)) return false; v->ints.push_back(t ? 1 : 0); }
                    break;
                default: r.ok = false; r.error = "unsupported array element type"; return false;
            }
            break; }
        case 10: { uint64_t x; if (!r.u(&x)) return false; v->kind = KvValue::UINT64; v->u = x; v->i = (int64_t) x; break; }
        case 11: { int64_t x; if (!r.u(&x)) return false; v->kind = KvValue::INT64; v->i = x; v->u = (uint64_t) x; break; }
        case 12: { double x; if (!r.u(&x)) return false; v->kind = KvValue::FLOAT64; v->d = x; break; }
        default: r.ok = false; r.error = "unknown GGUF KV type"; return false;
    }
    return true;
}

} // namespace

bool gguf_read_meta(const char * path, GgufMeta * out) {
    Reader r{std::fopen(path, "rb"), true, ""};
    if (!r.f) { out->error = "cannot open GGUF file"; return false; }
    char magic[4]; uint32_t version = 0; uint64_t n_tensors = 0, n_kv = 0;
    if (!r.rd(magic, 4) || !r.u(&version) || !r.u(&n_tensors) || !r.u(&n_kv)) { std::fclose(r.f); out->error = r.error; return false; }
    if (std::memcmp(magic, "GGUF", 4) != 0) { std::fclose(r.f); out->error = "not a GGUF file"; return false; }
    out->version = version; out->n_tensors = n_tensors;
    for (uint64_t k = 0; k < n_kv && r.ok; ++k) {
        std::string key; if (!r.str(&key)) break;
        uint32_t type = 0; if (!r.u(&type)) break;
        KvValue v; if (!read_value(r, (int) type, &v)) break;
        out->kv[key] = std::move(v);
    }
    if (!r.ok) { std::fclose(r.f); out->error = r.error; return false; }
    // Tensor infos: name, ndims, ne[], type, offset. Track alignment so
    // data_offset (first tensor payload) is found; we only need the
    // offset to the end of the header block.
    uint64_t global_alignment = 32;
    auto it = out->kv.find("general.alignment");
    if (it != out->kv.end() && it->second.kind != KvValue::ARRAY) global_alignment = it->second.u;
    for (uint64_t t = 0; t < n_tensors && r.ok; ++t) {
        std::string name; if (!r.str(&name)) break;
        uint32_t ndims = 0; if (!r.u(&ndims)) break;
        for (uint32_t d = 0; d < ndims && r.ok; ++d) { uint64_t x; r.u(&x); }
        uint32_t tt = 0; if (!r.u(&tt)) break;
        uint64_t off = 0; if (!r.u(&off)) break;
        (void) off;
    }
    if (!r.ok) { std::fclose(r.f); out->error = r.error; return false; }
    long pos = std::ftell(r.f);
    if (pos < 0) { std::fclose(r.f); out->error = "ftell failed"; return false; }
    out->data_offset = (uint64_t) ((pos + global_alignment - 1) / global_alignment * global_alignment);
    std::fclose(r.f);
    out->ok = true;
    return true;
}

std::string gguf_get_str(const GgufMeta & m, const char * key, const char * def) {
    auto it = m.kv.find(key);
    if (it != m.kv.end() && it->second.kind == KvValue::STRING) return it->second.s;
    return def;
}
bool gguf_get_bool(const GgufMeta & m, const char * key, bool def) {
    auto it = m.kv.find(key);
    if (it != m.kv.end() && it->second.kind == KvValue::BOOL) return it->second.b;
    return def;
}
int gguf_get_int(const GgufMeta & m, const char * key, int def) {
    auto it = m.kv.find(key);
    if (it != m.kv.end() && it->second.kind != KvValue::ARRAY && it->second.kind != KvValue::STRING)
        return (int) it->second.i;
    return def;
}

} // namespace doryd
