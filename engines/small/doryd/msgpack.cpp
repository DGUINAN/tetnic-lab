#include "msgpack.h"
#include <cstring>

namespace doryd {

MpValue mp_str(std::string v) { MpValue x; x.kind = MpValue::STR; x.s = std::move(v); return x; }
MpValue mp_int(int64_t v) { MpValue x; x.kind = MpValue::INT; x.i = v; return x; }
MpValue mp_bool(bool v) { MpValue x; x.kind = MpValue::BOOL; x.b = v; return x; }
MpValue mp_double(double v) { MpValue x; x.kind = MpValue::FLOAT; x.d = v; return x; }
MpValue mp_nil() { return MpValue(); }
MpValue mp_array(std::vector<MpValue> v) { MpValue x; x.kind = MpValue::ARRAY; x.arr = std::move(v); return x; }
MpValue mp_map(OrderedMap<MpValue> v) { MpValue x; x.kind = MpValue::MAP; x.map = std::move(v); return x; }

namespace {
struct Dec {
    const uint8_t * p, * end;
    bool rd(void * dst, size_t n) {
        if ((size_t) (end - p) < n) return false;
        std::memcpy(dst, p, n); p += n; return true;
    }
    // msgpack integers/floats are big-endian; native memcpy would swap them.
    template <typename T> bool rdbe(T * out) {
        if ((size_t) (end - p) < sizeof(T)) return false;
        uint64_t v = 0;
        for (size_t k = 0; k < sizeof(T); ++k) v = (v << 8) | p[k];
        p += sizeof(T); std::memcpy(out, &v, sizeof(T)); return true;
    }
    int depth = 0;
    bool read(MpValue * out) {
        if (depth >= 100) return false;  // a hostile frame must not use up the stack
        ++depth;
        const bool ok = read_value(out);
        --depth;
        return ok;
    }
    bool read_value(MpValue * out) {
        uint8_t b;
        if (!rd(&b, 1)) return false;
        if (b == 0xc0) { *out = MpValue(); return true; }
        if (b == 0xc2) { out->kind = MpValue::BOOL; out->b = false; return true; }
        if (b == 0xc3) { out->kind = MpValue::BOOL; out->b = true; return true; }
        if (b == 0xcb) { double d; if (!rdbe(&d)) return false; out->kind = MpValue::FLOAT; out->d = d; return true; }
        if (b == 0xca) { float f; if (!rdbe(&f)) return false; out->kind = MpValue::FLOAT; out->d = f; return true; }
        if (b == 0xcc) { uint8_t v; if (!rd(&v, 1)) return false; out->kind = MpValue::INT; out->i = v; return true; }
        if (b == 0xcd) { uint16_t v; if (!rdbe(&v)) return false; out->kind = MpValue::INT; out->i = v; return true; }
        if (b == 0xce) { uint32_t v; if (!rdbe(&v)) return false; out->kind = MpValue::INT; out->i = v; return true; }
        if (b == 0xcf) { uint64_t v; if (!rdbe(&v)) return false; out->kind = MpValue::INT; out->i = (int64_t) v; return true; }
        if (b == 0xd0) { int8_t v; if (!rd(&v, 1)) return false; out->kind = MpValue::INT; out->i = v; return true; }
        if (b == 0xd1) { int16_t v; if (!rdbe(&v)) return false; out->kind = MpValue::INT; out->i = v; return true; }
        if (b == 0xd2) { int32_t v; if (!rdbe(&v)) return false; out->kind = MpValue::INT; out->i = v; return true; }
        if (b == 0xd3) { int64_t v; if (!rdbe(&v)) return false; out->kind = MpValue::INT; out->i = v; return true; }
        if ((b & 0xe0) == 0xe0) { out->kind = MpValue::INT; out->i = b - 0x100; return true; }
        if (b < 0x80) { out->kind = MpValue::INT; out->i = b; return true; }
        if ((b & 0xe0) == 0xa0) {  // fixstr (0xa0-0xbf only; 0x80-0x8f is fixmap)
            uint32_t len = b & 0x1f; if ((size_t) (end - p) < len) return false;
            out->kind = MpValue::STR; out->s.assign((const char *) p, len); p += len; return true;
        }
        if ((b & 0xf0) == 0x90) {  // fixarray
            out->kind = MpValue::ARRAY;
            for (uint32_t k = 0; k < (b & 0x0f); ++k) { MpValue e; if (!read(&e)) return false; out->arr.push_back(std::move(e)); }
            return true;
        }
        if ((b & 0xf0) == 0x80) {  // fixmap
            out->kind = MpValue::MAP;
            for (uint32_t k = 0; k < (b & 0x0f); ++k) {
                MpValue key;
                if (!read(&key) || (key.kind != MpValue::STR && key.kind != MpValue::BIN)) return false;
                MpValue val; if (!read(&val)) return false;
                out->map[key.s] = std::move(val);
            }
            return true;
        }
        switch (b) {
            case 0xd9: { uint8_t len; if (!rd(&len, 1)) return false; if ((size_t) (end - p) < len) return false;
                out->kind = MpValue::STR; out->s.assign((const char *) p, len); p += len; return true; }
            case 0xda: { uint16_t len; if (!rdbe(&len)) return false; if ((size_t) (end - p) < len) return false;
                out->kind = MpValue::STR; out->s.assign((const char *) p, len); p += len; return true; }
            case 0xdb: { uint32_t len; if (!rdbe(&len)) return false; if ((size_t) (end - p) < len) return false;
                out->kind = MpValue::STR; out->s.assign((const char *) p, len); p += len; return true; }
            case 0xc4: { uint8_t len; if (!rd(&len, 1)) return false; if ((size_t) (end - p) < len) return false;
                out->kind = MpValue::BIN; out->s.assign((const char *) p, len); p += len; return true; }
            case 0xc5: { uint16_t len; if (!rdbe(&len)) return false; if ((size_t) (end - p) < len) return false;
                out->kind = MpValue::BIN; out->s.assign((const char *) p, len); p += len; return true; }
            case 0xc6: { uint32_t len; if (!rdbe(&len)) return false; if ((size_t) (end - p) < len) return false;
                out->kind = MpValue::BIN; out->s.assign((const char *) p, len); p += len; return true; }
            case 0xdc: { uint16_t n; if (!rdbe(&n)) return false; out->kind = MpValue::ARRAY;
                for (uint32_t k = 0; k < n; ++k) { MpValue e; if (!read(&e)) return false; out->arr.push_back(std::move(e)); }
                return true; }
            case 0xdd: { uint32_t n; if (!rdbe(&n)) return false; out->kind = MpValue::ARRAY;
                for (uint32_t k = 0; k < n; ++k) { MpValue e; if (!read(&e)) return false; out->arr.push_back(std::move(e)); }
                return true; }
            case 0xde: { uint16_t n; if (!rdbe(&n)) return false; out->kind = MpValue::MAP;
                for (uint32_t k = 0; k < n; ++k) { MpValue key; if (!read(&key) || (key.kind != MpValue::STR && key.kind != MpValue::BIN)) return false;
                    MpValue val; if (!read(&val)) return false; out->map[key.s] = std::move(val); }
                return true; }
            case 0xdf: { uint32_t n; if (!rdbe(&n)) return false; out->kind = MpValue::MAP;
                for (uint32_t k = 0; k < n; ++k) { MpValue key; if (!read(&key) || (key.kind != MpValue::STR && key.kind != MpValue::BIN)) return false;
                    MpValue val; if (!read(&val)) return false; out->map[key.s] = std::move(val); }
                return true; }
            default: return false;
        }
    }
};

void put_u16(std::string * out, uint16_t v) { out->push_back((char) (v >> 8)); out->push_back((char) v); }
void put_u32(std::string * out, uint32_t v) {
    out->push_back((char) (v >> 24)); out->push_back((char) (v >> 16)); out->push_back((char) (v >> 8)); out->push_back((char) v);
}
void put_u64(std::string * out, uint64_t v) {
    for (int sh = 56; sh >= 0; sh -= 8) out->push_back((char) (v >> sh));
}
void put_str(std::string * out, const std::string & s) {
    if (s.size() < 32) out->push_back((char) (0xa0 | s.size()));
    else if (s.size() <= 0xff) { out->push_back((char) 0xd9); out->push_back((char) s.size()); }
    else if (s.size() <= 0xffff) { out->push_back((char) 0xda); put_u16(out, (uint16_t) s.size()); }
    else { out->push_back((char) 0xdb); put_u32(out, (uint32_t) s.size()); }
    out->append(s);
}
void enc(std::string * out, const MpValue & v) {
    switch (v.kind) {
        case MpValue::NIL: out->push_back((char) 0xc0); break;
        case MpValue::BOOL: out->push_back((char) (v.b ? 0xc3 : 0xc2)); break;
        case MpValue::INT: {
            int64_t x = v.i;
            if (x >= 0 && x < 128) out->push_back((char) x);
            else if (x < 0 && x >= -32) out->push_back((char) x);
            else if (x >= 0 && x <= 0xff) { out->push_back((char) 0xcc); out->push_back((char) x); }
            else if (x >= 0 && x <= 0xffff) { out->push_back((char) 0xcd); put_u16(out, (uint16_t) x); }
            else if (x >= 0 && x <= 0xffffffffll) { out->push_back((char) 0xce); put_u32(out, (uint32_t) x); }
            else if (x >= 0) { out->push_back((char) 0xcf); put_u64(out, (uint64_t) x); }
            else if (x >= -128) { out->push_back((char) 0xd0); out->push_back((char) (uint8_t) x); }
            else if (x >= -32768) { out->push_back((char) 0xd1); put_u16(out, (uint16_t) (int16_t) x); }
            else if (x >= -2147483648ll) { out->push_back((char) 0xd2); put_u32(out, (uint32_t) (int32_t) x); }
            else { out->push_back((char) 0xd3); put_u64(out, (uint64_t) x); }
            break; }
        case MpValue::FLOAT: { uint64_t bits; std::memcpy(&bits, &v.d, 8); out->push_back((char) 0xcb); put_u64(out, bits); break; }
        case MpValue::STR: put_str(out, v.s); break;
        case MpValue::BIN: {
            size_t n = v.s.size();
            if (n <= 0xff) { out->push_back((char) 0xc4); out->push_back((char) n); }
            else if (n <= 0xffff) { out->push_back((char) 0xc5); put_u16(out, (uint16_t) n); }
            else { out->push_back((char) 0xc6); put_u32(out, (uint32_t) n); }
            out->append(v.s); break; }
        case MpValue::ARRAY: {
            size_t n = v.arr.size();
            if (n < 16) out->push_back((char) (0x90 | n));
            else if (n <= 0xffff) { out->push_back((char) 0xdc); put_u16(out, (uint16_t) n); }
            else { out->push_back((char) 0xdd); put_u32(out, (uint32_t) n); }
            for (auto & e : v.arr) enc(out, e);
            break; }
        case MpValue::MAP: {
            size_t n = v.map.size();
            if (n < 16) out->push_back((char) (0x80 | n));
            else if (n <= 0xffff) { out->push_back((char) 0xde); put_u16(out, (uint16_t) n); }
            else { out->push_back((char) 0xdf); put_u32(out, (uint32_t) n); }
            for (auto & kv : v.map) { put_str(out, kv.first); enc(out, kv.second); }
            break; }
    }
}
} // namespace

bool mp_decode(const uint8_t * data, size_t len, MpValue * out) {
    Dec d{data, data + len};
    if (!d.read(out)) return false;
    return d.p == d.end;
}
std::string mp_encode(const MpValue & v) { std::string out; enc(&out, v); return out; }

} // namespace doryd
