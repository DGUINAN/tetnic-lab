// Minimal msgpack encode/decode for the door's value shapes: maps with
// string keys, arrays, strings, ints, doubles, booleans, nil. Supports
// both str and bin strings on read (the Java client writes strings;
// the reference Python server writes one frame carrying msgpack maps).
#pragma once
#include <cstdint>
#include "ordered_map.h"
#include <string>
#include <vector>

namespace doryd {

struct MpValue {
    enum Kind { NIL, BOOL, INT, FLOAT, STR, BIN, ARRAY, MAP } kind = NIL;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;                 // STR and BIN (raw bytes)
    std::vector<MpValue> arr;
    OrderedMap<MpValue> map;
};

MpValue mp_str(std::string v);
MpValue mp_int(int64_t v);
MpValue mp_bool(bool v);
MpValue mp_double(double v);
MpValue mp_nil();
MpValue mp_array(std::vector<MpValue> v);
MpValue mp_map(OrderedMap<MpValue> v);

// Decode one value from `data` (full frame). False on any malformed
// input or trailing bytes.
bool mp_decode(const uint8_t * data, size_t len, MpValue * out);

// Encode one value. STR keys and values use the str family; BIN uses bin.
std::string mp_encode(const MpValue & v);

} // namespace doryd
