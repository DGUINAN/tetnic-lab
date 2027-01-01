// Read a GGUF header and metadata only (no tensor data load), enough to
// build the tokenizer and take the chat template. Format per the GGUF
// specification (ggml-org/llama.cpp, MIT). Header-only parse, like
// tests/lfm/inspect_gguf.py: the file is opened once and the metadata
// block is read; tensor payloads are never touched.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace doryd {

struct KvValue {
    enum Kind { UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL,
                STRING, UINT64, INT64, FLOAT64, ARRAY } kind = UINT8;
    uint64_t u = 0;         // integer kinds (unsigned)
    int64_t i = 0;          // integer kinds (signed)
    double d = 0.0;         // float kinds
    bool b = false;
    std::string s;          // STRING
    // ARRAY: element kind + values
    Kind elem_kind = UINT8;
    std::vector<std::string> strs;   // STRING elements
    std::vector<int64_t> ints;       // integer elements
    std::vector<double> floats;      // float elements
    std::vector<uint8_t> bytes;      // UINT8 elements
};

struct GgufMeta {
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t data_offset = 0;  // byte offset of the first tensor payload
    std::map<std::string, KvValue> kv;
    bool ok = false;
    std::string error;
};

// Parse header + KV block of the file at path. Returns false on any
// structural error; `error` describes it.
bool gguf_read_meta(const char * path, GgufMeta * out);

// Convenience lookups.
std::string gguf_get_str(const GgufMeta & m, const char * key, const char * def = "");
bool gguf_get_bool(const GgufMeta & m, const char * key, bool def = false);
int gguf_get_int(const GgufMeta & m, const char * key, int def = 0);

} // namespace doryd
