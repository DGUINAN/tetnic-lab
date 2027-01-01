// Jinja subset renderer for chat templates: the feature set Dory 2.0's
// tokenizer.chat_template actually uses (verified by inventory on the
// real file): text with `{%-` / `-%}` whitespace control, `{{ expr }}`
// output, `{% if %}{% elif %}{% else %}{% endif %}`, `{% for %}` with
// loop.index0, `{% macro %}` calls with local scope, `{% set %}`
// (including `namespace`), `~` concatenation, filters string/trim/
// tojson/safe/length, tests `is defined|mapping|sequence|iterable`
// (and `is not string`), `== != < <= > >= in not in and or not`,
// dotted and subscript access. Rendering uses trim_blocks + lstrip_blocks
// to match llama.cpp's Jinja lexer (common/jinja/lexer.cpp), which the
// checked Python reference reproduces.
#pragma once
#include "ordered_map.h"
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace doryd {

// Value model for template data. `messages` is a list of maps (role +
// content, optional extra keys); `tools` is a list of maps when given.
struct Value {
    enum Kind { NIL, BOOL, INT, FLOAT, STR, LIST, MAP, NAMESPACE } kind = NIL;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Value> list;
    OrderedMap<Value> map;
    // namespace: backed by the same `map`; distinct kind so `is mapping`
    // tests can distinguish (Jinja namespaces are not dicts).
};

Value make_list(std::vector<Value> v);
Value make_map(OrderedMap<Value> v);
Value make_str(std::string v);
Value make_bool(bool v);
Value make_int(int64_t v);
Value make_nil();

// Render `template_text` with the given context (names -> values).
// `add_generation_prompt` and `enable_thinking` are passed through as
// context names exactly as Jinja callers supply them. Returns false
// and sets `error` on a parse error; a runtime lookup miss yields nil
// (Jinja Undefined), not an error, matching the reference behaviour.
bool template_render(const std::string & template_text,
                     const std::map<std::string, Value> & context,
                     std::string * out, std::string * error);

} // namespace doryd
