#include "tool_calls.h"

#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace lb {
namespace {

constexpr std::string_view kThinkEnd = "</think>";
constexpr std::string_view kCallOpen = "<tool_call>";
constexpr std::string_view kCallClose = "</tool_call>";

// Longest proper prefix of tag that s ends with: text that may still become the tag.
size_t partial_tag(const std::string& s, std::string_view tag) {
    for (size_t k = std::min(s.size(), tag.size() - 1); k > 0; --k)
        if (s.compare(s.size() - k, k, tag.data(), k) == 0) return k;
    return 0;
}

std::string strip(std::string_view s) {
    const char* ws = " \t\r\n";
    const size_t b = s.find_first_not_of(ws);
    if (b == std::string_view::npos) return {};
    return std::string(s.substr(b, s.find_last_not_of(ws) - b + 1));
}

void py_double(std::string& out, double d) {
    if (std::isnan(d)) { out += "NaN"; return; }
    if (std::isinf(d)) { out += d > 0 ? "Infinity" : "-Infinity"; return; }
    char buf[48];
    int p = 1;   // fewest significant digits that read back as d (Python repr)
    for (; p < 17; ++p) {
        std::snprintf(buf, sizeof buf, "%.*e", p - 1, d);
        if (std::strtod(buf, nullptr) == d) break;
    }
    std::snprintf(buf, sizeof buf, "%.*e", p - 1, d);
    const int x = std::atoi(std::strchr(buf, 'e') + 1);
    if (x >= -4 && x < 16) std::snprintf(buf, sizeof buf, "%.*f", std::max(0, p - 1 - x), d);   // repr's fixed range
    std::string s = buf;
    if (s.find_first_of(".e") == std::string::npos) s += ".0";
    out += s;
}

void py_json_to(std::string& out, const json::Value& v) {
    using T = json::Value::Type;
    switch (v.type()) {
        case T::Double: py_double(out, v.as_double()); break;
        case T::Array: {
            out += '[';
            bool first = true;
            for (const json::Value& e : v.as_array()) {
                if (!first) out += ", ";
                first = false;
                py_json_to(out, e);
            }
            out += ']';
            break;
        }
        case T::Object: {
            out += '{';
            bool first = true;
            for (const auto& [k, e] : v.as_object()) {
                if (!first) out += ", ";
                first = false;
                json::Value::escape_to(out, k);
                out += ": ";
                py_json_to(out, e);
            }
            out += '}';
            break;
        }
        default: v.dump_to(out);   // null, bool, int, string: Python prints these as JSON does
    }
}

// The schema says the value is (or may be) a string, or says nothing: keep the text.
bool string_typed(const json::Value* prop) {
    if (!prop) return true;
    const json::Value& t = (*prop)["type"];
    if (t.is_string()) return t.as_string() == "string";
    if (t.is_array()) {
        for (const json::Value& e : t.as_array())
            if (e.as_string() == "string") return true;
        return false;
    }
    return true;
}

json::Value typed_value(const std::string& text, const json::Value* prop) {
    if (string_typed(prop)) return json::Value(text);
    json::Value v;
    const std::string t = strip(text);
    if (json::parse(t, &v)) return v;
    if (t == "True" || t == "False") return json::Value(t == "True");   // Python spellings
    if (t == "None") return json::Value();
    return json::Value(text);
}

const json::Value* schema_prop(const std::vector<ToolSchema>& schemas, const std::string& fn, const std::string& arg) {
    for (const ToolSchema& s : schemas)
        if (s.name == fn) return s.properties.find(arg);
    return nullptr;
}

}  // namespace

std::string py_json(const json::Value& v) {
    std::string out;
    py_json_to(out, v);
    return out;
}

std::string read_chat_tools(const json::Value& root, ChatOptions* co, std::vector<ToolSchema>* schemas) {
    if (const json::Value* e = root.find("reasoning_effort"); e && e->is_string()) co->reasoning_effort = e->as_string();
    const json::Value* tools = root.find("tools");
    if (!tools || tools->is_null()) return {};
    if (!tools->is_array()) return "'tools' must be an array";
    for (const json::Value& t : tools->as_array()) {
        const json::Value& fn = t.find("function") ? t["function"] : t;
        if (!fn["name"].is_string() || fn["name"].as_string().empty()) return "each tool needs function.name";
        co->tools.push_back(py_json(t));
        schemas->push_back(ToolSchema{fn["name"].as_string(), fn["parameters"]["properties"]});
    }
    return {};
}

std::string read_message_tool_calls(const json::Value& msg, ChatMessage* m) {
    for (const char* k : {"reasoning_content", "reasoning"})
        if (msg[k].is_string() && m->reasoning.empty()) m->reasoning = msg[k].as_string();
    const json::Value* calls = msg.find("tool_calls");
    if (!calls || calls->is_null()) return {};
    if (!calls->is_array()) return "'tool_calls' must be an array";
    for (const json::Value& c : calls->as_array()) {
        const json::Value& fn = c.find("function") ? c["function"] : c;
        if (!fn["name"].is_string()) return "each tool call needs function.name";
        ToolCall tc{fn["name"].as_string(), {}};
        json::Value args = fn["arguments"];
        if (args.is_string()) {   // OpenAI sends the arguments as JSON text; text that does not parse renders no parameters
            json::Value parsed;
            args = json::parse(args.as_string(), &parsed) ? parsed : json::Value();
        }
        for (const auto& [k, v] : args.as_object()) tc.args.emplace_back(k, v.is_string() ? v.as_string() : py_json(v));
        m->tool_calls.push_back(std::move(tc));
    }
    return {};
}

ReplySplitter::Out ReplySplitter::push(std::string_view piece) {
    Out o;
    pend_.append(piece);
    drain(o, false);
    return o;
}

ReplySplitter::Out ReplySplitter::finish() {
    Out o;
    drain(o, true);
    return o;
}

void ReplySplitter::drain(Out& o, bool final) {
    if (state_ == State::Think) {
        const size_t p = pend_.find(kThinkEnd);
        if (p == std::string::npos) {
            const size_t n = pend_.size() - (final ? 0 : partial_tag(pend_, kThinkEnd));
            o.reasoning += pend_.substr(0, n);
            pend_.erase(0, n);
            return;
        }
        o.reasoning += pend_.substr(0, p);
        pend_.erase(0, p + kThinkEnd.size());
        state_ = State::Answer;
    }
    if (state_ == State::Answer) {
        if (!answer_started_) {   // the answer starts at its first non-blank character
            const size_t b = pend_.find_first_not_of(" \t\r\n");
            if (b == std::string::npos) {
                if (final) pend_.clear();
                return;
            }
            pend_.erase(0, b);
            answer_started_ = true;
        }
        const size_t p = tools_ ? pend_.find(kCallOpen) : std::string::npos;
        if (p == std::string::npos) {
            const size_t n = pend_.size() - (final || !tools_ ? 0 : partial_tag(pend_, kCallOpen));
            o.content += pend_.substr(0, n);
            pend_.erase(0, n);
            return;
        }
        o.content += pend_.substr(0, p);
        pend_.erase(0, p);
        state_ = State::Tool;
    }
    tool_ += pend_;
    pend_.clear();
}

std::vector<ParsedToolCall> parse_tool_calls(const std::string& text, const std::vector<ToolSchema>& schemas) {
    std::vector<ParsedToolCall> calls;
    size_t pos = 0;
    while ((pos = text.find(kCallOpen, pos)) != std::string::npos) {
        const size_t b = pos + kCallOpen.size();
        const size_t e = text.find(kCallClose, b);
        const std::string body = text.substr(b, (e == std::string::npos ? text.size() : e) - b);
        pos = e == std::string::npos ? text.size() : e + kCallClose.size();
        const size_t f = body.find("<function=");
        if (f == std::string::npos) {   // JSON form
            json::Value v;
            if (!json::parse(strip(body), &v) || !v["name"].is_string()) continue;
            const json::Value& a = v["arguments"];
            calls.push_back({v["name"].as_string(), a.is_string() ? a.as_string() : a.is_object() ? a.dump() : "{}"});
            continue;
        }
        const size_t gt = body.find('>', f);
        if (gt == std::string::npos) continue;
        ParsedToolCall call{strip(std::string_view(body).substr(f + 10, gt - f - 10)), {}};
        const size_t fe = body.find("</function>", gt);
        const std::string fb = body.substr(gt + 1, (fe == std::string::npos ? body.size() : fe) - gt - 1);
        json::Object args;
        for (size_t q = fb.find("<parameter="); q != std::string::npos; q = fb.find("<parameter=", q)) {
            const size_t g = fb.find('>', q);
            if (g == std::string::npos) break;
            const std::string key = strip(std::string_view(fb).substr(q + 11, g - q - 11));
            size_t ve = fb.find("</parameter>", g);
            const size_t next = fb.find("<parameter=", g);
            const bool closed = ve != std::string::npos && (next == std::string::npos || ve < next);
            if (!closed) ve = next == std::string::npos ? fb.size() : next;
            std::string v = fb.substr(g + 1, ve - g - 1);
            if (!v.empty() && v.front() == '\n') v.erase(0, 1);   // the template's layout: "<parameter=k>\n" value "\n</parameter>"
            if (!v.empty() && v.back() == '\n') v.pop_back();
            args.emplace_back(key, typed_value(v, schema_prop(schemas, call.name, key)));
            q = closed ? ve + 12 : ve;
        }
        call.arguments = json::Value(std::move(args)).dump();
        calls.push_back(std::move(call));
    }
    return calls;
}

int tool_calls_selftest(std::string* report) {
    int fails = 0;
    auto expect = [&](bool ok, const std::string& what) {
        if (!ok) {
            ++fails;
            *report += "tool calls: FAIL " + what + "\n";
        }
    };
    json::Value v;
    json::parse(R"({"a":[1,2.5,"x\ny",1e-05,100.0,1e16,123456.789,-0.1],"b":{"c":true,"d":null},"é":"ü"})", &v);
    expect(py_json(v) == R"({"a": [1, 2.5, "x\ny", 1e-05, 100.0, 1e+16, 123456.789, -0.1], "b": {"c": true, "d": null}, "é": "ü"})", "py_json: " + py_json(v));

    json::Value req;
    json::parse(R"({"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object",
        "properties":{"path":{"type":"string"},"n":{"type":"integer"},"opts":{"type":"object"}}}}}]})", &req);
    ChatOptions co;
    std::vector<ToolSchema> schemas;
    expect(read_chat_tools(req, &co, &schemas).empty() && co.tools.size() == 1 && schemas.size() == 1, "read_chat_tools");

    // Tags split across pieces: nothing of a tag leaks into the answer, the answer starts at its first non-blank char.
    ReplySplitter sp(true, true);
    std::string reasoning, content;
    for (const char* piece : {"Let me read it.\n", "</th", "ink>\n\n", "Reading ", "now.\n\n<tool", "_call>\n<function=read>\n<parameter=path>\n/a b\n",
                              "</parameter>\n<parameter=n>\n3\n</parameter>\n<parameter=opts>\n{\"x\": 1}\n</parameter>\n</function>\n</tool_call>"}) {
        const ReplySplitter::Out o = sp.push(piece);
        reasoning += o.reasoning;
        content += o.content;
        expect(o.content.find('<') == std::string::npos, "no tag text in the answer");
    }
    const ReplySplitter::Out o = sp.finish();
    reasoning += o.reasoning;
    content += o.content;
    expect(reasoning == "Let me read it.\n", "reasoning: " + reasoning);
    expect(content == "Reading now.\n\n", "content: " + content);
    std::vector<ParsedToolCall> calls = parse_tool_calls(sp.tool_text(), schemas);
    expect(calls.size() == 1 && calls[0].name == "read" && calls[0].arguments == R"({"path":"/a b","n":3,"opts":{"x":1}})",
           "xml call: " + (calls.empty() ? std::string("none") : calls[0].arguments));
    calls = parse_tool_calls(sp.tool_text(), {});
    expect(calls.size() == 1 && calls[0].arguments == R"({"path":"/a b","n":"3","opts":"{\"x\": 1}"})", "untyped values stay strings");

    // Two calls; the second's parameter is cut off by the length limit.
    calls = parse_tool_calls("<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n<parameter=q>\nhal", schemas);
    expect(calls.size() == 2 && calls[0].arguments == "{}" && calls[1].name == "b" && calls[1].arguments == R"({"q":"hal"})", "two calls, truncated");
    calls = parse_tool_calls("<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"x\"}}\n</tool_call>", schemas);
    expect(calls.size() == 1 && calls[0].name == "read" && calls[0].arguments == R"({"path":"x"})", "json-form call");

    // Without tools a "<tool_call>" is answer text; without an open think block everything is answer.
    ReplySplitter plain(false, false);
    const ReplySplitter::Out p1 = plain.push("\n<tool_call>x");
    expect(p1.content == "<tool_call>x" && p1.reasoning.empty() && plain.tool_text().empty(), "no tools: plain text");

    json::Value msg;
    json::parse(R"({"role":"assistant","content":"","reasoning_content":"r","tool_calls":[{"id":"c1","type":"function",
        "function":{"name":"read","arguments":"{\"path\":\"/x\",\"n\":3,\"opts\":{\"a\":[1,2]}}"}}]})", &msg);
    ChatMessage m;
    expect(read_message_tool_calls(msg, &m).empty() && m.reasoning == "r" && m.tool_calls.size() == 1 && m.tool_calls[0].args.size() == 3 &&
               m.tool_calls[0].args[0].second == "/x" && m.tool_calls[0].args[1].second == "3" && m.tool_calls[0].args[2].second == R"({"a": [1, 2]})",
           "history tool call");
    *report += fails ? "" : "tool calls: ok\n";
    return fails;
}

}  // namespace lb
