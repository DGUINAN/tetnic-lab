// Jinja subset renderer (see template.h). Written against the feature
// inventory of Dory 2.0's tokenizer.chat_template and llama.cpp's
// Jinja lexer options (trim_blocks + lstrip_blocks).
#include "template.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <memory>

namespace doryd {

Value make_list(std::vector<Value> v) { Value x; x.kind = Value::LIST; x.list = std::move(v); return x; }
Value make_map(OrderedMap<Value> v) { Value x; x.kind = Value::MAP; x.map = std::move(v); return x; }
Value make_str(std::string v) { Value x; x.kind = Value::STR; x.s = std::move(v); return x; }
Value make_bool(bool v) { Value x; x.kind = Value::BOOL; x.b = v; return x; }
Value make_int(int64_t v) { Value x; x.kind = Value::INT; x.i = v; return x; }
Value make_nil() { return Value(); }

namespace {

bool truthy(const Value & v) {
    switch (v.kind) {
        case Value::NIL: return false;
        case Value::BOOL: return v.b;
        case Value::INT: return v.i != 0;
        case Value::FLOAT: return v.d != 0.0;
        case Value::STR: return !v.s.empty();
        case Value::LIST: return !v.list.empty();
        case Value::MAP: case Value::NAMESPACE: return !v.map.empty();
    }
    return false;
}
// A float as Python writes it: the shortest digits that read back as the same number.
std::string float_repr(double d) {
    if (d != d) return "NaN";
    if (d - d != 0) return d > 0 ? "Infinity" : "-Infinity";
    char buf[40];
    int prec = 0;
    do std::snprintf(buf, sizeof buf, "%.*e", prec, d); while (std::strtod(buf, nullptr) != d && ++prec < 17);
    const int exp10 = std::atoi(std::strchr(buf, 'e') + 1);
    if (exp10 >= -4 && exp10 < 16) {
        std::snprintf(buf, sizeof buf, "%.*f", std::max(prec - exp10, 1), d);
        return buf;
    }
    return buf;
}
std::string stringify(const Value & v) {
    switch (v.kind) {
        case Value::NIL: return "";
        case Value::BOOL: return v.b ? "True" : "False";
        case Value::INT: return std::to_string(v.i);
        case Value::FLOAT: return float_repr(v.d);
        case Value::STR: return v.s;
        case Value::LIST: {
            std::string out = "[";
            for (size_t k = 0; k < v.list.size(); ++k) { if (k) out += ", "; out += stringify(v.list[k]); }
            return out + "]";
        }
        case Value::MAP: case Value::NAMESPACE: return "{...}";
    }
    return "";
}
std::string json_encode(const Value & v) {
    switch (v.kind) {
        case Value::NIL: return "null";
        case Value::BOOL: return v.b ? "true" : "false";
        case Value::INT: return std::to_string(v.i);
        case Value::FLOAT: return float_repr(v.d);
        case Value::STR: {
            std::string out = "\"";
            for (unsigned char c : v.s) {
                switch (c) {
                    case '"': out += "\\\""; break;
                    case '\\': out += "\\\\"; break;
                    case '\n': out += "\\n"; break;
                    case '\r': out += "\\r"; break;
                    case '\t': out += "\\t"; break;
                    case '\b': out += "\\b"; break;
                    case '\f': out += "\\f"; break;
                    default: if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); out += b; }
                             else out += (char) c;
                }
            }
            return out + "\"";
        }
        case Value::LIST: {
            std::string out = "[";
            for (size_t k = 0; k < v.list.size(); ++k) { if (k) out += ", "; out += json_encode(v.list[k]); }
            return out + "]";
        }
        case Value::MAP: case Value::NAMESPACE: {
            std::string out = "{";
            bool first = true;
            for (auto & kv : v.map) { if (!first) out += ", "; first = false; out += json_encode(make_str(kv.first)) + ": " + json_encode(kv.second); }
            return out + "}";
        }
    }
    return "null";
}
int64_t to_int_val(const Value & v) {
    if (v.kind == Value::INT) return v.i;
    if (v.kind == Value::FLOAT) return (int64_t) v.d;
    if (v.kind == Value::STR) { try { return std::stoll(v.s); } catch (...) { return 0; } }
    return 0;
}
double to_num(const Value & v) {
    if (v.kind == Value::INT) return (double) v.i;
    if (v.kind == Value::FLOAT) return v.d;
    if (v.kind == Value::STR) { try { return std::stod(v.s); } catch (...) { return 0.0; } }
    return 0.0;
}
Value sum(const Value & a, const Value & b, int sign) {
    if (a.kind != Value::FLOAT && b.kind != Value::FLOAT) return make_int(to_int_val(a) + sign * to_int_val(b));
    Value v;
    v.kind = Value::FLOAT;
    v.d = to_num(a) + sign * to_num(b);
    return v;
}
bool value_eq(const Value & a, const Value & b) {
    if (a.kind != b.kind) {
        if ((a.kind == Value::INT || a.kind == Value::FLOAT) && (b.kind == Value::INT || b.kind == Value::FLOAT))
            return to_num(a) == to_num(b);
        return false;
    }
    switch (a.kind) {
        case Value::NIL: return true;
        case Value::BOOL: return a.b == b.b;
        case Value::INT: return a.i == b.i;
        case Value::FLOAT: return a.d == b.d;
        case Value::STR: return a.s == b.s;
        default: return false;
    }
}
int value_cmp(const Value & a, const Value & b) {
    if ((a.kind == Value::INT || a.kind == Value::FLOAT) && (b.kind == Value::INT || b.kind == Value::FLOAT)) {
        double x = to_num(a), y = to_num(b); return x < y ? -1 : x > y ? 1 : 0;
    }
    if (a.kind == Value::STR && b.kind == Value::STR) return a.s < b.s ? -1 : a.s > b.s ? 1 : 0;
    return truthy(a) < truthy(b) ? -1 : truthy(a) > truthy(b) ? 1 : 0;
}
bool contains(const Value & hay, const Value & needle) {
    if (hay.kind == Value::STR && needle.kind == Value::STR) return hay.s.find(needle.s) != std::string::npos;
    if (hay.kind == Value::LIST) { for (auto & e : hay.list) if (value_eq(e, needle)) return true; return false; }
    if (hay.kind == Value::MAP || hay.kind == Value::NAMESPACE) return needle.kind == Value::STR && hay.map.count(needle.s) > 0;
    return false;
}
std::string trim_ws(const std::string & s) {
    size_t a = 0; while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size(); while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

// ---------- Expression AST ----------
struct Expr {
    enum Kind { LIT, NAME, ATTR, SUB, BIN, UN, FILTER, TEST, CALL, LISTLIT, MAPLIT, TERN, SLICE, METHOD } kind;
    Value lit;
    std::string name;
    std::vector<std::shared_ptr<Expr>> kids;
    std::string op;
    std::vector<std::shared_ptr<Expr>> args;
};
using EPtr = std::shared_ptr<Expr>;
EPtr mk(Expr::Kind k) { auto e = std::make_shared<Expr>(); e->kind = k; return e; }

struct ExprParser {
    const char * p, * end; std::string err;
    void ws() { while (p < end && std::isspace((unsigned char) *p)) ++p; }
    bool eat(const char * s) {
        size_t n = std::strlen(s);
        if ((size_t) (end - p) >= n && std::memcmp(p, s, n) == 0) { p += n; return true; }
        return false;
    }
    bool is_word(const char * w) {
        size_t n = std::strlen(w);
        if ((size_t) (end - p) < n || std::memcmp(p, w, n) != 0) return false;
        return p + n >= end || !(std::isalnum((unsigned char) p[n]) || p[n] == '_');
    }
    bool ident(std::string & out) {
        ws(); if (p >= end || !(std::isalpha((unsigned char) *p) || *p == '_')) return false;
        const char * start = p;
        while (p < end && (std::isalnum((unsigned char) *p) || *p == '_')) ++p;
        out.assign(start, p); return true;
    }
    EPtr parse_expr() {
        auto base = parse_or();
        ws();
        if (is_word("if")) {  // ternary: base if cond else fallback
            p += 2;
            auto cond = parse_expr();
            ws(); if (!is_word("else")) { err = "ternary without else"; return base; }
            p += 4;
            auto fallback = parse_expr();
            auto e = mk(Expr::TERN); e->kids = {base, cond, fallback};
            return e;
        }
        return base;
    }
    EPtr parse_or() { auto l = parse_and();
        while (true) { ws(); if (!is_word("or")) break; p += 2; auto r = parse_and();
            auto e = mk(Expr::BIN); e->op = "or"; e->kids = {l, r}; l = e; } return l; }
    EPtr parse_and() { auto l = parse_not();
        while (true) { ws(); if (!is_word("and")) break; p += 3; auto r = parse_not();
            auto e = mk(Expr::BIN); e->op = "and"; e->kids = {l, r}; l = e; } return l; }
    EPtr parse_not() { ws();
        if (is_word("not")) { p += 3; auto e = mk(Expr::UN); e->op = "not"; e->kids = {parse_not()}; return e; }
        return parse_cmp(); }
    EPtr parse_cmp() { auto l = parse_concat();
        while (true) {
            ws();
            if (is_word("not") && p + 3 < end && std::isspace((unsigned char) p[3])) {
                size_t save = (size_t) (end - p); p += 3; ws();
                if (is_word("in")) { p += 2; auto r = parse_concat();
                    auto e = mk(Expr::BIN); e->op = "not in"; e->kids = {l, r}; l = e; continue; }
                p = end - save; break;
            }
            if (is_word("in")) { p += 2; auto r = parse_concat();
                auto e = mk(Expr::BIN); e->op = "in"; e->kids = {l, r}; l = e; continue; }
            const char * ops[] = { "<=", ">=", "==", "!=", "<", ">" };
            bool matched = false;
            for (auto * o : ops) if (eat(o)) { auto r = parse_concat();
                auto e = mk(Expr::BIN); e->op = o; e->kids = {l, r}; l = e; matched = true; break; }
            if (!matched) break;
        } return l; }
    EPtr parse_concat() { auto l = parse_add();
        while (true) { ws(); if (!eat("~")) break; auto r = parse_add();
            auto e = mk(Expr::BIN); e->op = "~"; e->kids = {l, r}; l = e; } return l; }
    EPtr parse_add() { auto l = parse_filter();
        while (true) { ws();
            if (eat("+")) { auto r = parse_filter(); auto e = mk(Expr::BIN); e->op = "+"; e->kids = {l, r}; l = e; }
            else if (eat("-")) { auto r = parse_filter(); auto e = mk(Expr::BIN); e->op = "-"; e->kids = {l, r}; l = e; }
            else break; } return l; }
    EPtr parse_filter() { auto e = parse_primary();
        while (true) {
            ws();
            if (eat("|")) {
                std::string name; if (!ident(name)) { err = "filter name expected"; return e; }
                auto f = mk(Expr::FILTER); f->name = name; f->kids = {e}; ws();
                if (eat("(")) { while (true) { ws(); if (eat(")")) break; f->args.push_back(parse_expr()); ws();
                    if (eat(",")) continue; if (eat(")")) break; break; } }
                e = f;
            } else if (is_word("is")) {
                p += 2; ws(); bool neg = false;
                if (is_word("not")) { neg = true; p += 3; ws(); }
                std::string tname; if (!ident(tname)) { err = "test name expected"; return e; }
                auto t = mk(Expr::TEST); t->name = neg ? "not " + tname : tname; t->kids = {e}; e = t;
            } else break;
        } return e; }
    EPtr parse_primary() {
        ws();
        if (eat("[")) {
            auto lst = mk(Expr::LISTLIT);
            while (true) { ws(); if (eat("]")) break; lst->args.push_back(parse_expr()); ws();
                if (eat(",")) continue; if (eat("]")) break; break; }
            return lst;
        }
        if (eat("{")) {
            // dict literal: {key_expr: value_expr, ...}
            auto mp = mk(Expr::MAPLIT);
            while (true) {
                ws(); if (eat("}")) break;
                auto k = parse_expr(); ws();
                if (!eat(":")) { err = ": expected in dict literal"; return mk(Expr::LIT); }
                auto v = parse_expr();
                mp->args.push_back(k); mp->args.push_back(v);
                ws(); if (eat(",")) continue; if (eat("}")) break; break;
            }
            return mp;
        }
        if (eat("(")) { auto e = parse_expr(); ws(); if (!eat(")")) err = ") expected"; return e; }
        if (p < end && (*p == '"' || *p == '\'')) return parse_string();
        if (p < end && (std::isdigit((unsigned char) *p) ||
                (*p == '-' && p + 1 < end && std::isdigit((unsigned char) p[1])))) {
            char * endp = nullptr; double dv = std::strtod(p, &endp);
            if (endp == p) return mk(Expr::LIT);
            auto e = mk(Expr::LIT);
            if (std::find_if(p, (const char *) endp, [](char c) { return c == '.' || c == 'e' || c == 'E'; }) != endp) { e->lit.kind = Value::FLOAT; e->lit.d = dv; }
            else e->lit = make_int(std::strtoll(p, nullptr, 10));
            p = endp;
            return e;
        }
        std::string name;
        if (!ident(name)) { err = "expression expected"; return mk(Expr::LIT); }
        if (name == "true" || name == "True") { auto e = mk(Expr::LIT); e->lit = make_bool(true); return e; }
        if (name == "false" || name == "False") { auto e = mk(Expr::LIT); e->lit = make_bool(false); return e; }
        if (name == "none" || name == "None") return mk(Expr::LIT);
        EPtr cur = mk(Expr::NAME); cur->name = name;
        ws();
        if (eat("(")) {
            auto call = mk(Expr::CALL); call->name = name;
            while (true) { ws(); if (eat(")")) break; call->args.push_back(parse_expr()); ws();
                if (eat(",")) continue; if (eat(")")) break; break; }
            cur = call;
        }
        while (true) {
            ws();
            if (eat(".")) { std::string attr; if (!ident(attr)) { err = "attribute expected"; break; }
                ws();
                if (eat("(")) { // method call on the base value
                    auto m = mk(Expr::METHOD); m->name = attr; m->kids = {cur};
                    while (true) { ws(); if (eat(")")) break; m->args.push_back(parse_expr()); ws();
                        if (eat(",")) continue; if (eat(")")) break; break; }
                    cur = m;
                } else {
                    auto a = mk(Expr::ATTR); a->name = attr; a->kids = {cur}; cur = a;
                } }
            else if (eat("[")) {
                auto opt_expr = [&](EPtr * out) { ws(); if (p >= end || *p == ':' || *p == ']') { *out = nullptr; return; } *out = parse_expr(); ws(); };
                EPtr first, hi, step;
                opt_expr(&first);
                const bool slice = p < end && *p == ':';
                if (slice) {
                    ++p; opt_expr(&hi);
                    if (p < end && *p == ':') { ++p; opt_expr(&step); }
                }
                if (p >= end || *p != ']') { err = "] expected"; break; }
                ++p;
                if (!slice && !first) { err = "subscript expected"; break; }
                auto a = mk(slice ? Expr::SLICE : Expr::SUB);
                if (slice) a->kids = {cur, first, hi, step};
                else a->kids = {cur, first};
                cur = a;
            }
            else break;
        }
        return cur;
    }
    EPtr parse_string() {
        char q = *p++; std::string out;
        while (p < end && *p != q) {
            if (*p == '\\' && p + 1 < end) {
                ++p;
                switch (*p) {
                    case 'n': out += '\n'; break; case 't': out += '\t'; break; case 'r': out += '\r'; break;
                    case '\\': out += '\\'; break; case '"': out += '"'; break; case '\'': out += '\''; break;
                    case 'x': if (p + 2 < end) { char tmp[3] = {p[1], p[2], 0}; out += (char) std::strtol(tmp, nullptr, 16); p += 2; } break;
                    case 'u': if (p + 4 < end) { int cp = std::stoi(std::string(p + 1, p + 5), nullptr, 16); p += 4;
                        if (cp < 0x80) out += (char) cp;
                        else if (cp < 0x800) { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
                        else { out += (char) (0xE0 | (cp >> 12)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); } }
                        break;
                    default: out += *p; break;
                }
                ++p;
            } else out += *p++;
        }
        if (p < end) ++p;
        auto e = mk(Expr::LIT); e->lit = make_str(std::move(out)); return e;
    }
    bool parse_all(EPtr * out) { *out = parse_expr(); ws(); return p == end && err.empty(); }
};
EPtr parse_expr_str(const std::string & body, std::string * err) {
    ExprParser ep{body.c_str(), body.c_str() + body.size(), ""};
    EPtr e; if (!ep.parse_all(&e)) { *err = "bad expression: " + body + " — " + ep.err; return mk(Expr::LIT); }
    return e;
}

// ---------- Environment / evaluation ----------
// Frames are shared_ptr'd maps: a child frame sees its parent's frame
// by reference, so `{% set ns.x = ... %}` inside a loop mutates the
// namespace the outer frame bound and the write survives the loop.
using Frame = std::shared_ptr<std::map<std::string, Value>>;
struct Env {
    Frame cur = std::make_shared<std::map<std::string, Value>>();
    std::vector<Frame> parents;
    static Env child_of(const Env * parent) {
        Env e; e.parents = parent->parents; e.parents.push_back(parent->cur); return e;
    }
    bool has(const std::string & n) const {
        if (cur->count(n)) return true;
        for (auto it = parents.rbegin(); it != parents.rend(); ++it) if ((*it)->count(n)) return true;
        return false;
    }
    Value get(const std::string & n) const {
        auto it = cur->find(n); if (it != cur->end()) return it->second;
        for (auto it2 = parents.rbegin(); it2 != parents.rend(); ++it2) {
            auto f = (*it2)->find(n); if (f != (*it2)->end()) return f->second;
        }
        return Value();
    }
    bool set_namespace_attr(const std::string & ns, const std::string & attr, const Value & v) {
        auto it = cur->find(ns);
        if (it != cur->end() && it->second.kind == Value::NAMESPACE) { it->second.map[attr] = v; return true; }
        for (auto it2 = parents.rbegin(); it2 != parents.rend(); ++it2) {
            auto f = (*it2)->find(ns);
            if (f != (*it2)->end() && f->second.kind == Value::NAMESPACE) { f->second.map[attr] = v; return true; }
        }
        return false;
    }
};

struct MacroDef { std::vector<std::string> params; std::vector<std::shared_ptr<struct Node>> body; };
struct Node {
    enum Kind { TEXT, OUTPUT, IF, FOR, SET, MACRO, GROUP } kind;
    std::string text;
    EPtr expr;
    std::vector<std::pair<EPtr, std::vector<std::shared_ptr<Node>>>> if_branches;
    std::string for_var; EPtr for_expr; EPtr for_cond; std::vector<std::shared_ptr<Node>> for_body;
    std::string set_target; EPtr set_expr;
    std::vector<std::pair<std::string, EPtr>> set_kwargs;  // for namespace(...)
    std::string macro_name; std::vector<std::string> macro_params;
    std::vector<std::shared_ptr<Node>> macro_body;
    std::vector<std::shared_ptr<Node>> group_body;  // {% generation %} bodies
};
using NPtr = std::shared_ptr<Node>;
using MacroBody = std::vector<std::shared_ptr<Node>>;

struct Renderer {
    std::map<std::string, MacroDef> macros;
    std::string err;
    Value eval(Env * env, const EPtr & e) {
        switch (e->kind) {
            case Expr::LIT: return e->lit;
            case Expr::METHOD: {
                Value base = eval(env, e->kids[0]);
                if (e->name == "get" && (base.kind == Value::MAP || base.kind == Value::NAMESPACE) &&
                    !e->args.empty()) {
                    Value keyv = eval(env, e->args[0]);
                    if (keyv.kind == Value::STR) {
                        auto it = base.map.find(keyv.s);
                        if (it != base.map.end()) return it->second;
                    }
                    return e->args.size() > 1 ? eval(env, e->args[1]) : Value();
                }
                if (e->name == "items" && (base.kind == Value::MAP || base.kind == Value::NAMESPACE)) {
                    std::vector<Value> pairs;
                    for (auto & kv : base.map)
                        pairs.push_back(make_list({make_str(kv.first), kv.second}));
                    return make_list(std::move(pairs));
                }
                if (e->name == "endswith" && base.kind == Value::STR && !e->args.empty()) {
                    Value suf = eval(env, e->args[0]);
                    return make_bool(suf.kind == Value::STR && suf.s.size() <= base.s.size() &&
                                     base.s.compare(base.s.size() - suf.s.size(), suf.s.size(), suf.s) == 0);
                }
                if (e->name == "split" && base.kind == Value::STR && !e->args.empty()) {
                    std::string sep = stringify(eval(env, e->args[0]));
                    std::vector<Value> parts;
                    if (sep.empty()) { for (char ch : base.s) parts.push_back(make_str(std::string(1, ch))); }
                    else {
                        size_t at = 0;
                        while (true) {
                            size_t found = base.s.find(sep, at);
                            if (found == std::string::npos) { parts.push_back(make_str(base.s.substr(at))); break; }
                            parts.push_back(make_str(base.s.substr(at, found - at))); at = found + sep.size();
                        }
                    }
                    return make_list(std::move(parts));
                }
                return Value();
            }
            case Expr::LISTLIT: {
                std::vector<Value> elems;
                for (auto & a : e->args) elems.push_back(eval(env, a));
                return make_list(std::move(elems));
            }
            case Expr::MAPLIT: {
                OrderedMap<Value> m;
                for (size_t k = 0; k + 1 < e->args.size(); k += 2) {
                    Value key = eval(env, e->args[k]);
                    if (key.kind == Value::STR) m[key.s] = eval(env, e->args[k + 1]);
                }
                return make_map(std::move(m));
            }
            case Expr::TERN:
                return truthy(eval(env, e->kids[1])) ? eval(env, e->kids[0]) : eval(env, e->kids[2]);
            case Expr::SLICE: {
                Value base = eval(env, e->kids[0]);
                if (base.kind != Value::LIST && base.kind != Value::STR) return Value();
                // The rules of Python, texts by whole characters.
                std::vector<size_t> at;
                if (base.kind == Value::STR) {
                    for (size_t k = 0; k < base.s.size(); ++k) if (((unsigned char) base.s[k] & 0xC0) != 0x80 || k == 0) at.push_back(k);
                    at.push_back(base.s.size());
                }
                const int64_t n = (int64_t) (base.kind == Value::STR ? at.size() - 1 : base.list.size());
                const auto part = [&](size_t kid) { return e->kids.size() > kid && e->kids[kid] ? eval(env, e->kids[kid]) : Value(); };
                const Value step_v = part(3);
                const int64_t step = step_v.kind == Value::NIL ? 1 : std::clamp<int64_t>(to_int_val(step_v), -n - 1, n + 1);
                if (step == 0) { err = "slice step cannot be zero"; return Value(); }
                const int64_t lowest = step > 0 ? 0 : -1, highest = step > 0 ? n : n - 1;
                const auto place = [&](const Value & v, int64_t otherwise) {
                    if (v.kind == Value::NIL) return otherwise;
                    const int64_t k = to_int_val(v);
                    return std::clamp(k < 0 ? k + n : k, lowest, highest);
                };
                const int64_t start = place(part(1), step > 0 ? lowest : highest), stop = place(part(2), step > 0 ? highest : lowest);
                std::vector<Value> out;
                std::string text;
                for (int64_t k = start; step > 0 ? k < stop : k > stop; k += step) {
                    if (base.kind == Value::STR) text.append(base.s, at[(size_t) k], at[(size_t) k + 1] - at[(size_t) k]);
                    else out.push_back(base.list[(size_t) k]);
                }
                return base.kind == Value::STR ? make_str(std::move(text)) : make_list(std::move(out));
            }
            case Expr::NAME: return env->get(e->name);
            case Expr::ATTR: {
                Value base = eval(env, e->kids[0]);
                if (base.kind == Value::MAP || base.kind == Value::NAMESPACE) {
                    auto it = base.map.find(e->name); return it == base.map.end() ? Value() : it->second;
                }
                return Value();
            }
            case Expr::SUB: {
                Value b = eval(env, e->kids[0]); Value idx = eval(env, e->kids[1]);
                if (b.kind == Value::LIST && idx.kind == Value::INT) {
                    long long k = idx.i; if (k < 0) k += (long long) b.list.size();
                    return (k >= 0 && k < (long long) b.list.size()) ? b.list[(size_t) k] : Value();
                }
                if ((b.kind == Value::MAP || b.kind == Value::NAMESPACE) && idx.kind == Value::STR) {
                    auto it = b.map.find(idx.s); return it == b.map.end() ? Value() : it->second;
                }
                if (b.kind == Value::STR && idx.kind == Value::INT) {
                    long long k = idx.i; if (k < 0) k += (long long) b.s.size();
                    return (k >= 0 && k < (long long) b.s.size()) ? make_str(std::string(1, b.s[(size_t) k])) : Value();
                }
                return Value();
            }
            case Expr::BIN: {
                const std::string & op = e->op;
                if (op == "and") { Value l = eval(env, e->kids[0]); return truthy(l) ? eval(env, e->kids[1]) : l; }
                if (op == "or") { Value l = eval(env, e->kids[0]); return truthy(l) ? l : eval(env, e->kids[1]); }
                Value l = eval(env, e->kids[0]), r = eval(env, e->kids[1]);
                if (op == "~") return make_str(stringify(l) + stringify(r));
                if (op == "+") {
                    if (l.kind == Value::LIST && r.kind == Value::LIST) { l.list.insert(l.list.end(), r.list.begin(), r.list.end()); return l; }
                    if (l.kind == Value::STR || r.kind == Value::STR) return make_str(stringify(l) + stringify(r));
                    return sum(l, r, 1);
                }
                if (op == "-") return sum(l, r, -1);
                if (op == "==") return make_bool(value_eq(l, r));
                if (op == "!=") return make_bool(!value_eq(l, r));
                if (op == "<") return make_bool(value_cmp(l, r) < 0);
                if (op == "<=") return make_bool(value_cmp(l, r) <= 0);
                if (op == ">") return make_bool(value_cmp(l, r) > 0);
                if (op == ">=") return make_bool(value_cmp(l, r) >= 0);
                if (op == "in") return make_bool(contains(r, l));
                if (op == "not in") return make_bool(!contains(r, l));
                return Value();
            }
            case Expr::UN: {
                Value v = eval(env, e->kids[0]);
                if (e->op == "not") return make_bool(!truthy(v));
                return v;
            }
            case Expr::FILTER: {
                Value v = eval(env, e->kids[0]);
                if (e->name == "trim") return make_str(trim_ws(stringify(v)));
                if (e->name == "string") return make_str(stringify(v));
                if (e->name == "length") { Value r; r.kind = Value::INT;
                    if (v.kind == Value::STR) r.i = (int64_t) v.s.size();
                    else if (v.kind == Value::LIST) r.i = (int64_t) v.list.size();
                    else if (v.kind == Value::MAP || v.kind == Value::NAMESPACE) r.i = (int64_t) v.map.size();
                    return r; }
                if (e->name == "join") {
                    const std::string sep = e->args.empty() ? "" : stringify(eval(env, e->args[0]));
                    std::string joined;
                    for (size_t k = 0; k < v.list.size(); ++k) joined += (k ? sep : "") + stringify(v.list[k]);
                    return make_str(std::move(joined));
                }
                if (e->name == "tojson") return make_str(json_encode(v));
                if (e->name == "items") {
                    if (v.kind == Value::MAP || v.kind == Value::NAMESPACE) {
                        std::vector<Value> pairs;
                        for (auto & kv : v.map) pairs.push_back(make_list({make_str(kv.first), kv.second}));
                        return make_list(std::move(pairs));
                    }
                    return Value();
                }
                if (e->name == "safe" || e->name == "list") return v;
                if (e->name == "default") {
                    const bool any_empty = e->args.size() > 1 && truthy(eval(env, e->args[1]));
                    return (v.kind == Value::NIL || (any_empty && !truthy(v))) && !e->args.empty() ? eval(env, e->args[0]) : v;
                }
                err = "unknown filter: " + e->name;
                return v;
            }
            case Expr::TEST: {
                std::string n = e->name; bool neg = false;
                if (n.rfind("not ", 0) == 0) { neg = true; n = n.substr(4); }
                bool r = false;
                if (n == "defined") r = lookup_defined(env, e->kids[0]);
                else if (n == "mapping") r = eval(env, e->kids[0]).kind == Value::MAP;
                else if (n == "sequence") { Value v = eval(env, e->kids[0]); r = v.kind == Value::LIST || v.kind == Value::MAP || v.kind == Value::STR; }
                else if (n == "boolean") r = eval(env, e->kids[0]).kind == Value::BOOL;
                else if (n == "iterable") { Value v = eval(env, e->kids[0]); r = v.kind == Value::LIST || v.kind == Value::MAP || v.kind == Value::STR; }
                else if (n == "string") r = eval(env, e->kids[0]).kind == Value::STR;
                else if (n == "number") { Value v = eval(env, e->kids[0]); r = v.kind == Value::INT || v.kind == Value::FLOAT; }
                else if (n == "none") r = eval(env, e->kids[0]).kind == Value::NIL;
                else err = "unknown test: " + n;
                return make_bool(neg ? !r : r);
            }
            case Expr::CALL: {
                std::vector<Value> av; for (auto & a : e->args) av.push_back(eval(env, a));
                auto it = macros.find(e->name);
                if (e->name == "raise_exception") { err = av.empty() ? "the template refused the messages" : stringify(av[0]); return Value(); }
                if (it == macros.end()) { err = "unknown function: " + e->name; return Value(); }
                Env child = Env::child_of(env);
                for (size_t k = 0; k < it->second.params.size(); ++k)
                    (*child.cur)[it->second.params[k]] = k < av.size() ? av[k] : Value();
                std::string out; render(&child, it->second.body, out);
                return make_str(std::move(out));
            }
        }
        return Value();
    }
    bool lookup_defined(Env * env, const EPtr & e) {
        if (e->kind == Expr::NAME) return env->has(e->name);
        if (e->kind == Expr::ATTR) { Value b = eval(env, e->kids[0]);
            return (b.kind == Value::MAP || b.kind == Value::NAMESPACE) && b.map.count(e->name) > 0; }
        if (e->kind == Expr::SUB) { Value b = eval(env, e->kids[0]); Value idx = eval(env, e->kids[1]);
            if (b.kind == Value::MAP && idx.kind == Value::STR) return b.map.count(idx.s) > 0;
            if (b.kind == Value::LIST && idx.kind == Value::INT) { long long k = idx.i; if (k < 0) k += (long long) b.list.size(); return k >= 0 && k < (long long) b.list.size(); }
            return false; }
        return true;
    }
    void render(Env * env, const std::vector<NPtr> & nodes, std::string & out) {
        for (auto & nd : nodes) {
            if (!err.empty()) return;
            switch (nd->kind) {
                case Node::TEXT: out += nd->text; break;
                case Node::OUTPUT: out += stringify(eval(env, nd->expr)); break;
                case Node::IF:
                    for (auto & br : nd->if_branches) {
                        if (!br.first || truthy(eval(env, br.first))) { render(env, br.second, out); break; }
                    } break;
                case Node::FOR: {
                    Value items = eval(env, nd->for_expr);
                    if (items.kind == Value::MAP) {  // a map gives its keys
                        std::vector<Value> keys;
                        for (const auto & kv : items.map) keys.push_back(make_str(kv.first));
                        items = make_list(std::move(keys));
                    }
                    if (items.kind == Value::LIST) {
                        for (size_t k = 0; k < items.list.size(); ++k) {
                            auto bind_vars = [&](Env * e2) {
                                // tuple unpacking: "a, b" binds over a LIST item
                                std::string vars = nd->for_var;
                                size_t comma = vars.find(',');
                                if (comma != std::string::npos) {
                                    std::string first = trim_ws(vars.substr(0, comma));
                                    std::string restv = trim_ws(vars.substr(comma + 1));
                                    if (items.list[k].kind == Value::LIST && items.list[k].list.size() >= 2) {
                                        (*e2->cur)[first] = items.list[k].list[0];
                                        (*e2->cur)[restv] = items.list[k].list[1];
                                        return;
                                    }
                                }
                                (*e2->cur)[vars] = items.list[k];
                            };
                            if (nd->for_cond) {
                                Env peek = Env::child_of(env);
                                bind_vars(&peek);
                                if (!truthy(eval(&peek, nd->for_cond))) continue;
                            }
                            Env child = Env::child_of(env);
                            bind_vars(&child);
                            Value prev = k > 0 ? items.list[k - 1] : Value();
                            Value next = k + 1 < items.list.size() ? items.list[k + 1] : Value();
                            (*child.cur)["loop"] = make_map({{"index", make_int((int64_t) k + 1)},
                                                          {"index0", make_int((int64_t) k)},
                                                          {"first", make_bool(k == 0)},
                                                          {"last", make_bool(k + 1 == items.list.size())},
                                                          {"previtem", prev},
                                                          {"nextitem", next}});
                            render(&child, nd->for_body, out);
                        }
                    }
                    break;
                }
                case Node::SET: {
                    if (!nd->set_kwargs.empty()) {
                        Value ns; ns.kind = Value::NAMESPACE;
                        for (auto & kw : nd->set_kwargs) ns.map[kw.first] = eval(env, kw.second);
                        (*env->cur)[nd->set_target] = std::move(ns);
                    } else {
                        size_t dot = nd->set_target.find('.');
                        if (dot == std::string::npos) (*env->cur)[nd->set_target] = eval(env, nd->set_expr);
                        else env->set_namespace_attr(nd->set_target.substr(0, dot),
                                                     nd->set_target.substr(dot + 1), eval(env, nd->set_expr));
                    }
                    break;
                }
                case Node::MACRO:
                    macros[nd->macro_name] = MacroDef{nd->macro_params, nd->macro_body};
                    break;
                case Node::GROUP:
                    render(env, nd->group_body, out);
                    break;
            }
        }
    }
};

// ---------- Template parser ----------
struct TemplateParser {
    std::string src; size_t pos = 0; std::string err;
    struct Hit { bool hit = false; std::string keyword; std::string body; };
    static std::string first_word(const std::string & s) {
        size_t a = 0; while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
        size_t b = a; while (b < s.size() && !std::isspace((unsigned char) s[b])) ++b;
        return s.substr(a, b - a);
    }
    static void emit_text(std::vector<NPtr> & nodes, std::string text, bool trim_leading_ws) {
        if (trim_leading_ws) {
            size_t a = 0; while (a < text.size() && std::isspace((unsigned char) text[a])) ++a;
            text = text.substr(a);
        }
        if (text.empty()) return;
        auto nd = std::make_shared<Node>(); nd->kind = Node::TEXT; nd->text = std::move(text);
        nodes.push_back(nd);
    }
    // Parse one tag starting at pos (src[pos..pos+1] == "{X"). Returns
    // kind/index into body. Sets trim_left/trim_right. Advances pos past
    // the closing delimiter. For block tags, applies trim_blocks (one
    // following newline) on return via *skip_newline.
    bool read_tag(int * kind, std::string * body, bool * trim_left, bool * trim_right, bool * skip_newline) {
        char c2 = src[pos + 1];
        *kind = c2 == '{' ? 0 : c2 == '%' ? 1 : 2;
        pos += 2;
        *trim_left = pos < src.size() && src[pos] == '-'; if (*trim_left) ++pos;
        const char * close = *kind == 0 ? "}}" : *kind == 1 ? "%}" : "#}";
        size_t c = src.find(close, pos);
        if (c == std::string::npos) { err = "unclosed tag"; return false; }
        *trim_right = c > pos && src[c - 1] == '-';
        size_t body_end = c - (*trim_right ? 1 : 0);
        body->assign(src, pos, body_end - pos);
        pos = c + 2;
        *skip_newline = *kind != 0 && !*trim_right && pos < src.size() && src[pos] == '\n';
        return true;
    }
    Hit parse_block(std::vector<NPtr> & out, const std::vector<std::string> * stops) {
        std::string pending;
        bool pending_trim_left = false;
        while (pos < src.size()) {
            size_t open = std::string::npos; int kind = 0;
            for (size_t k = pos; k + 1 < src.size(); ++k) {
                if (src[k] == '{' && (src[k + 1] == '{' || src[k + 1] == '%' || src[k + 1] == '#')) { open = k; kind = src[k + 1] == '{' ? 0 : src[k + 1] == '%' ? 1 : 2; break; }
            }
            if (open == std::string::npos) {
                pending += src.substr(pos);
                pos = src.size();
                emit_text(out, pending, pending_trim_left);
                return Hit();
            }
            pending += src.substr(pos, open - pos);
            pos = open;
            std::string body; bool tl = false, tr = false, skip_nl = false;
            if (!read_tag(&kind, &body, &tl, &tr, &skip_nl)) return Hit();
            if (skip_nl) ++pos;
            // trim_left: strip all trailing whitespace of pending text
            if (tl) { while (!pending.empty() && std::isspace((unsigned char) pending.back())) pending.pop_back(); }
            // lstrip_blocks: for {% block tags only, strip indentation
            // spaces/tabs at end of the last line of pending text
            if (kind == 1 && !tl) {
                size_t nl = pending.find_last_of('\n');
                std::string head = nl == std::string::npos ? std::string() : pending.substr(0, nl + 1);
                std::string tail = nl == std::string::npos ? pending : pending.substr(nl + 1);
                while (!tail.empty() && (tail.back() == ' ' || tail.back() == '\t')) tail.pop_back();
                pending = head + tail;
            }
            emit_text(out, pending, pending_trim_left);
            pending.clear();
            pending_trim_left = tr;

            if (kind == 2) continue;  // comment
            if (kind == 0) {
                auto nd = std::make_shared<Node>(); nd->kind = Node::OUTPUT;
                nd->expr = parse_expr_str(body, &err);
                if (!err.empty()) return Hit();
                out.push_back(nd);
                continue;
            }
            std::string kw = first_word(body);
            if (stops && std::find(stops->begin(), stops->end(), kw) != stops->end()) {
                return Hit{true, kw, body};
            }
            if (kw == "if") {
                auto nd = std::make_shared<Node>(); nd->kind = Node::IF;
                std::string cond_rest = trim_ws(trim_ws(body).substr(2));
                EPtr cond = parse_expr_str(cond_rest, &err); if (!err.empty()) return Hit();
                std::vector<NPtr> branch_nodes;
                Hit h = parse_block(branch_nodes, &STOPS_IF);
                if (!err.empty()) return Hit();
                nd->if_branches.emplace_back(cond, std::move(branch_nodes));
                while (!err.empty() || h.hit) {
                    if (!h.hit) break;
                    if (h.keyword == "elif") {
                        EPtr c2 = parse_expr_str(trim_ws(trim_ws(h.body).substr(4)), &err);
                        if (!err.empty()) return Hit();
                        std::vector<NPtr> bn; h = parse_block(bn, &STOPS_IF);
                        if (!err.empty()) return Hit();
                        nd->if_branches.emplace_back(c2, std::move(bn));
                        continue;
                    }
                    if (h.keyword == "else") {
                        std::vector<NPtr> bn; h = parse_block(bn, &STOPS_ENDIF);
                        if (!err.empty()) return Hit();
                        nd->if_branches.emplace_back(EPtr(), std::move(bn));
                    }
                    break;
                }
                if (!h.hit || h.keyword != "endif") { err = "if without endif"; return Hit(); }
                out.push_back(nd);
            } else if (kw == "for") {
                auto nd = std::make_shared<Node>(); nd->kind = Node::FOR;
                // "for <name> in <expr>"
                std::string rest = trim_ws(trim_ws(body).substr(3));
                size_t in_at = rest.find(" in ");
                if (in_at == std::string::npos) { err = "bad for statement"; return Hit(); }
                nd->for_var = trim_ws(rest.substr(0, in_at));
                std::string rhs = trim_ws(rest.substr(in_at + 4));
                // split a trailing ` if <cond>` at top-level depth
                size_t depth = 0; bool in_str = false; char q = 0;
                size_t if_at = std::string::npos;
                for (size_t k = 0; k + 2 < rhs.size(); ++k) {
                    char ch = rhs[k];
                    if (in_str) { if (ch == q) in_str = false; continue; }
                    if (ch == '"' || ch == '\'') { in_str = true; q = ch; continue; }
                    if (ch == '(' || ch == '[') ++depth;
                    if (ch == ')' || ch == ']') --depth;
                    if (depth == 0 && rhs[k] == ' ' && k + 2 < rhs.size() && rhs.compare(k + 1, 2, "if") == 0 &&
                        (k + 3 >= rhs.size() || std::isspace((unsigned char) rhs[k + 3]))) { if_at = k; break; }
                }
                if (if_at != std::string::npos) {
                    nd->for_expr = parse_expr_str(trim_ws(rhs.substr(0, if_at)), &err);
                    if (!err.empty()) return Hit();
                    nd->for_cond = parse_expr_str(trim_ws(rhs.substr(if_at + 3)), &err);
                    if (!err.empty()) return Hit();
                } else {
                    nd->for_expr = parse_expr_str(rhs, &err);
                    if (!err.empty()) return Hit();
                }
                std::vector<NPtr> bn;
                Hit h = parse_block(bn, &STOPS_ENDFOR);
                if (!err.empty() || !h.hit) {
                    if (!err.empty()) return Hit();
                    err = "for without endfor"; return Hit();
                }
                nd->for_body = std::move(bn);
                out.push_back(nd);
            } else if (kw == "macro") {
                auto nd = std::make_shared<Node>(); nd->kind = Node::MACRO;
                std::string rest = trim_ws(trim_ws(body).substr(5));
                size_t paren = rest.find('(');
                if (paren == std::string::npos) { err = "bad macro statement"; return Hit(); }
                nd->macro_name = trim_ws(rest.substr(0, paren));
                size_t close_paren = rest.rfind(')');
                std::string plist = trim_ws(rest.substr(paren + 1, close_paren - paren - 1));
                if (!plist.empty()) {
                    size_t start = 0;
                    while (start <= plist.size()) {
                        size_t comma = plist.find(',', start);
                        std::string pn = trim_ws(plist.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
                        if (!pn.empty()) nd->macro_params.push_back(pn);
                        if (comma == std::string::npos) break;
                        start = comma + 1;
                    }
                }
                std::vector<NPtr> bn;
                Hit h = parse_block(bn, &STOPS_ENDMACRO);
                if (!err.empty() || !h.hit) { err = "macro without endmacro"; return Hit(); }
                nd->macro_body = std::move(bn);
                out.push_back(nd);
            } else if (kw == "generation") {
                // llama.cpp reasoning extraction marker: render the body
                // transparently, exactly as if it were ungrouped.
                auto nd = std::make_shared<Node>(); nd->kind = Node::GROUP;
                std::vector<NPtr> bn;
                Hit h = parse_block(bn, &STOPS_ENDGENERATION);
                if (!err.empty() || !h.hit) { err = "generation without endgeneration"; return Hit(); }
                nd->group_body = std::move(bn);
                out.push_back(nd);
            } else if (kw == "set") {
                auto nd = std::make_shared<Node>(); nd->kind = Node::SET;
                std::string rest = trim_ws(trim_ws(body).substr(3));
                if (!parse_set(rest, nd)) return Hit();
                out.push_back(nd);
            } else if (kw == "raw") {
                size_t endraw = src.find("{% endraw", pos);
                if (endraw == std::string::npos) { err = "unclosed raw"; return Hit(); }
                emit_text(out, src.substr(pos, endraw - pos), pending_trim_left);
                size_t ec = src.find("%}", endraw);
                if (ec == std::string::npos) { err = "unclosed endraw"; return Hit(); }
                pos = ec + 2;
            } else if (kw == "include" || kw == "extends" || kw == "block" || kw == "endblock") {
                err = "unsupported template construct: " + kw; return Hit();
            } else {
                err = "unknown statement: " + kw; return Hit();
            }
            // after a compound statement, the next node's pending text
            // should not have a leading trim from this tag; only `-}` of
            // the immediately preceding tag applies, which is tracked via
            // pending_trim_left for the next emit_text.
        }
        return Hit();
    }
    bool parse_set(const std::string & rest, NPtr nd) {
        size_t eq = rest.find('=');
        if (eq == std::string::npos) { err = "bad set statement"; return false; }
        nd->set_target = trim_ws(rest.substr(0, eq));
        std::string rhs = trim_ws(rest.substr(eq + 1));
        if (nd->set_target.rfind("namespace", 0) == 0 &&
            rhs.empty() == false && nd->set_target.size() < 10) {
            // namespace(...) — handled below via set_target == "namespace"
        }
        if (nd->set_target == "namespace") {
            // rhs should be "(k=v, ...)" only when the whole set target was
            // `set namespace(k=v)` — Jinja writes `{% set ns = namespace(...) %}`.
            // Our target parsing captured "namespace", so callers must use
            // the other form; fall back to plain expression here.
            nd->set_expr = parse_expr_str(rhs, &err);
            return err.empty();
        }
        // `set ns = namespace(k=v, ...)`
        if (rhs.rfind("namespace(", 0) == 0 && !rhs.empty() && rhs.back() == ')') {
            std::string args = trim_ws(rhs.substr(10, rhs.size() - 11));
            if (!args.empty()) {
                size_t start = 0;
                while (start <= args.size()) {
                    size_t comma = args.find(',', start);
                    std::string kv = trim_ws(args.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
                    size_t kev = kv.find('=');
                    if (kev == std::string::npos) { err = "bad namespace() argument"; return false; }
                    nd->set_kwargs.emplace_back(trim_ws(kv.substr(0, kev)),
                                                 parse_expr_str(trim_ws(kv.substr(kev + 1)), &err));
                    if (!err.empty()) return false;
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
            }
            return true;
        }
        nd->set_expr = parse_expr_str(rhs, &err);
        return err.empty();
    }
    static const std::vector<std::string> STOPS_IF;
    static const std::vector<std::string> STOPS_ENDIF;
    static const std::vector<std::string> STOPS_ENDFOR;
    static const std::vector<std::string> STOPS_ENDMACRO;
    static const std::vector<std::string> STOPS_ENDGENERATION;
};
const std::vector<std::string> TemplateParser::STOPS_IF = {"elif", "else", "endif"};
const std::vector<std::string> TemplateParser::STOPS_ENDIF = {"endif"};
const std::vector<std::string> TemplateParser::STOPS_ENDFOR = {"endfor"};
const std::vector<std::string> TemplateParser::STOPS_ENDMACRO = {"endmacro"};
const std::vector<std::string> TemplateParser::STOPS_ENDGENERATION = {"endgeneration"};

} // anonymous namespace

bool template_render(const std::string & template_text,
                     const std::map<std::string, Value> & context,
                     std::string * out, std::string * error) {
    TemplateParser tp{template_text, 0, ""};
    std::vector<NPtr> root;
    tp.parse_block(root, nullptr);
    if (!tp.err.empty()) { *error = tp.err; return false; }
    Renderer r;
    Env env; *env.cur = context;
    r.render(&env, root, *out);
    if (!r.err.empty()) { *error = r.err; return false; }
    return true;
}

} // namespace doryd
