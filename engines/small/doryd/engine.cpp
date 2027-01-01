#include "engine.h"
#include "sampling.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <malloc/malloc.h>
#include <sys/sysctl.h>
#elif defined(__GLIBC__)
#include <malloc.h>
#endif

namespace doryd {
namespace {

const char * THINK_OPEN = "<think>";
const char * THINK_CLOSE = "</think>";
constexpr int kPass = 512;  // longest prompt pass
const char * FILE_CHANGED = "the model file was changed; the new one is loaded with the next question";

const MpValue * get(const MpValue & m, const char * key) {
    if (m.kind != MpValue::MAP) return nullptr;
    const auto it = m.map.find(key);
    return it == m.map.end() || it->second.kind == MpValue::NIL ? nullptr : &it->second;
}
std::string get_str(const MpValue & m, const char * key) {
    const MpValue * v = get(m, key);
    if (v && v->kind == MpValue::INT) return std::to_string(v->i);
    return v && (v->kind == MpValue::STR || v->kind == MpValue::BIN) ? v->s : "";
}

Value to_value(const MpValue & v) {
    switch (v.kind) {
        case MpValue::NIL: return Value();
        case MpValue::BOOL: return make_bool(v.b);
        case MpValue::INT: return make_int(v.i);
        case MpValue::FLOAT: { Value x; x.kind = Value::FLOAT; x.d = v.d; return x; }
        case MpValue::STR: case MpValue::BIN: return make_str(v.s);
        case MpValue::ARRAY: {
            std::vector<Value> l;
            for (const auto & e : v.arr) l.push_back(to_value(e));
            return make_list(std::move(l));
        }
        case MpValue::MAP: {
            OrderedMap<Value> m;
            for (const auto & kv : v.map) m[kv.first] = to_value(kv.second);
            return make_map(std::move(m));
        }
    }
    return Value();
}

// Moves the complete characters from the front of `bytes` into the result; an
// unfinished one stays behind for the next token. Bytes that can never become a
// character, and with `all` an unfinished rest, turn into U+FFFD.
std::string take_text(std::string & bytes, size_t upto, bool all) {
    std::string out;
    size_t i = 0;
    while (i < upto) {
        const unsigned char c = (unsigned char) bytes[i];
        const size_t len = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
        size_t have = len ? 1 : 0;
        while (have && have < len && i + have < bytes.size() && ((unsigned char) bytes[i + have] & 0xC0) == 0x80) ++have;
        if (len && have == len) { out.append(bytes, i, len); i += len; continue; }
        if (len && i + have == bytes.size() && !all) break;
        out += "\xEF\xBF\xBD";
        i += std::max<size_t>(have, 1);
    }
    bytes.erase(0, i);
    return out;
}

size_t common_start(const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
    const size_t n = std::min(a.size(), b.size());
    return (size_t) (std::mismatch(a.begin(), a.begin() + (long) n, b.begin()).first - a.begin());
}

int64_t machine_bytes() {
#ifdef __APPLE__
    int64_t n = 0;
    size_t size = sizeof n;
    return sysctlbyname("hw.memsize", &n, &size, nullptr, 0) == 0 ? n : 0;
#else
    return (int64_t) sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE);
#endif
}

using Time = std::chrono::steady_clock;

std::string loops_error(int most) { return "loops must be a whole number " + (most ? "1 to " + std::to_string(most) : std::string("from 1")); }

} // namespace

struct Engine::Slot {
    td_seq * seq = nullptr;
    int loops = 0;
    std::vector<int32_t> ids;   // the tokens whose state seq holds
    size_t prompt = 0;          // length of the last chat's prompt within ids
    bool busy = false;
    uint64_t used = 0;
};

struct Engine::Chat {
    std::string id;
    Client client;
    Sampling sampling;
    int loops = 0;                 // 0: as many as the model has, set once it is known
    std::vector<int32_t> prompt, output;
    std::shared_ptr<Slot> slot;    // null while waiting in line
    int cached = 0;                // prompt tokens that needed no reading
    std::vector<float> logits;     // after the newest token
    bool reading = true;           // prompt not finished
    bool in_think = false;
    int64_t budget = 0;            // thinking tokens left before the close marker is put in
    bool force_close = false;
    std::string text;              // decoded, not yet sent
    std::vector<MpValue> text_ids; // the tokens it came from
    bool gone = false, over = false;
    Pcg rng{0};
    Time::time_point began = Time::now();
};

bool Engine::open(const EngineConfig & cfg, Door * door, const volatile std::sig_atomic_t * stop, std::string * error) {
    cfg_ = cfg;
    door_ = door;
    stop_ = stop;
    if (td_abi_version() != TD_ABI_VERSION) { *error = "the engine library is of another version than doryd"; return false; }
    if (!read_meta(error)) return false;
    wake();
    loader_.join();
    return settle(error);
}

bool Engine::mark(const char * path, FileMark * m) {
    struct stat st;
    if (stat(path, &st) != 0) return false;
    *m = { st.st_dev, st.st_ino, st.st_size, st.st_mtime };
    return true;
}

// Name, tokenizer and template of the file. They stay in memory during sleep.
bool Engine::read_meta(std::string * error) {
    const EngineConfig & cfg = cfg_;
    GgufMeta meta;
    if (!mark(cfg.gguf, &file_)) { *error = std::string("no model file ") + cfg.gguf; return false; }
    tok_ = Tokenizer();
    if (!gguf_read_meta(cfg.gguf, &meta)) { *error = "gguf_read_meta: " + meta.error; return false; }
    if (!tok_.load(meta, error)) return false;
    if (tok_.spec().template_text.empty()) { *error = "tokenizer.chat_template missing"; return false; }
    think_open_ = tok_.find_token(THINK_OPEN);
    think_close_ = tok_.find_token(THINK_CLOSE);
    if (cfg_.model_name.empty()) cfg_.model_name = gguf_get_str(meta, "general.name", "model");
    // The maker's own sampling values hold where a request says nothing.
    const auto number = [&](const char * key, double def) {
        const auto it = meta.kv.find(key);
        return it != meta.kv.end() && (it->second.kind == KvValue::FLOAT32 || it->second.kind == KvValue::FLOAT64) ? it->second.d : def;
    };
    default_temperature_ = number("general.sampling.temp", 1.0);
    default_repetition_ = number("general.sampling.penalty_repeat", 1.0);
    default_top_k_ = gguf_get_int(meta, "general.sampling.top_k", -1);
    return true;
}

void Engine::wake() {
    if (state_ != State::asleep) return;
    state_ = State::waking;
    loaded_ = false;
    load_error_.clear();
    load_began_ = Time::now();
    loader_ = std::thread([this] {
        char err[256] = "";
        FileMark now{};
        if (!mark(cfg_.gguf, &now)) load_error_ = std::string("no model file ") + cfg_.gguf;
        else if (now.dev != file_.dev || now.ino != file_.ino || now.size != file_.size || now.time != file_.time) load_error_ = FILE_CHANGED;
        else if (td_open(cfg_.gguf, cfg_.backend, cfg_.threads, cfg_.max_ctx, cfg_.snapshot_block, &engine_, err, sizeof err) != 0) load_error_ = std::string("td_open failed: ") + err;
        else if (td_get_info(engine_, &loaded_info_) != 0) load_error_ = "td_get_info failed";
        loaded_ = true;
    });
}

void Engine::fit_sessions() {
    const double gb = 1 << 30;
    const int64_t machine = machine_bytes();
    const int n = sessions_that_fit(machine, file_.size, info_.state_bytes_per_seq, cfg_.max_sessions);
    if (n == sessions_) return;
    sessions_ = n;
    std::fprintf(stderr, "%d of at most %d conversations at once: 1/%d of the machine's %.1f GB, less %.1f GB weights and %.1f GB work space, at %.2f GB each\n",
                 n, cfg_.max_sessions, kMemoryShare, machine / gb, file_.size / gb, kWorkSpace / gb, info_.state_bytes_per_seq / gb);
}

// The load is over: awake, or back asleep with the waiting chats told why.
bool Engine::settle(std::string * error) {
    if (loader_.joinable()) loader_.join();
    last_ = Time::now();
    if (!load_error_.empty()) {
        if (engine_) td_close(engine_);
        engine_ = nullptr;
        state_ = State::asleep;
        *error = load_error_;
        // The waiting prompts were made with the old file's tokenizer.
        std::string again;
        if (load_error_ == FILE_CHANGED) {
            info_ = {};
            known_ = read_meta(&again);
            if (!known_) *error = again;
        }
        for (const auto & c : live_) if (!c->over) fail(c, "the model could not be loaded: " + *error, "engine_gone");
        return false;
    }
    state_ = State::awake;
    info_ = loaded_info_;
    for (const auto & c : live_) {
        if (!c->loops) c->loops = info_.max_loops;
        else if (!c->over && c->loops > info_.max_loops) fail(c, loops_error(info_.max_loops), "bad_request");
    }
    wake_s_ = std::chrono::duration<double>(last_ - load_began_).count();
    fit_sessions();
    // Saved states are small for Jag. An engine whose states are large keeps two: the
    // newest may lie in the last words of a prompt, which the next prompt does not have.
    const int64_t fit = (256ll << 20) / sessions_ / std::max<int64_t>(info_.snapshot_bytes_per_seq, 1);
    keep_snapshots_ = (int) std::min<int64_t>(std::max<int64_t>(fit, 2), cfg_.max_ctx / cfg_.snapshot_block + 1);
    return true;
}

void Engine::sleep() {
    slots_.clear();
    if (engine_) td_close(engine_);  // frees every sequence
    engine_ = nullptr;
    state_ = State::asleep;
    // What was freed goes back to the system now, not when somebody needs it.
#ifdef __APPLE__
    malloc_zone_pressure_relief(nullptr, 0);
#elif defined(__GLIBC__)
    malloc_trim(0);
#endif
}

bool Engine::close() {
    for (const auto & c : live_) if (!c->over) fail(c, "the engine is shutting down", "engine_gone");
    live_.clear();
    if (state_ == State::waking) {
        if (!loaded_) return false;
        loader_.join();
    }
    sleep();
    return true;
}

int Engine::wait_ms() const {
    if (state_ == State::waking) return 10;
    if (!live_.empty()) return 0;
    if (state_ == State::asleep || cfg_.idle_s <= 0) return 1000;
    const double left = cfg_.idle_s - std::chrono::duration<double>(Time::now() - last_).count();
    return (int) std::min(1000.0, std::max(0.0, left) * 1000 + 1);
}

void Engine::send(const ChatPtr & c, const MpValue & frame) {
    if (!c->gone && !door_->reply(c->client, frame)) {
        c->gone = true;
        std::fprintf(stderr, "chat %s: client is gone\n", c->id.c_str());
    }
}

void Engine::answer_door(int wait) {
    for (;; wait = 0) {
        MpValue request;
        Client client;
        try {
            if (!door_->receive(wait, &client, &request)) return;
            dispatch(request, client);
        } catch (const std::exception & e) {  // one request may fail, the others go on
            std::fprintf(stderr, "a request failed: %s\n", e.what());
            door_->reply(client, mp_map({{"type", mp_str("error")}, {"id", mp_str(get_str(request, "id"))}, {"code", mp_str("internal")}, {"message", mp_str(e.what())}}));
        }
    }
}

void Engine::dispatch(const MpValue & req, const Client & client) {
    const std::string op = get_str(req, "op"), id = get_str(req, "id");
    const auto find = [&](const std::string & chat) {
        for (const auto & c : live_) if (!c->over && c->id == chat && c->client == client) return c;
        return ChatPtr();
    };
    std::string error;
    if (!known_ && (op == "chat" || op == "tokenize" || op == "wake") && !(known_ = read_meta(&error))) {
        door_->reply(client, mp_map({{"type", mp_str("error")}, {"id", mp_str(id)}, {"code", mp_str("engine_gone")}, {"message", mp_str("the model could not be loaded: " + error)}}));
        return;
    }
    try {
        if (op == "info") {
            MpValue info = mp_map({{"type", mp_str("info")}, {"id", mp_str(id)}, {"model", mp_str(cfg_.model_name)},
                {"max_model_len", mp_int(cfg_.max_ctx)}, {"protocol", mp_int(1)}, {"think_start", mp_int(think_open_)},
                {"think_end", mp_int(think_close_)}, {"eos", mp_int(tok_.spec().eos_id)}});
            // The words of vllm/entrypoints/tetnic_doorman.py: this door has an engine that sleeps when nobody asks.
            if (cfg_.idle_s > 0) {
                info.map["doorman"] = mp_bool(true);
                info.map["asleep"] = mp_bool(state_ != State::awake);
                info.map["waking"] = mp_bool(state_ == State::waking);
                info.map["wake_s"] = mp_double(wake_s_);
            }
            door_->reply(client, info);
        } else if (op == "wake") {
            wake();
            last_ = Time::now();
            door_->reply(client, mp_map({{"type", mp_str("result")}, {"id", mp_str(id)},
                {"result", mp_map({{"asleep", mp_bool(state_ != State::awake)}, {"wake_s", mp_double(wake_s_)}})}}));
        } else if (op == "chat") {
            if (id.empty()) throw std::invalid_argument("a chat needs an id");
            if (find(id)) {
                door_->reply(client, mp_map({{"type", mp_str("error")}, {"id", mp_str(id)}, {"code", mp_str("duplicate")},
                                             {"message", mp_str("this chat id is already running on this connection")}}));
                return;
            }
            start_chat(req, client);
        } else if (op == "tokenize") {
            std::vector<MpValue> ids;
            for (int t : prompt_ids(req)) ids.push_back(mp_int(t));
            const MpValue * count_only = get(req, "count_only");
            const int64_t n = (int64_t) ids.size();
            door_->reply(client, mp_map({{"type", mp_str("tokens")}, {"id", mp_str(id)}, {"count", mp_int(n)},
                                         {"token_ids", count_only && count_only->b ? mp_nil() : mp_array(std::move(ids))}}));
        } else if (op == "abort") {
            const ChatPtr c = find(id);
            if (c) return finish(c, "abort");
            door_->reply(client, mp_map({{"type", mp_str("error")}, {"id", mp_str(id)}, {"code", mp_str("not_found")},
                                         {"message", mp_str("abort: no running chat with this id on this connection")}}));
        } else if (op == "running") {
            const std::string chat = get_str(req, "chat");
            door_->reply(client, mp_map({{"type", mp_str("running")}, {"id", mp_str(id)}, {"chat", mp_str(chat)},
                                         {"running", mp_bool(find(chat) != nullptr)}}));
        } else if (op == "seats") {
            const int64_t held = (int64_t) live_.size(), seats = sessions_;
            door_->reply(client, mp_map({{"type", mp_str("seats")}, {"id", mp_str(id)}, {"seats", mp_int(seats)},
                {"running", mp_int(std::min(held, seats))}, {"waiting", mp_int(std::max<int64_t>(held - seats, 0))},
                {"free", mp_int(std::max<int64_t>(seats - held, 0))}}));
        } else if (op == "usage") {
            // The tetnic's health page asks this to see whether the engine lives. No knobs here, only the ops.
            const std::string name = get_str(req, "name"), list = get_str(req, "list");
            const auto entry = [](const char * n, const char * what) {
                return mp_map({{"name", mp_str(n)}, {"kind", mp_str("method")}, {"summary", mp_str(what)}, {"needs_key", mp_bool(false)}});
            };
            const std::vector<MpValue> ops = { entry("info", "The model, its context, and whether the engine sleeps."), entry("chat", "One answer, as a stream."),
                entry("abort", "End a running chat."), entry("running", "Whether a chat still runs."), entry("seats", "Chats at once: all, running, waiting, free."),
                entry("tokenize", "The tokens of messages or a text."), entry("wake", "Wake the engine if it sleeps."), entry("usage", "This list, or one entry of it.") };
            MpValue answer = mp_map({{"type", mp_str("usage")}, {"id", mp_str(id)}});
            if (!name.empty()) {
                for (const MpValue & o : ops) if (get_str(o, "name") == name) answer.map["usage"] = o;
                if (!answer.map.count("usage")) {
                    door_->reply(client, mp_map({{"type", mp_str("error")}, {"id", mp_str(id)}, {"code", mp_str("not_found")}, {"message", mp_str("no knob or method named '" + name + "'")}}));
                    return;
                }
            } else if (list.empty() || list == "methods") answer.map["methods"] = mp_array(ops);
            else answer.map["knobs"] = mp_array({});
            door_->reply(client, answer);
        } else {
            throw std::invalid_argument("unknown op '" + op + "'");
        }
    } catch (const std::invalid_argument & e) {
        door_->reply(client, mp_map({{"type", mp_str("error")}, {"id", mp_str(id)}, {"code", mp_str("bad_request")}, {"message", mp_str(e.what())}}));
    }
}

std::vector<int> Engine::prompt_ids(const MpValue & req) const {
    const MpValue * messages = get(req, "messages");
    const MpValue * text = get(req, "text");
    if (!messages && text && text->kind == MpValue::STR) return tok_.encode(text->s, false);
    if (!messages || messages->kind != MpValue::ARRAY || messages->arr.empty()) throw std::invalid_argument("messages must be a list with at least one entry");
    std::map<std::string, Value> ctx = { {"add_generation_prompt", make_bool(true)}, {"tools", make_list({})}, {"enable_thinking", make_bool(true)},
                                         {"preserve_thinking", make_bool(false)}, {"bos_token", make_str(tok_.decode({tok_.spec().bos_id}))} };
    if (const MpValue * v = get(req, "add_generation_prompt")) ctx["add_generation_prompt"] = to_value(*v);
    if (const MpValue * kwargs = get(req, "chat_template_kwargs"))
        for (const auto & kv : kwargs->map) ctx[kv.first] = to_value(kv.second);
    ctx["messages"] = to_value(*messages);
    std::string rendered, error;
    if (!template_render(tok_.spec().template_text, ctx, &rendered, &error)) throw std::invalid_argument("chat template: " + error);
    return tok_.encode(rendered, true);
}

void Engine::start_chat(const MpValue & req, const Client & client) {
    const ChatPtr c = std::make_shared<Chat>();
    c->id = get_str(req, "id");
    c->client = client;
    Sampling defaults;
    defaults.temperature = default_temperature_;
    defaults.repetition_penalty = default_repetition_;
    defaults.top_k = default_top_k_;
    std::string error;
    if (!parse_sampling(get(req, "sampling"), defaults, &c->sampling, &error)) throw std::invalid_argument(error);
    c->rng = Pcg(c->sampling.seed >= 0 ? (uint64_t) c->sampling.seed : ((uint64_t) std::random_device()() << 32) | std::random_device()());

    // Two template keywords are also ours: loops (Dory) and the thinking budget.
    // info_ is of the file that an asleep or waking engine reads again: another file
    // never wakes at once, settle() then forgets info_ and judges the next chats itself.
    c->loops = info_.max_loops;
    c->budget = 8000;
    if (const MpValue * kwargs = get(req, "chat_template_kwargs")) {
        if (const MpValue * v = get(*kwargs, "loops")) {
            if (v->kind != MpValue::INT || v->i < 1 || v->i > (c->loops ? c->loops : INT_MAX)) throw std::invalid_argument(loops_error(c->loops));
            c->loops = (int) v->i;
        }
        if (const MpValue * v = get(*kwargs, "thinking_budget_tokens")) c->budget = v->kind == MpValue::INT ? v->i : (int64_t) v->d;
    }
    const std::vector<int> ids = prompt_ids(req);
    c->prompt.assign(ids.begin(), ids.end());
    if (c->prompt.empty()) throw std::invalid_argument("the prompt is empty");
    const int64_t room = cfg_.max_ctx - (int64_t) c->prompt.size();
    if (room <= 0) throw std::invalid_argument("prompt has " + std::to_string(c->prompt.size()) + " tokens; max_model_len is " + std::to_string(cfg_.max_ctx));
    const bool clamped = c->sampling.max_tokens > room;
    if (clamped) c->sampling.max_tokens = room;

    // The prompt may end inside a thinking block it opened itself; what already
    // stands in that block counts against the budget.
    for (size_t i = 0; i < c->prompt.size(); ++i) {
        if (c->prompt[i] == think_close_) c->in_think = false;
        if (c->prompt[i] == think_open_) { c->in_think = true; c->budget -= (int64_t) (c->prompt.size() - i - 1); }
    }
    if (c->in_think && c->budget < 0) c->budget = 0;
    live_.push_back(c);
    send(c, mp_map({{"type", mp_str("start")}, {"id", mp_str(c->id)}, {"prompt_tokens", mp_int((int64_t) c->prompt.size())},
                    {"in_think", mp_bool(c->in_think)}, {"protocol", mp_int(1)}, {"max_tokens", mp_int(c->sampling.max_tokens)},
                    {"max_tokens_clamped", mp_bool(clamped)}}));
}

// Another chat is just reading the same beginning (a tetnic's common start, asked
// by two people at once): waiting for it is quicker than reading it twice.
bool Engine::read_by_another(const ChatPtr & c) const {
    if (!cfg_.reuse) return false;
    size_t kept = 0, coming = 0;
    for (const auto & s : slots_) if (s->loops == c->loops) kept = std::max(kept, common_start(s->ids, c->prompt));
    for (const auto & o : live_)
        if (o != c && !o->over && o->slot && o->reading && o->loops == c->loops) coming = std::max(coming, common_start(o->prompt, c->prompt));
    return coming >= kept + (size_t) cfg_.snapshot_block;
}

// Finds the conversation to go on from: the kept one that shares the longest
// beginning with the prompt. If the chat continues it, it is taken over; if
// both only start the same way (a common system prompt), it is copied, so its
// own next turn stays quick too.
bool Engine::give_slot(const ChatPtr & c) {
    if ((int) slots_.size() < sessions_) slots_.push_back(std::make_shared<Slot>());
    std::shared_ptr<Slot> best, oldest;
    size_t shared = 0;
    for (const auto & s : slots_) {
        if (!s->busy && (!oldest || s->used < oldest->used)) oldest = s;
        const size_t same = s->loops == c->loops ? std::min(common_start(s->ids, c->prompt), c->prompt.size() - 1) : 0;
        if (same > shared || (same && same == shared && best->busy)) { best = s; shared = same; }
    }
    if (!oldest) return false;
    char err[256] = "";
    if (!cfg_.reuse) best = nullptr;
    const bool enough = shared >= (size_t) cfg_.snapshot_block;  // worth keeping something of it
    const bool take_over = best && !best->busy && (shared + 1 >= best->prompt || (enough && best == oldest));
    if (!take_over && !enough) best = nullptr;
    const std::shared_ptr<Slot> s = take_over ? best : oldest;
    bool ok = true;
    if (!take_over) {
        if (s->seq) td_drop_seq(s->seq, err, sizeof err);
        s->seq = nullptr;
        s->ids.clear();
        s->loops = c->loops;
        if (best) {
            ok = td_copy_seq(best->seq, &s->seq, err, sizeof err) == 0;
            if (ok) s->ids = best->ids;
        } else {
            ok = td_open_seq(engine_, c->loops, keep_snapshots_, &s->seq, err, sizeof err) == 0;
        }
    }
    int reached = 0;
    ok = ok && td_truncate_seq(s->seq, (int) shared, &reached, err, sizeof err) == 0;
    if (!ok) {
        if (s->seq) td_drop_seq(s->seq, err, sizeof err);
        s->seq = nullptr;
        s->ids.clear();
        fail(c, std::string("no memory for this chat: ") + err, "internal");
        return true;
    }
    s->ids.resize((size_t) reached);
    s->busy = true;
    s->prompt = c->prompt.size();
    c->slot = s;
    c->cached = reached;
    c->logits.resize((size_t) info_.vocab_size);
    return true;
}

bool Engine::work(const ChatPtr & c, const int32_t * tokens, int n, bool want) {
    char err[256] = "";
    const int32_t nt = n, w = want;
    int rc = 0;
    const auto pass = [&] {
        try { rc = td_work(engine_, 1, &c->slot->seq, tokens, &nt, &w, c->logits.data(), err, sizeof err); }
        catch (const std::exception & e) { rc = -1; std::snprintf(err, sizeof err, "%s", e.what()); }
    };
    if (n == 1) pass();
    else {
        // A long pass takes seconds on a slow machine. The door answers meanwhile: a tetnic
        // that hears nothing for three seconds takes the engine for dead.
        std::atomic<bool> done{false};
        std::thread worker([&] { pass(); done = true; });
        while (!done && !*stop_) answer_door(1);
        if (!done) {  // a pass can not be broken off, but nobody needs its result any more
            for (const auto & l : live_) if (!l->over) fail(l, "the engine is shutting down", "engine_gone");
            door_->shutdown();
            std::fprintf(stderr, "doryd stopped\n");
            std::_Exit(0);
        }
        worker.join();
    }
    if (rc != 0) {
        td_drop_seq(c->slot->seq, err, 0);
        c->slot->seq = nullptr;
        c->slot->ids.clear();
        if (!c->over) fail(c, std::string("engine: ") + err, "internal");
        return false;
    }
    c->slot->ids.insert(c->slot->ids.end(), tokens, tokens + n);
    return true;
}

// One pass of the prompt. Passes end on multiples of the longest pass, and the
// last one starts on a multiple of the snapshot block: a conversation read from
// a kept state is then cut into the same last pass as one read from the start,
// and the state just before it is kept for the next turn.
void Engine::step_prompt(const ChatPtr & c, bool alone) {
    const int at = (int) c->slot->ids.size(), all = (int) c->prompt.size(), block = cfg_.snapshot_block;
    const int pass = alone ? std::max(kPass / block, 1) * block : block;
    const int last = (all - 1) / block * block;
    const int end = at < last ? std::min((at / pass + 1) * pass, last) : all;
    if (!work(c, c->prompt.data() + at, end - at, end == all)) return;
    c->reading = end < all;
    if (c->over) return;  // aborted during the pass
    send(c, mp_map({{"type", mp_str("progress")}, {"id", mp_str(c->id)}, {"computed", mp_int(end)}, {"prompt", mp_int(all)}, {"cached", mp_int(c->cached)},
                    {"elapsed_ms", mp_int(std::chrono::duration_cast<std::chrono::milliseconds>(Time::now() - c->began).count())}}));
}

// Sends the decoded text that can not change any more: whole characters, and
// nothing that may still grow into a stop string.
void Engine::emit(const ChatPtr & c, bool last) {
    size_t hold = 0;
    if (!last)
        for (const std::string & stop : c->sampling.stop)
            for (size_t n = std::min(stop.size() - 1, c->text.size()); n > hold; --n)
                if (c->text.compare(c->text.size() - n, n, stop, 0, n) == 0) hold = n;
    std::string ready = take_text(c->text, c->text.size() - hold, last);
    if (c->text_ids.empty() || (ready.empty() && !last)) return;
    send(c, mp_map({{"type", mp_str("delta")}, {"id", mp_str(c->id)}, {"token_ids", mp_array(std::move(c->text_ids))}, {"text", mp_str(std::move(ready))}}));
    c->text_ids.clear();
}

void Engine::step_word(const ChatPtr & c) {
    const int32_t tok = c->force_close ? think_close_ : sample(c->logits, c->sampling, c->prompt, c->output, c->rng);
    if (tok < 0) {
        c->slot->ids.clear();  // nobody goes on from such a state
        return fail(c, "the model gave no numbers to choose a word from (NaN)", "internal");
    }
    c->force_close = false;
    c->output.push_back(tok);
    const auto among = [tok](const std::vector<int> & ids) { return std::find(ids.begin(), ids.end(), tok) != ids.end(); };
    if ((among(tok_.spec().eog_ids) && !(c->sampling.ignore_eos && tok == tok_.spec().eos_id)) || among(c->sampling.stop_token_ids)) return finish(c, "stop");

    c->text += tok_.decode_one(tok);
    c->text_ids.push_back(mp_int(tok));
    size_t cut = std::string::npos;
    for (const std::string & stop : c->sampling.stop) cut = std::min(cut, c->text.find(stop));
    if (cut != std::string::npos) { c->text.resize(cut); return finish(c, "stop"); }
    if ((int64_t) c->output.size() >= c->sampling.max_tokens) return finish(c, "length");
    emit(c, false);

    if (tok == think_open_) c->in_think = true;
    if (tok == think_close_) c->in_think = false;
    c->force_close = c->in_think && think_close_ >= 0 && --c->budget < 0;
    work(c, &tok, 1, true);
}

void Engine::finish(const ChatPtr & c, const char * reason) {
    emit(c, true);
    c->over = true;
    send(c, mp_map({{"type", mp_str("done")}, {"id", mp_str(c->id)}, {"finish_reason", mp_str(reason)},
                    {"completion_tokens", mp_int((int64_t) c->output.size())}, {"cached_tokens", mp_int(c->slot ? c->cached : -1)}}));
}

void Engine::fail(const ChatPtr & c, const std::string & message, const char * code) {
    c->over = true;
    std::fprintf(stderr, "chat %s: %s\n", c->id.c_str(), message.c_str());
    send(c, mp_map({{"type", mp_str("error")}, {"id", mp_str(c->id)}, {"code", mp_str(code)}, {"message", mp_str(message)}}));
}

void Engine::run_round() {
    std::string error;
    if (state_ == State::waking && loaded_) {
        if (settle(&error)) std::fprintf(stderr, "awake after %.2f s, %zu waiting\n", wake_s_, live_.size());
        else std::fprintf(stderr, "still asleep: %s\n", error.c_str());
    }
    if (!live_.empty()) last_ = Time::now();
    else if (state_ == State::awake && cfg_.idle_s > 0 && std::chrono::duration<double>(Time::now() - last_).count() >= cfg_.idle_s) {
        sleep();
        std::fprintf(stderr, "asleep: no question for %.0f s\n", cfg_.idle_s);
    }
    const std::vector<ChatPtr> now(live_.begin(), live_.end());
    int running = 0;
    for (const auto & c : now) running += c->slot != nullptr;
    for (const auto & c : now) {
        if (c->gone) c->over = true;
        try {
            if (c->over) {}
            else if (!c->slot && state_ == State::awake && running < sessions_ && !read_by_another(c)) running += give_slot(c);
            else if (c->slot && c->reading) step_prompt(c, running == 1);
            else if (c->slot) step_word(c);
        } catch (const std::exception & e) {
            if (c->slot) c->slot->ids.clear();
            if (!c->over) fail(c, e.what(), "internal");
        }
        if (c->over && c->slot) { c->slot->busy = false; c->slot->used = ++clock_; }
    }
    // A new chat is what wakes a sleeping engine; one that just failed to load is not tried twice.
    live_.erase(std::remove_if(live_.begin(), live_.end(), [](const ChatPtr & c) { return c->over; }), live_.end());
    if (!live_.empty()) wake();
}

} // namespace doryd
