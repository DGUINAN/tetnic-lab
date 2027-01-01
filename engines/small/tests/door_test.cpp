// Starts a doryd, talks to its door the way a tetnic does (ZMQ DEALER, msgpack, one connection per client), and ends it.
// Usage: door_test <test> [test arguments] -- <doryd> <doryd arguments, with --endpoint>
//   basics <expected ids>   ops, 24 greedy words against the library's, a chat, a tool call with its answer, abort, client gone
//   long <text file> <n>    a prompt of about n tokens cut from the file, with a question at the end
//   turns <n>               one conversation of n <= 10 turns with thinking; from the second on it is not read from the start
//   goes-on                 a second question after an answer without thinking, and after one that was broken off, with and
//                           without its last third
//   people <n>              n different chats, first one after the other, then all at once
//   common <text file> <n>  n chats at the same moment with the same long beginning: it is read once
//   steady <seconds>        conversations of 4 turns, one after the other
//   sleep <idle seconds> [link file]   sleeping and waking; start doryd with the same --idle-minutes. With a link to the model
//                           and another copy of the file: the link is turned to the copy while doryd sleeps
//   other-loops <idle seconds> <link file> <other file> <its loops>   the link turns to a model with another number of loops
//   memory <text file> <idle seconds> [prompt tokens, 8000] [people, 4]   what the whole machine holds more than before the
//                           start (Mac only), step by step; start doryd with the same --idle-minutes
//   odd                     requests that no tetnic sends: each fails alone, the door and the next chat go on
//   broken                  with a model that gives only NaN: the chat is told, the door goes on
//   doors                   which tcp addresses a door opens on; start doryd without --endpoint
//   end-asleep / end-waking <idle seconds>   SIGTERM while it sleeps, or while it reads the weights
// Every test prints what it saw; "FAIL" lines and exit code 1 mean something was not as it must be.
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>
#ifdef __APPLE__
#include <libproc.h>
#include <mach/mach.h>
#endif
#include "msgpack.h"
#include "zmq_min.h"

using namespace doryd;
using Clock = std::chrono::steady_clock;

static pid_t g_server = 0;
static int g_failed = 0;
static void check(bool ok, const std::string & what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); g_failed += !ok; }
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Memory the server holds, in MB: on the Mac the number Activity Monitor shows, on Linux the resident size.
static double server_mb() {
#ifdef __APPLE__
    rusage_info_v2 r;
    return proc_pid_rusage(g_server, RUSAGE_INFO_V2, (rusage_info_t *) &r) == 0 ? r.ri_phys_footprint / 1048576.0 : -1;
#else
    long pages = -1, skip;
    std::FILE * f = std::fopen(("/proc/" + std::to_string(g_server) + "/statm").c_str(), "r");
    if (!f || std::fscanf(f, "%ld %ld", &skip, &pages) != 2) pages = -1;
    if (f) std::fclose(f);
    return pages * (double) sysconf(_SC_PAGESIZE) / 1048576;
#endif
}

// Of the whole machine, in MB: pages the chip or the kernel holds, and pages of all processes that no file backs. What a
// Metal engine allocates shows here and not in the process. The median of 9 readings within 4 s.
struct Machine { double wired = 0, anonymous = 0, compressed = 0; };
static Machine machine_mb() {
    Machine m;
#ifdef __APPLE__
    std::vector<double> v[3];
    for (int k = 0; k < 9; ++k) {
        if (k) std::this_thread::sleep_for(std::chrono::milliseconds(500));
        vm_statistics64_data_t s;
        mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &s, &n) != KERN_SUCCESS) return m;
        const double mb = vm_kernel_page_size / 1048576.0;
        v[0].push_back(s.wire_count * mb); v[1].push_back(s.internal_page_count * mb); v[2].push_back(s.compressor_page_count * mb);
    }
    for (auto & x : v) std::sort(x.begin(), x.end());
    m = { v[0][4], v[1][4], v[2][4] };
#endif
    return m;
}

static MpValue msg(const char * role, const std::string & text) { return mp_map({{"role", mp_str(role)}, {"content", mp_str(text)}}); }

struct Answer {
    std::string text, thought, finish, error;
    std::vector<int64_t> ids;
    int64_t prompt = -1, cached = -1, words = 0, progress = 0;
    double first = -1, all = 0;
    double rate() const { return ids.size() > 1 && all > first ? (ids.size() - 1) / (all - first) : 0; }
};

struct Client {
    void * ctx = zmq_init(1), * sock = zmq_socket(ctx, ZMQ_DEALER);
    int n = 0, budget = 0;  // budget: words of thinking, 0 = the engine's own
    explicit Client(const std::string & endpoint) {
        int linger = 0, wait = 300000, v6 = 1;
        zmq_setsockopt(sock, ZMQ_IPV6, &v6, sizeof v6);
        zmq_setsockopt(sock, ZMQ_LINGER, &linger, sizeof linger);
        zmq_setsockopt(sock, ZMQ_RCVTIMEO, &wait, sizeof wait);
        zmq_connect(sock, endpoint.c_str());
    }
    ~Client() { zmq_close(sock); zmq_ctx_term(ctx); }
    void send_bytes(const std::string & bytes) {
        zmq_msg_t m;
        zmq_msg_init_size(&m, bytes.size());
        std::memcpy(zmq_msg_data(&m), bytes.data(), bytes.size());
        zmq_msg_send(&m, sock, 0);
    }
    std::string send(const char * op, MpValue body) {
        const std::string id = std::string(op) + "-" + std::to_string(++n);
        body.kind = MpValue::MAP;
        body.map["op"] = mp_str(op);
        if (!body.map.count("id")) body.map["id"] = mp_str(id);
        send_bytes(mp_encode(body));
        return id;
    }
    MpValue receive() {
        zmq_msg_t m;
        zmq_msg_init(&m);
        MpValue v;
        if (zmq_msg_recv(&m, sock, 0) >= 0) mp_decode((const uint8_t *) zmq_msg_data(&m), zmq_msg_size(&m), &v);
        zmq_msg_close(&m);
        return v;
    }
    MpValue ask(const char * op, MpValue body = MpValue()) { send(op, std::move(body)); return receive(); }

    static MpValue request(const std::vector<MpValue> & messages, int max_tokens, bool think, const MpValue & tools, double temperature) {
        MpValue kwargs = mp_map({{"enable_thinking", mp_bool(think)}});
        if (tools.kind == MpValue::ARRAY) kwargs.map["tools"] = tools;
        return mp_map({{"messages", mp_array(messages)}, {"chat_template_kwargs", kwargs},
                       {"sampling", mp_map({{"temperature", mp_double(temperature)}, {"repetition_penalty", mp_double(1.0)}, {"max_tokens", mp_int(max_tokens)}})}});
    }
    Answer chat(const std::vector<MpValue> & messages, int max_tokens, bool think = true, const MpValue & tools = MpValue(), double temperature = 0,
                const std::function<bool(const Answer &)> & go_on = nullptr) {
        Answer a;
        const auto t0 = Clock::now();
        MpValue body = request(messages, max_tokens, think, tools, temperature);
        if (budget) body.map["chat_template_kwargs"].map["thinking_budget_tokens"] = mp_int(budget);
        const std::string id = send("chat", std::move(body));
        bool thinking = false;
        while (true) {
            MpValue f = receive();
            if (f.kind != MpValue::MAP) { a.error = "no answer from the door"; return a; }
            if (f.map["id"].s != id) continue;
            const std::string type = f.map["type"].s;
            if (type == "start") { a.prompt = f.map["prompt_tokens"].i; thinking = f.map["in_think"].b; }
            if (type == "progress") ++a.progress;
            if (type == "delta") {
                if (a.first < 0) a.first = since(t0);
                for (const auto & t : f.map["token_ids"].arr) a.ids.push_back(t.i);
                std::string t = f.map["text"].s;
                const size_t end = thinking ? t.find("</think>") : std::string::npos;
                if (end != std::string::npos) { a.thought += t.substr(0, end); t = t.substr(end + 8); thinking = false; }
                (thinking ? a.thought : a.text) += t;
                if (go_on && !go_on(a)) return a;
            }
            if (type == "done") { a.finish = f.map["finish_reason"].s; a.words = f.map["completion_tokens"].i; a.cached = f.map["cached_tokens"].i; }
            if (type == "error") a.error = f.map["code"].s + ": " + f.map["message"].s;
            if (type == "done" || type == "error") { a.all = since(t0); return a; }
        }
    }
};

static void show(const char * name, const Answer & a) {
    std::printf("%s: prompt %lld (kept %lld), first word %.2f s, %lld words, %.1f words/s, %s%s\n", name, (long long) a.prompt, (long long) a.cached,
                a.first, (long long) a.words, a.rate(), a.finish.c_str(), a.error.c_str());
}
static std::string line(std::string s, size_t n = 400) {
    for (char & c : s) if (c == '\n') c = ' ';
    return s.size() > n ? s.substr(0, n) + " ..." : s;
}

// Tool calls as the tetnic reads them out of the text: <tool_call><function=name><parameter=key>value</parameter>...
struct Call { std::string name; std::vector<std::pair<std::string, std::string>> args; };
static std::string between(const std::string & s, const std::string & a, const std::string & b, size_t & at) {
    const size_t from = s.find(a, at), to = from == std::string::npos ? from : s.find(b, from + a.size());
    if (to == std::string::npos) { at = to; return ""; }
    at = to + b.size();
    return s.substr(from + a.size(), to - from - a.size());
}
static std::vector<Call> calls(const std::string & text) {
    std::vector<Call> out;
    for (size_t at = 0;;) {
        const std::string body = between(text, "<tool_call>", "</tool_call>", at);
        if (at == std::string::npos) return out;
        Call c;
        size_t in = 0;
        c.name = between(body, "<function=", ">", in);
        while (in != std::string::npos) {
            const std::string p = between(body, "<parameter=", "</parameter>", in);
            if (in == std::string::npos) break;
            const size_t gt = p.find('>');
            std::string v = p.substr(gt + 1);
            if (!v.empty() && v.front() == '\n') v.erase(0, 1);
            if (!v.empty() && v.back() == '\n') v.pop_back();
            c.args.emplace_back(p.substr(0, gt), v);
        }
        out.push_back(c);
    }
}

static MpValue tool(const char * name, const char * what, std::vector<std::pair<const char *, const char *>> params) {
    OrderedMap<MpValue> props;
    std::vector<MpValue> required;
    for (const auto & p : params) { props[p.first] = mp_map({{"type", mp_str("string")}, {"description", mp_str(p.second)}}); required.push_back(mp_str(p.first)); }
    return mp_map({{"type", mp_str("function")}, {"function", mp_map({{"name", mp_str(name)}, {"description", mp_str(what)},
        {"parameters", mp_map({{"type", mp_str("object")}, {"properties", mp_map(props)}, {"required", mp_array(required)}})}})}});
}

static void basics(const std::string & endpoint, const std::string & expected) {
    Client c(endpoint);
    MpValue info = c.ask("info");
    std::printf("info: model %s, max_model_len %lld, think %lld/%lld, eos %lld\n", info.map["model"].s.c_str(), (long long) info.map["max_model_len"].i,
                (long long) info.map["think_start"].i, (long long) info.map["think_end"].i, (long long) info.map["eos"].i);
    check(info.map["type"].s == "info" && !info.map["model"].s.empty() && info.map["think_start"].i > 0 && info.map["max_model_len"].i > 0, "info names the model");
    check(c.ask("seats").map["free"].i > 0, "a seat is free");

    const std::vector<MpValue> hello = { msg("system", "You are a helpful assistant."), msg("user", "Tell me about the city of Bergen in two sentences.") };
    MpValue ids = c.ask("tokenize", Client::request(hello, 24, false, MpValue(), 0));
    std::printf("PROMPT");
    for (const auto & t : ids.map["token_ids"].arr) std::printf(" %lld", (long long) t.i);
    Answer a = c.chat(hello, 24, false);
    std::string got;
    for (int64_t t : a.ids) got += (got.empty() ? "" : " ") + std::to_string(t);
    std::printf("\nGREEDY %s\n%s\n", got.c_str(), line(a.text).c_str());
    if (expected != "-") check(got == expected, "24 greedy words equal the library's");

    a = c.chat({ msg("user", "What is 17 + 25? Answer with the number only.") }, 600);
    show("chat", a);
    std::printf("  thought: %s\n  answer: %s\n", line(a.thought).c_str(), line(a.text).c_str());
    check(a.finish == "stop" && a.text.find("42") != std::string::npos && !a.thought.empty(), "a chat with thinking");
    Answer s = c.chat({ msg("user", "Give me the name of a colour.") }, 400, true, MpValue(), 0.8);
    show("sampled", s);
    std::printf("  answer: %s\n", line(s.text).c_str());
    Answer u = c.chat({ msg("user", "Repeat exactly, nothing else: Grüße aus Bali 🌴 你好") }, 300, false);
    std::printf("  letters: %s\n", line(u.text).c_str());
    check(u.text.find("🌴") != std::string::npos && u.text.find("Grüße") != std::string::npos, "whole characters in the stream");

    const MpValue tools = mp_array({ tool("get_weather", "Get the current weather for a city.", {{"city", "Name of the city"}, {"unit", "celsius or fahrenheit"}}),
                                     tool("send_mail", "Send an e-mail.", {{"to", "Recipient"}, {"body", "Text of the mail"}}) });
    std::vector<MpValue> talk = { msg("user", "What is the weather in Oslo right now, in celsius?") };
    a = c.chat(talk, 1000, true, tools);
    show("tool", a);
    std::printf("  thought: %s\n  text: %s\n", line(a.thought).c_str(), line(a.text).c_str());
    const std::vector<Call> found = calls(a.text);
    bool right = found.size() == 1 && found[0].name == "get_weather" && !found[0].args.empty() && found[0].args[0].first == "city" && found[0].args[0].second == "Oslo";
    check(right, "one call of get_weather for Oslo");
    if (right) {
        OrderedMap<MpValue> args;
        for (const auto & p : found[0].args) args[p.first] = mp_str(p.second);
        talk.push_back(mp_map({{"role", mp_str("assistant")}, {"content", mp_str("")}, {"reasoning_content", mp_str(a.thought)},
            {"tool_calls", mp_array({ mp_map({{"id", mp_str("c1")}, {"type", mp_str("function")}, {"function", mp_map({{"name", mp_str(found[0].name)}, {"arguments", mp_map(args)}})}}) })}}));
        talk.push_back(mp_map({{"role", mp_str("tool")}, {"tool_call_id", mp_str("c1")}, {"content", mp_str("{\"temp_c\": -7, \"condition\": \"snow\"}")}}));
        a = c.chat(talk, 1000, true, tools);
        show("after the tool", a);
        std::printf("  answer: %s\n", line(a.text).c_str());
        check(a.finish == "stop" && a.text.find("7") != std::string::npos && calls(a.text).empty(), "the answer uses the tool's result");
    }

    a = c.chat({ msg("user", "Count from 1 to 5.") }, 200, false, MpValue(), 0);
    MpValue body = Client::request({ msg("user", "Count from 1 to 5.") }, 200, false, MpValue(), 0);
    body.map["sampling"].map["stop"] = mp_array({ mp_str("4") });
    const std::string stop_id = c.send("chat", body);
    std::string stopped;
    for (MpValue f = c.receive(); f.map["type"].s != "done" && f.map["type"].s != "error"; f = c.receive()) if (f.map["id"].s == stop_id) stopped += f.map["text"].s;
    std::printf("  stop string: '%s'\n", line(stopped).c_str());
    check(stopped.find('3') != std::string::npos && stopped.find('4') == std::string::npos, "a stop string ends the answer before itself");

    const auto idle = [&] { return c.ask("seats").map["running"].i == 0; };
    const std::vector<MpValue> story = { msg("user", "Write a very long story about the sea.") };
    const std::string id = c.send("chat", Client::request(story, 4000, false, MpValue(), 0));
    int deltas = 0;
    while (deltas < 5) deltas += c.receive().map["type"].s == "delta";
    const auto t0 = Clock::now();
    c.send("abort", mp_map({{"id", mp_str(id)}}));
    MpValue f;
    do f = c.receive(); while (f.map["type"].s == "delta");
    std::printf("abort answered after %.3f s\n", since(t0));
    check(f.map["type"].s == "done" && f.map["finish_reason"].s == "abort", "abort ends the chat");
    check(c.ask("abort", mp_map({{"id", mp_str("nothing")}})).map["code"].s == "not_found", "an abort of an unknown chat is answered");
    check(idle(), "the seat is free after an abort");
    { Client gone(endpoint); gone.chat(story, 4000, false, MpValue(), 0, [](const Answer & x) { return x.ids.size() < 5; }); }
    const auto t1 = Clock::now();
    while (!idle() && since(t1) < 10) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    std::printf("client gone: seat free after %.3f s\n", since(t1));
    check(since(t1) < 1, "a client that goes away frees its seat within a second");

    check(c.ask("dance").map["code"].s == "bad_request", "an unknown op is refused");
    c.send_bytes("\xc1garbage");
    check(c.receive().map["type"].s == "error", "a broken frame is refused");
    check(c.chat({}, 10).error.find("bad_request") == 0, "an empty chat is refused");
}

static void odd(const std::string & endpoint) {
    Client c(endpoint);
    const int wait = 20000;
    zmq_setsockopt(c.sock, ZMQ_RCVTIMEO, &wait, sizeof wait);
    const std::vector<MpValue> count = { msg("user", "Count from 1 to 5.") };
    const auto alive = [&] { return waitpid(g_server, nullptr, WNOHANG) == 0 && c.ask("info").map["type"].s == "info"; };
    const auto answer = [&](MpValue body) {  // text and end of a chat, or the code of its error
        const std::string id = c.send("chat", std::move(body));
        std::string text;
        while (true) {
            MpValue f = c.receive();
            if (f.kind != MpValue::MAP) return std::string("silence");
            if (f.map["type"].s == "delta") text += f.map["text"].s;
            if (f.map["type"].s == "done") return text + "|" + f.map["finish_reason"].s;
            if (f.map["type"].s == "error") return f.map["code"].s;
        }
    };
    const MpValue plain = Client::request(count, 40, false, MpValue(), 0);
    const std::string right = answer(plain);
    std::printf("  %s\n", line(right).c_str());
    for (const MpValue & stop : { mp_str(""), mp_array({ mp_str("") }), mp_array({}) }) {
        MpValue b = plain;
        b.map["sampling"].map["stop"] = stop;
        check(answer(b) == right, "an empty stop string changes nothing");
    }
    const std::vector<std::pair<const char *, MpValue>> wrong = { {"messages", mp_str("x")}, {"messages", mp_array({ mp_int(1) })}, {"messages", mp_nil()}, {"sampling", mp_str("x")},
        {"sampling", mp_map({{"temperature", mp_double(std::nan(""))}})}, {"sampling", mp_map({{"stop", mp_int(3)}, {"max_tokens", mp_int(1)}})}, {"chat_template_kwargs", mp_array({ mp_int(1) })},
        {"chat_template_kwargs", mp_map({{"tools", mp_int(5)}})}, {"chat_template_kwargs", mp_map({{"thinking_budget_tokens", mp_str("x")}})}, {"id", mp_array({})} };
    MpValue empty = plain;
    empty.map["messages"] = mp_nil();
    empty.map["text"] = mp_str("");
    check(answer(empty) == "bad_request" && c.ask("tokenize", mp_map({{"text", mp_str("")}})).map["count"].i == 0, "an empty prompt is refused, and counts as 0 tokens");
    int answered = 0;
    for (const auto & w : wrong) {
        MpValue b = plain;
        b.map["sampling"].map["max_tokens"] = mp_int(2);
        b.map[w.first] = w.second;
        answered += answer(b) != "silence";
    }
    check(answered == (int) wrong.size() && alive(), "fields of a wrong kind are answered");
    c.send_bytes(std::string(1000000, '\x91') + "\xc0");
    check(c.receive().map["type"].s == "error" && alive(), "a frame of a million lists in each other is refused");
#ifdef __linux__
    // Too little memory for one request: 8 MB of text need more than the 64 MB that are left.
    long pages = 0;
    if (std::FILE * f = std::fopen(("/proc/" + std::to_string(g_server) + "/statm").c_str(), "r")) { if (std::fscanf(f, "%ld", &pages) != 1) pages = 0; std::fclose(f); }
    rlimit before;
    prlimit(g_server, RLIMIT_AS, nullptr, &before);
    const rlimit tight = { (rlim_t) pages * (rlim_t) sysconf(_SC_PAGESIZE) + (64 << 20), before.rlim_max };
    prlimit(g_server, RLIMIT_AS, &tight, nullptr);
    MpValue f = c.ask("tokenize", mp_map({{"text", mp_str(std::string(8 << 20, 'a'))}, {"count_only", mp_bool(true)}}));
    prlimit(g_server, RLIMIT_AS, &before, nullptr);
    std::printf("  %s: %s\n", f.map["code"].s.c_str(), f.map["message"].s.c_str());
    check(f.map["code"].s == "internal" && alive(), "a request that needs too much memory fails alone");
#endif
    check(answer(plain) == right, "the same answer as before");
}

static void broken(const std::string & endpoint) {
    Client c(endpoint);
    for (double t : { 0.0, 1.0 }) {
        const Answer a = c.chat({ msg("user", "Hello") }, 10, false, MpValue(), t);
        std::printf("  %s\n", a.error.c_str());
        check(a.error.find("internal") == 0 && a.ids.empty(), "a chat without numbers is told so");
        check(c.ask("seats").map["running"].i == 0, "its seat is free");
    }
}

static void long_prompt(const std::string & endpoint, const char * file, int64_t want) {
    Client c(endpoint);
    std::string text;
    if (std::FILE * f = std::fopen(file, "r")) { char b[65536]; for (size_t k; (k = std::fread(b, 1, sizeof b, f)) > 0;) text.append(b, k); std::fclose(f); }
    const std::string secret = "\n\nNote for later: the spare key of the boat house is under the blue flower pot.\n\n";
    const auto prompt = [&](size_t bytes) {
        while (bytes < text.size() && ((unsigned char) text[bytes] & 0xC0) == 0x80) ++bytes;
        const std::string part = text.substr(0, bytes);
        size_t mid = part.find('\n', part.size() / 3);
        if (mid == std::string::npos) mid = part.size() / 3;
        return std::vector<MpValue>{ msg("user", part.substr(0, mid) + secret + part.substr(mid) + "\n\nQuestion about the text above: where is the spare key of the boat house? One sentence.") };
    };
    const auto count = [&](size_t bytes) { return c.ask("tokenize", mp_map({{"messages", mp_array(prompt(bytes))}, {"count_only", mp_bool(true)}})).map["count"].i; };
    size_t lo = 0, hi = text.size();
    while (lo + 64 < hi) { const size_t mid = (lo + hi) / 2; (count(mid) <= want ? lo : hi) = mid; }
    const auto t0 = Clock::now();
    const int64_t n = count(lo);
    std::printf("template and tokenizer: %.3f s for %lld tokens\n", since(t0), (long long) n);
    // Meanwhile somebody else asks what a tetnic's health page asks.
    double slowest = 0;
    bool all = true;
    std::atomic<bool> read{false};
    std::thread watching([&] {
        Client w(endpoint);
        while (!read) {
            const auto t1 = Clock::now();
            all &= w.ask("usage", mp_map({{"name", mp_str("usage")}})).map["type"].s == "usage" && w.ask("info").map["type"].s == "info";
            slowest = std::max(slowest, since(t1));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    });
    Answer a = c.chat(prompt(lo), 600, true, MpValue(), 0, [&](const Answer &) { read = true; return true; });
    read = true;
    watching.join();
    show("long", a);
    std::printf("  slowest answer to usage and info while it reads: %.3f s\n", slowest);
    check(all && slowest < 1, "the door answers while a long prompt is read");
    std::printf("  reading %.0f tokens/s, %lld progress frames, memory %.0f MB\n  answer: %s\n", a.prompt / a.first, (long long) a.progress, server_mb(), line(a.text).c_str());
    check(a.text.find("flower pot") != std::string::npos, "it finds the sentence hidden in the first third");
    Answer b = c.chat(prompt(lo), 600);
    show("again", b);
    check(b.ids == a.ids, "the same words when asked again from the kept state");

    // Given up while it is read: the end is told at once, and the next one is right.
    std::vector<MpValue> other = prompt(lo);
    other[0].map["content"].s.insert(0, "Another text. ");
    const std::string id = c.send("chat", Client::request(other, 600, true, MpValue(), 0));
    MpValue f;
    do f = c.receive(); while (f.map["type"].s != "progress");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto t2 = Clock::now();
    c.send("abort", mp_map({{"id", mp_str(id)}}));
    do f = c.receive(); while (f.map["type"].s == "progress");
    std::printf("abort while reading: answered after %.3f s\n", since(t2));
    check(f.map["type"].s == "done" && f.map["finish_reason"].s == "abort" && since(t2) < 1, "an abort while it reads is answered at once");
    b = c.chat(prompt(lo), 600);
    check(b.ids == a.ids, "the same words after somebody else's prompt was given up");
}

static const char * QUESTIONS[10] = {
    "I want to plant a small vegetable garden. What are three easy vegetables for a beginner? Keep it short.",
    "Which of the three needs the least water?", "How deep should I plant its seeds?", "My soil is heavy clay. What can I do about that?",
    "How often should I water in a hot summer?", "Slugs eat my salad. Name two ways to stop them without poison.",
    "Which vegetable from your first answer is ready to harvest first?", "Write a shopping list for all we talked about.",
    "How much will that cost, roughly?", "Sum up our plan in three sentences." };

// Longer than one snapshot block, so that there is something to keep from the first turn on.
static const char * GARDENER = "You are a friendly gardener. You have worked for thirty years in a small village by the sea, "
    "where the winters are mild and the wind is strong. You know vegetables, herbs, fruit trees and flowers, and you like to give advice that costs little money. "
    "You never recommend poison. When somebody asks about animals in the garden, you look for a way that keeps the animals alive. When a question can not be answered "
    "without knowing more about the place, you say what you assume. You use simple words, no lists longer than five lines, and no Latin names of plants. "
    "If somebody asks about something that has nothing to do with gardens, you answer it shortly and come back to the garden.";

static void turns(const std::string & endpoint, int n, bool reuse) {
    Client c(endpoint);
    c.budget = 400;
    std::vector<MpValue> talk = { msg("system", std::string(GARDENER) + " Answer in at most five sentences.") };
    for (int t = 0; t < n; ++t) {
        talk.push_back(msg("user", QUESTIONS[t % 10]));
        const Answer a = c.chat(talk, 1500);
        if (!a.error.empty()) { check(false, a.error); return; }
        std::printf("TURN %d prompt %lld kept %lld read %lld first %.3f words %lld rate %.1f mem %.0f %s | %s\n", t + 1, (long long) a.prompt, (long long) a.cached,
                    (long long) (a.prompt - a.cached), a.first, (long long) a.words, a.rate(), server_mb(), a.finish.c_str(), line(a.text, 100000).c_str());
        if (reuse && t > 0) check(a.cached > 0, "not read from the start");
        talk.push_back(msg("assistant", a.text));
    }
}

static void goes_on(const std::string & endpoint, bool reuse) {
    for (const char * how : { "whole", "broken off", "broken off, last third lost" }) {
        const bool broken_off = *how == 'b', lost = std::strstr(how, "lost");
        Client c(endpoint);
        std::vector<MpValue> talk = { msg("system", GARDENER), msg("user", std::string("Tell me in about 400 words how you spend a day in ") + (!broken_off ? "spring." : lost ? "winter." : "summer.")) };
        Answer a = c.chat(talk, 400, false, MpValue(), 0, [&](const Answer & x) { return !broken_off || x.ids.size() < 200; });
        if (broken_off) {
            const std::string id = "chat-" + std::to_string(c.n);
            c.send("abort", mp_map({{"id", mp_str(id)}}));
            for (MpValue f = c.receive(); f.map["type"].s == "delta"; f = c.receive()) a.text += f.map["text"].s;
            if (lost) a.text.resize(a.text.rfind(' ', a.text.size() * 2 / 3));
        }
        check(a.error.empty() && a.ids.size() >= 200, "an answer longer than one snapshot block");
        talk.push_back(msg("assistant", a.text));
        talk.push_back(msg("user", "And in autumn? Two sentences."));
        const Answer b = c.chat(talk, 100, false);
        show((std::string("after an answer, ") + how).c_str(), b);
        std::printf("GOES-ON %s\n", line(b.text, 100000).c_str());
        check(b.error.empty() && !b.ids.empty(), "answered");
        if (reuse) check(b.cached >= (lost ? (a.prompt - 1) / 128 * 128 : a.prompt + (int64_t) a.ids.size() - 3), lost ? "the first prompt is not read again" : "neither the first prompt nor the answer is read again");
    }
}

static const char * TASKS[4] = { "Explain in about 150 words how a lighthouse works.", "Write a short story of about 150 words about a lost dog.",
    "Describe in about 150 words how bread is baked.", "Give me advice in about 150 words for learning to swim as an adult." };

static void people(const std::string & endpoint, int n) {
    std::vector<Answer> alone((size_t) n), together((size_t) n);
    const auto one = [&](int i, Answer * to) { Client c(endpoint); *to = c.chat({ msg("user", TASKS[i % 4]) }, 400); };
    for (int i = 0; i < n; ++i) one(i, &alone[(size_t) i]);
    const auto t0 = Clock::now();
    std::vector<std::thread> threads;
    for (int i = 0; i < n; ++i) threads.emplace_back(one, i, &together[(size_t) i]);
    for (auto & t : threads) t.join();
    const double wall = since(t0);
    int64_t words = 0;
    for (int i = 0; i < n; ++i) {
        const Answer & a = alone[(size_t) i], & b = together[(size_t) i];
        words += (int64_t) b.ids.size();
        std::printf("person %d: alone %.1f words/s, first %.2f s | together %.1f words/s, first %.2f s, %zu words\n", i + 1, a.rate(), a.first, b.rate(), b.first, b.ids.size());
        check(b.error.empty() && a.ids == b.ids && !a.ids.empty(), "the same answer as alone");
    }
    std::printf("PEOPLE %d total %.1f words/s over %.1f s, memory %.0f MB\n", n, words / wall, wall, server_mb());
}

static void common(const std::string & endpoint, const char * file, int n) {
    std::string text(9000, ' ');
    if (std::FILE * f = std::fopen(file, "r")) { text.resize(std::fread(&text[0], 1, text.size(), f)); std::fclose(f); }
    while (!text.empty() && (unsigned char) text.back() >= 0x80) text.pop_back();
    std::vector<Answer> together((size_t) n), alone((size_t) n);
    const auto one = [&](int i, Answer * to) { Client c(endpoint); *to = c.chat({ msg("system", text), msg("user", TASKS[i % 4]) }, 60, false); };
    std::vector<std::thread> threads;
    for (int i = 0; i < n; ++i) threads.emplace_back(one, i, &together[(size_t) i]);
    for (auto & t : threads) t.join();
    int64_t read = 0;
    for (int i = 0; i < n; ++i) {
        const Answer & a = together[(size_t) i];
        one(i, &alone[(size_t) i]);
        read += a.prompt - a.cached;
        std::printf("chat %d: prompt %lld, not read again %lld, first word %.2f s\n", i + 1, (long long) a.prompt, (long long) a.cached, a.first);
        check(a.error.empty() && !a.ids.empty() && a.ids == alone[(size_t) i].ids, "the same answer as alone");
    }
    check(read < together[0].prompt + (n - 1) * 700, "the common beginning is read once");
}

static void steady(const std::string & endpoint, double seconds) {
    Client c(endpoint);
    const auto t0 = Clock::now();
    double minute_words = 0, minute_time = 0;
    int minute = 0, chats = 0, errors = 0;
    const auto flush = [&] {
        if (minute_time > 0) std::printf("MINUTE %d %.1f words/s memory %.0f MB\n", minute + 1, minute_words / minute_time, server_mb());
        std::fflush(stdout);
        minute_words = minute_time = 0;
    };
    while (since(t0) < seconds) {
        std::vector<MpValue> talk = { msg("system", "You are a friendly gardener. This is talk number " + std::to_string(chats / 4) + ".") };
        for (int t = 0; t < 4 && since(t0) < seconds; ++t, ++chats) {
            talk.push_back(msg("user", QUESTIONS[(chats + t) % 10]));
            const Answer a = c.chat(talk, 600, true, MpValue(), 0.7);
            errors += !a.error.empty();
            if ((int) (since(t0) / 60) != minute) { flush(); minute = (int) (since(t0) / 60); }
            minute_words += (double) a.ids.size() - 1;
            minute_time += a.all - a.first;
            talk.push_back(msg("assistant", a.text));
        }
    }
    flush();
    std::printf("STEADY %d answers in %.0f s\n", chats, since(t0));
    check(errors == 0, "no answer failed");
}

static bool flag(MpValue & info, const char * key) { return info.map[key].b; }
// Waits until the engine sleeps, asking all the time as a tetnic's health page does; that must not keep it awake.
static double until_asleep(Client & c, double limit) {
    const auto t0 = Clock::now();
    while (since(t0) < limit) {
        MpValue i = c.ask("info");
        if (flag(i, "asleep") && !flag(i, "waking")) return since(t0);
        c.ask("seats"); c.ask("usage");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return -1;
}

static void sleeping(const std::string & endpoint, double idle, const char * link, const char * other) {
    Client c(endpoint);
    const auto say = [&](const char * city) { return std::vector<MpValue>{ msg("user", std::string("Tell me about the city of ") + city + " in two sentences.") }; };
    const Answer bergen = c.chat(say("Bergen"), 40, false), oslo = c.chat(say("Oslo"), 40, false);
    std::vector<MpValue> talk = say("Bergen");
    talk.push_back(msg("assistant", bergen.text));
    talk.push_back(msg("user", "And its weather?"));
    const Answer next = c.chat(talk, 40, false);
    MpValue i = c.ask("info");
    check(flag(i, "doorman") && !flag(i, "asleep") && !flag(i, "waking") && !i.map["model"].s.empty(), "awake: info says it can sleep and does not");
    const double awake_mb = server_mb();
    double s = until_asleep(c, idle + 5);
    std::printf("asleep after %.2f s of only info, seats and usage; memory %.0f MB awake, %.0f MB asleep\n", s, awake_mb, server_mb());
    check(s > idle - 0.5 && s < idle + 1, "asleep after the set time");
    MpValue j = c.ask("info");
    check(j.map["model"].s == i.map["model"].s && j.map["max_model_len"].i == i.map["max_model_len"].i && j.map["think_end"].i == i.map["think_end"].i, "asleep: info says the same about the model");
    check(c.ask("tokenize", Client::request(say("Oslo"), 1, false, MpValue(), 0)).map["count"].i == oslo.prompt && flag(j = c.ask("info"), "asleep"), "counting tokens does not wake it");

    Client watcher(endpoint);
    bool seen = false;
    double slowest = 0;
    Answer a;
    std::thread asking([&] { a = c.chat(say("Bergen"), 40, false); });
    for (const auto t0 = Clock::now(); since(t0) < 60;) {
        const auto t1 = Clock::now();
        MpValue w = watcher.ask("info");
        slowest = std::max(slowest, since(t1));
        seen |= flag(w, "waking");
        if (!flag(w, "asleep")) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    asking.join();
    std::printf("woken by a question: first word %.2f s (awake %.2f s), info said wake_s %.2f; slowest info while waking %.3f s; memory %.0f MB\n",
                a.first, bergen.first, watcher.ask("info").map["wake_s"].d, slowest, server_mb());
    check(a.ids == bergen.ids && a.error.empty(), "the question that wakes it gets the same words");
    check(seen && slowest < 0.5, "the door says 'waking' and answers all the time");
    a = c.chat(talk, 40, false);
    check(a.ids == next.ids && a.error.empty(), "a conversation from before goes on with the same words");

    until_asleep(c, idle + 5);
    Answer two[2];
    const auto ask = [&](int n) { Client own(endpoint); two[n] = own.chat(say(n ? "Oslo" : "Bergen"), 40, false); };
    std::thread first(ask, 0), second(ask, 1);
    first.join(); second.join();
    std::printf("two at the same moment while asleep: first words %.2f and %.2f s\n", two[0].first, two[1].first);
    check(two[0].ids == bergen.ids && two[1].ids == oslo.ids, "both get the same words as awake");

    // The question comes around the moment it falls asleep, from 30 ms before to 28 ms after.
    int wrong = 0, woken = 0;
    double last_wake = c.ask("info").map["wake_s"].d;
    c.chat(say("Bergen"), 1, false);
    auto ended = Clock::now();
    for (int n = 0; n < 30; ++n) {
        std::this_thread::sleep_until(ended + std::chrono::microseconds((long) (idle * 1e6) - 30000 + n * 2000));
        a = c.chat(say("Bergen"), 40, false);
        ended = Clock::now();
        wrong += a.ids != bergen.ids;
        const double w = c.ask("info").map["wake_s"].d;
        woken += w != last_wake;
        last_wake = w;
    }
    std::printf("30 questions around the moment of falling asleep: %d found it asleep, %d wrong or lost\n", woken, wrong);
    check(wrong == 0 && woken > 0 && woken < 30, "a question around that moment is never lost, and both cases happened");

    until_asleep(c, idle + 5);
    const std::string id = c.send("chat", Client::request(say("Oslo"), 40, false, MpValue(), 0));
    check(c.receive().map["type"].s == "start" && c.ask("running", mp_map({{"chat", mp_str(id)}})).map["running"].b, "a chat that waits for the waking counts as running");
    c.send("abort", mp_map({{"id", mp_str(id)}}));
    MpValue f;
    do f = c.receive(); while (f.map["type"].s != "done" && f.map["type"].s != "error");
    check(f.map["finish_reason"].s == "abort", "an abort while it wakes");
    until_asleep(c, idle + 30);
    { Client gone(endpoint); gone.send("chat", Client::request(say("Oslo"), 40, false, MpValue(), 0)); gone.receive(); }
    a = c.chat(say("Bergen"), 40, false);
    check(a.ids == bergen.ids && c.ask("seats").map["running"].i == 0, "somebody who asked and left while it wakes holds nothing up");
    until_asleep(c, idle + 5);
    f = c.ask("wake");
    check(f.map["type"].s == "result" && f.map["result"].map["asleep"].b, "wake is answered at once");
    const auto t0 = Clock::now();
    while (flag(i = c.ask("info"), "asleep") && since(t0) < 60) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    a = c.chat(say("Bergen"), 40, false);
    std::printf("after wake: first word %.2f s\n", a.first);
    check(a.ids == bergen.ids, "awake after wake");

    if (link) {
        until_asleep(c, idle + 5);
        const std::string fresh = std::string(link) + ".new";
        check(symlink(other, fresh.c_str()) == 0 && rename(fresh.c_str(), link) == 0, "another file stands in the place of the model");
        a = c.chat(say("Bergen"), 40, false);
        std::printf("  %s\n", a.error.c_str());
        check(a.error.find("engine_gone") == 0, "the first question is told so");
        a = c.chat(say("Bergen"), 40, false);
        check(a.ids == bergen.ids, "the next one is answered from the new file");
        until_asleep(c, idle + 5);
        unlink(link);
        a = c.chat(say("Bergen"), 40, false);
        std::printf("  %s\n", a.error.c_str());
        check(a.error.find("engine_gone") == 0 && c.ask("info").map["type"].s == "info", "a missing file fails the question, not the door");
        check(symlink(other, link) == 0 && c.chat(say("Bergen"), 40, false).ids == bergen.ids, "back again, it is answered");
        until_asleep(c, idle + 5);
        const std::string half = std::string(link) + ".half";
        if (std::FILE * o = std::fopen(half.c_str(), "wb")) { std::fwrite("GGUF", 1, 4, o); std::fclose(o); }
        check(rename(half.c_str(), link) == 0, "half a file stands in the place of the model");
        for (int n = 0; n < 2; ++n) {
            a = c.chat(say("Bergen"), 40, false);
            std::printf("  %s\n", a.error.c_str());
            check(a.error.find("engine_gone") == 0, "the question is told so");
        }
        check(symlink(other, fresh.c_str()) == 0 && rename(fresh.c_str(), link) == 0, "the whole file is there");
        for (int n = 0; n < 2 && a.ids != bergen.ids; ++n) a = c.chat(say("Bergen"), 40, false);
        check(a.ids == bergen.ids, "and is answered from, at the latest with the second question");
    }
    // Ten times to sleep and back: nothing may pile up.
    double small = 1e9, big = 0;
    for (int n = 0; n < 10; ++n) {
        until_asleep(c, idle + 5);
        small = std::min(small, server_mb()); big = std::max(big, server_mb());
        c.chat(say("Bergen"), 5, false);
    }
    std::printf("asleep ten times: %.0f to %.0f MB\n", small, big);
    check(big - small < 30, "memory asleep does not grow");
}

// The link turns to a model with another number of loops while doryd sleeps.
static void other_loops(const std::string & endpoint, double idle, const char * link, const char * other, int most) {
    Client c(endpoint);
    const auto ask = [&](int loops) {
        MpValue body = Client::request({ msg("user", "Count from 1 to 5.") }, 4, false, MpValue(), 0);
        if (loops) body.map["chat_template_kwargs"].map["loops"] = mp_int(loops);
        const std::string id = c.send("chat", std::move(body));
        MpValue f;
        do f = c.receive(); while (f.map["type"].s != "done" && f.map["type"].s != "error");
        return f.map["type"].s == "done" ? f.map["type"].s : f.map["code"].s + ": " + f.map["message"].s;
    };
    check(ask(0) == "done", "the first file answers");
    const std::string limit = "bad_request: loops must be a whole number 1 to " + std::to_string(most);
    for (int loops : { most, most + 1, 0 }) {
        // Each time from the first file to the other one.
        until_asleep(c, idle + 5);
        const std::string fresh = std::string(link) + ".new", was = std::string(link) + ".was";
        check(rename(link, was.c_str()) == 0 && symlink(other, fresh.c_str()) == 0 && rename(fresh.c_str(), link) == 0, "another file");
        check(ask(0).find("engine_gone") == 0, "the first question is told so");
        const std::string got = ask(loops);
        std::printf("  loops %d: %s\n", loops, got.c_str());
        check(got == (loops > most ? limit : "done"), "the next one is judged by the new file");
        check(ask(most + 1) == limit, "and the ones after it");
        until_asleep(c, idle + 5);
        check(rename(was.c_str(), link) == 0 && ask(0).find("engine_gone") == 0 && ask(0) == "done", "back to the first file");
    }
}

static void memory(const std::string & endpoint, const char * file, double idle, int tokens, int n_people, const Machine & before) {
    Client c(endpoint);
    const auto show_now = [&](const char * when) {
        const Machine m = machine_mb();
        const double w = m.wired - before.wired, a = m.anonymous - before.anonymous, z = m.compressed - before.compressed;
        std::printf("MEMORY %-28s wired %+6.0f, anonymous %+6.0f, compressor %+5.0f, together %5.0f MB | the process says %.0f MB\n", when, w, a, z, w + a + z, server_mb());
    };
    std::printf("before: wired %.0f, anonymous %.0f, compressor %.0f MB\n", before.wired, before.anonymous, before.compressed);
    show_now("ready");
    const auto one = [&](int i, int words) { Client own(endpoint); const Answer a = own.chat({ msg("user", TASKS[i % 4]) }, words); if (!a.error.empty()) std::printf("  %s\n", a.error.c_str()); };
    one(0, 60);
    show_now("one short chat");
    std::string text;
    if (std::FILE * f = std::fopen(file, "r")) { char b[65536]; for (size_t k; (k = std::fread(b, 1, sizeof b, f)) > 0;) text.append(b, k); std::fclose(f); }
    const auto prompt = [&](size_t n) { while (n < text.size() && ((unsigned char) text[n] & 0xC0) == 0x80) ++n; return std::vector<MpValue>{ msg("user", text.substr(0, n)) }; };
    size_t lo = 0, hi = text.size();
    while (lo + 64 < hi) { const size_t mid = (lo + hi) / 2; (c.ask("tokenize", mp_map({{"messages", mp_array(prompt(mid))}, {"count_only", mp_bool(true)}})).map["count"].i <= tokens ? lo : hi) = mid; }
    const Answer a = c.chat(prompt(lo), 60);
    show("long", a);
    check(a.error.empty() && a.prompt > tokens - 100, "the long prompt");
    show_now("and the long one");
    std::vector<std::thread> threads;
    for (int i = 0; i < n_people; ++i) threads.emplace_back(one, i, 1200);
    std::this_thread::sleep_for(std::chrono::seconds(6));
    show_now("people, while they talk");
    for (auto & t : threads) t.join();
    show_now("and after");
    check(until_asleep(c, idle + 5) > 0, "asleep");
    for (int k = 0; k < 6; ++k) {
        show_now("asleep");
        std::this_thread::sleep_for(std::chrono::seconds(k < 2 ? 1 : 10));
    }
    one(0, 60);
    show_now("awake again, one short chat");
}

static void end_in_sleep(const std::string & endpoint, double idle, bool waking) {
    Client c(endpoint);
    check(until_asleep(c, idle + 5) > 0, "asleep");
    if (waking) { c.send("chat", Client::request({ msg("user", "Hello") }, 40, false, MpValue(), 0)); c.receive(); }
    const auto t0 = Clock::now();
    kill(g_server, SIGTERM);
    MpValue f;
    if (waking) f = c.receive();
    int status = 0;
    waitpid(g_server, &status, 0);
    std::printf("stopped after %.2f s, exit %d signal %d\n", since(t0), WEXITSTATUS(status), WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    check(status == 0 && since(t0) < 2 && (!waking || f.map["code"].s == "engine_gone"), waking ? "a clean end while it wakes, the chat is told" : "a clean end while it sleeps");
}

// Loopback opens and answers; every other address of this machine, wildcards and names are refused with a sentence.
static void doors(std::vector<char *> args) {
    std::vector<std::string> open = { "127.0.0.1", "[::1]" }, closed = { "0.0.0.0", "*", "[::]", "localhost", "example.org", "127.0.0.1.example.org", "192.0.2.1", "[::ffff:127.0.0.1]" };
#ifdef __linux__
    open.push_back("127.1.2.3");
#endif
    ifaddrs * all = nullptr;
    getifaddrs(&all);
    for (ifaddrs * i = all; i; i = i->ifa_next) {
        char text[INET6_ADDRSTRLEN] = "";
        if (!i->ifa_addr || (i->ifa_flags & IFF_LOOPBACK)) continue;
        if (i->ifa_addr->sa_family == AF_INET) closed.push_back(inet_ntop(AF_INET, &((sockaddr_in *) i->ifa_addr)->sin_addr, text, sizeof text));
        if (i->ifa_addr->sa_family == AF_INET6) closed.push_back(std::string("[") + inet_ntop(AF_INET6, &((sockaddr_in6 *) i->ifa_addr)->sin6_addr, text, sizeof text) + "]");
    }
    freeifaddrs(all);
    int port = 18300;
    const auto start = [&](const std::string & host, int * said) {
        std::string endpoint = "tcp://" + host + ":" + std::to_string(++port), option = "--endpoint";
        std::vector<char *> v = args;
        v.push_back(&option[0]); v.push_back(&endpoint[0]); v.push_back(nullptr);
        int p[2];
        if (pipe(p) != 0) std::exit(2);
        if ((g_server = fork()) == 0) { dup2(p[1], 2); close(p[0]); close(p[1]); execv(v[0], v.data()); _exit(127); }
        close(p[1]);
        *said = p[0];
        return endpoint;
    };
    for (const std::string & host : open) {
        int said, status = 0;
        const std::string endpoint = start(host, &said);
        std::string type;
        { Client c(endpoint); int wait = 60000; zmq_setsockopt(c.sock, ZMQ_RCVTIMEO, &wait, sizeof wait); type = c.ask("info").map["type"].s; }
        check(type == "info", "opens and answers: " + host);
        kill(g_server, SIGTERM);
        close(said);
        waitpid(g_server, &status, 0);
    }
    for (const std::string & host : closed) {
        int said, status = 0;
        start(host, &said);
        std::string text;
        char b[512];
        const auto t0 = Clock::now();
        std::thread late([&] { while (since(t0) < 5 && !status) std::this_thread::sleep_for(std::chrono::milliseconds(10)); if (!status) kill(g_server, SIGKILL); });
        for (ssize_t n; (n = read(said, b, sizeof b)) > 0;) text.append(b, (size_t) n);
        waitpid(g_server, &status, 0);
        late.join();
        close(said);
        check(WIFEXITED(status) && WEXITSTATUS(status) == 1 && text.find("loopback") != std::string::npos, "refused: " + host + " | " + line(text, 200));
    }
}

int main(int argc, char ** argv) {
    int split = 1;
    while (split < argc && std::strcmp(argv[split], "--")) ++split;
    if (split < 2 || split + 1 >= argc) return 2;
    std::string endpoint;
    for (int i = split; i + 1 < argc; ++i) if (!std::strcmp(argv[i], "--endpoint")) endpoint = argv[i + 1];
    bool reuse = true;
    for (int i = split; i + 1 < argc; ++i) if (!std::strcmp(argv[i], "--reuse")) reuse = !std::strcmp(argv[i + 1], "on");
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (!std::strcmp(argv[1], "doors")) {
        doors(std::vector<char *>(argv + split + 1, argv + argc));
        std::printf(g_failed ? "FAILED %d\n" : "PASSED\n", g_failed);
        return g_failed ? 1 : 0;
    }
    const Machine before = !std::strcmp(argv[1], "memory") ? machine_mb() : Machine();
    const auto t0 = Clock::now();
    if ((g_server = fork()) == 0) { execv(argv[split + 1], argv + split + 1); _exit(127); }
    std::signal(SIGTERM, [](int) { kill(g_server, SIGTERM); _exit(143); });
    { Client c(endpoint); const bool up = c.ask("info").map["type"].s == "info"; std::printf("ready after %.2f s, memory %.0f MB\n", since(t0), server_mb()); check(up && waitpid(g_server, nullptr, WNOHANG) == 0, "the door is ours and answers"); if (g_failed) return 1; }
    const std::string test = argv[1];
    const char * a = split > 2 ? argv[2] : "0", * b = split > 3 ? argv[3] : "0";
    if (test == "basics") basics(endpoint, a);
    if (test == "long") long_prompt(endpoint, a, std::atoi(b));
    if (test == "odd") odd(endpoint);
    if (test == "turns") turns(endpoint, std::atoi(a), reuse);
    if (test == "goes-on") goes_on(endpoint, reuse);
    if (test == "people") people(endpoint, std::atoi(a));
    if (test == "common") common(endpoint, a, std::atoi(b));
    if (test == "steady") steady(endpoint, std::atof(a));
    if (test == "sleep") sleeping(endpoint, std::atof(a), split > 4 ? b : nullptr, split > 4 ? argv[4] : nullptr);
    if (test == "other-loops" && split > 5) other_loops(endpoint, std::atof(a), b, argv[4], std::atoi(argv[5]));
    if (test == "memory") memory(endpoint, a, std::atof(b), split > 4 ? std::atoi(argv[4]) : 8000, split > 5 ? std::atoi(argv[5]) : 4, before);
    if (test == "end-asleep" || test == "end-waking") {
        end_in_sleep(endpoint, std::atof(a), test == "end-waking");
        std::printf(g_failed ? "FAILED %d\n" : "PASSED\n", g_failed);
        return g_failed ? 1 : 0;
    }

    if (g_failed && waitpid(g_server, nullptr, WNOHANG) != 0) { std::printf("FAILED %d, doryd is gone\n", g_failed); return 1; }
    if (test == "broken") {
        broken(endpoint);
        kill(g_server, SIGTERM);
        std::printf(g_failed ? "FAILED %d\n" : "PASSED\n", g_failed);
        return g_failed ? 1 : 0;
    }

    // The end comes while somebody is still being answered.
    Client last(endpoint);
    last.send("chat", Client::request({ msg("user", "Write a very long story about the sea.") }, 4000, false, MpValue(), 0));
    while (last.receive().map["type"].s != "delta") {}
    const auto t1 = Clock::now();
    kill(g_server, SIGTERM);
    MpValue f;
    do f = last.receive(); while (f.map["type"].s == "delta");
    int status = 0;
    waitpid(g_server, &status, 0);
    std::printf("stopped after %.2f s, exit %d signal %d\n", since(t1), WEXITSTATUS(status), WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    check(status == 0 && f.map["code"].s == "engine_gone" && since(t1) < 2, "a clean end within 2 s, and the open chat is told");
    std::printf(g_failed ? "FAILED %d\n" : "PASSED\n", g_failed);
    return g_failed ? 1 : 0;
}
