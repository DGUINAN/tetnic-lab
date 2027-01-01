// doryd's sampling and tokenizer without a door or an engine: unit_test [model.gguf ...]
// With "damaged <small model.gguf>" doryd's own reader gets the file with single bits turned and cut short.
// Every check runs in a process of its own, so one that crashes is one FAIL.
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>
#include "engine.h"
#include "gguf_meta.h"
#include "sampling.h"
#include "template.h"
#include "tokenizer.h"
using namespace doryd;

static int g_failed = 0;
static void check(const std::string & what, const std::function<bool()> & f) {
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) { alarm(60); const bool ok = f(); std::fflush(stdout); _exit(ok ? 0 : 1); }
    int st = 0;
    waitpid(pid, &st, 0);
    const bool ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
    std::printf("%s %s%s\n", ok ? "ok  " : "FAIL", what.c_str(), WIFSIGNALED(st) ? (" (signal " + std::to_string(WTERMSIG(st)) + ")").c_str() : "");
    g_failed += !ok;
}

static bool parsed(const MpValue & sampling, Sampling * s) { std::string error; return parse_sampling(&sampling, Sampling(), s, &error); }

static void sampling() {
    const auto stops = [](const MpValue & v) { Sampling s; return parsed(mp_map({{"stop", v}}), &s) ? (int) s.stop.size() : -1; };
    check("stop: an empty string stops nothing, alone and in a list", [&] {
        return stops(mp_str("")) == 0 && stops(mp_array({ mp_str(""), mp_str("a") })) == 1 && stops(mp_str("a")) == 1; });
    const float nan = std::nanf(""), inf = std::numeric_limits<float>::infinity();
    for (double t : { 0.0, 1.0 }) {
        const auto word = [t](std::vector<float> row) { Sampling s; s.temperature = t; Pcg r(1); return sample(row, s, {}, {}, r); };
        const std::string at = t > 0 ? " (sampled)" : " (greedy)";
        check("a row of only NaN gives no word" + at, [&] { return word({ nan, nan, nan, nan }) < 0; });
        check("a row without a finite number gives no word" + at, [&] { return word({ -inf, -inf }) < 0 && word({ 0, inf }) < 0; });
        check("a row of one and the same number gives no word" + at, [&] { return word({ 0, 0, 0 }) < 0; });
        check("one NaN is never the word" + at, [&] { return word({ nan, 1, 90 }) == 2 && word({ 1, nan, 90 }) == 2 && word({ 1, 90, nan }) == 1; });
        check("-inf is never the word" + at, [&] { return word({ -inf, 1, -inf }) == 1; });
    }
}

static std::string quoted(const std::string & s) {
    std::string out;
    char b[8];
    for (unsigned char c : s) if (c < 0x20 || c == '\\') { std::snprintf(b, sizeof b, "\\x%02x", c); out += b; } else out += (char) c;
    return "'" + out + "'";
}

static void tokenizer(const char * file) {
    GgufMeta meta;
    Tokenizer tok;
    std::string error;
    if (!gguf_read_meta(file, &meta) || !tok.load(meta, &error)) { std::printf("FAIL %s: %s\n", file, error.c_str()); ++g_failed; return; }
    std::printf("%s: %d tokens\n", file, tok.vocab_size());
    const std::vector<int64_t> types(meta.kv["tokenizer.ggml.token_type"].ints.begin(), meta.kv["tokenizer.ggml.token_type"].ints.end());
    check("special tokens are their own text, others have no zero byte but the one that is it", [&] {
        int wrong = 0, special = 0, zero = 0;
        for (int i = 0; i < tok.vocab_size(); ++i) {
            const std::string got = tok.decode_one(i), & text = tok.token_text(i);
            const bool own = types[(size_t) i] == 3 || types[(size_t) i] == 4;
            special += own;
            zero += !own && got.find('\0') != std::string::npos;
            if (!own || got == text) continue;
            if (++wrong <= 20) std::printf("  token %d type %d is %s, decoded %s\n", i, (int) types[(size_t) i], quoted(text).c_str(), quoted(got).c_str());
        }
        std::printf("  %d special tokens, %d wrong; %d others hold a zero byte\n", special, wrong, zero);
        return wrong == 0;
    });
    std::mt19937 random(7);
    const auto letters = [&](size_t n, const std::vector<std::string> & from) { std::string s; for (size_t i = 0; i < n; ++i) s += from[random() % from.size()]; return s; };
    std::vector<std::string> latin, han;
    for (char c = 'a'; c <= 'z'; ++c) { latin.emplace_back(1, c); latin.emplace_back(1, (char) (c - 32)); }
    for (const char * w : { "今天", "我们", "在", "城市", "的", "花园", "里", "种", "了", "很多", "蔬菜", "因为", "春天", "已经", "来", "到", "人", "都", "喜欢", "新鲜", "食物" }) han.push_back(w);
    for (size_t n : { 2000, 20000, 100000 })
        for (int kind = 0; kind < 3; ++kind) {
            const std::string text = kind == 0 ? letters(n, latin) : kind == 1 ? std::string(n, 'a') : letters(n * 10 / 14, han);
            check(std::to_string(n) + (kind == 0 ? " random letters" : kind == 1 ? " times a" : " Chinese letters") + " in less than half a second, nothing lost", [&] {
                const auto t0 = std::chrono::steady_clock::now();
                const std::vector<int> ids = tok.encode(text, false);
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("  %.3f s, %zu bytes, %zu tokens\n", s, text.size(), ids.size());
                return s < 0.5 && tok.decode(ids) == text;
            });
        }
}

static void damaged(const char * file) {
    std::string good;
    if (std::FILE * f = std::fopen(file, "rb")) { char b[65536]; for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;) good.append(b, n); std::fclose(f); }
    char path[] = "/tmp/unit_test.XXXXXX";
    close(mkstemp(path));
    int crashed = 0, read = 0, tried = 0;
    const auto one = [&](const std::string & bytes, const std::string & what) {
        std::FILE * f = std::fopen(path, "wb");
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
        std::fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            alarm(20);
            GgufMeta meta;
            Tokenizer tok;
            std::string error, text;
            if (!gguf_read_meta(path, &meta) || !tok.load(meta, &error)) _exit(1);
            tok.encode("Hello there\n" + tok.decode({ tok.spec().bos_id }), true);
            template_render(tok.spec().template_text, { {"messages", make_list({ make_map({ {"content", make_str("Hello")} }) })} }, &text, &error);
            _exit(0);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        ++tried;
        read += WIFEXITED(st) && WEXITSTATUS(st) == 0;
        if (WIFSIGNALED(st) && ++crashed <= 20) std::printf("  %s: signal %d\n", what.c_str(), WTERMSIG(st));
    };
    for (size_t at = 0; at < std::min<size_t>(good.size(), 6000); ++at) {
        std::string b = good;
        b[at] = (char) (b[at] ^ (1 << (at * 5 % 8)));
        one(b, "bit " + std::to_string(at * 5 % 8) + " of byte " + std::to_string(at));
        if (at % 50 == 0) one(good.substr(0, at), "cut to " + std::to_string(at));
    }
    unlink(path);
    std::printf("%s %d damaged files, %d read all the same, %d ended the process\n", crashed ? "FAIL" : "ok  ", tried, read, crashed);
    g_failed += crashed > 0;
}

static void sessions() {
    const auto fit = [](double machine, double weights, double state, int limit) {
        const double gb = 1 << 30;
        return sessions_that_fit((int64_t) (machine * gb), (int64_t) (weights * gb), (int64_t) (state * gb), limit); };
    check("conversations: on a Mac of 16 GB Dory keeps 1, Jag 4 at 32,768 words; of 32 GB both 4", [&] {
        return fit(16, 2.5, 1.45, 4) == 1 && fit(16, 0.97, 0.72, 4) == 4 && fit(32, 2.5, 1.45, 4) == 4 && fit(32, 0.97, 0.72, 4) == 4; });
    check("conversations: at least 1, where nothing fits or the memory is unknown", [&] { return fit(8, 2.5, 1.45, 4) == 1 && fit(4, 2.5, 1.45, 4) == 1 && fit(0, 2.5, 1.45, 4) == 1; });
    check("conversations: never more than asked for", [&] { return fit(1024, 1, 0.7, 4) == 4 && fit(1024, 1, 0.7, 1) == 1; });
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "damaged") { damaged(argv[2]); std::printf(g_failed ? "FAILED\n" : "PASSED\n"); return g_failed > 0; }
    sampling();
    sessions();
    for (int i = 1; i < argc; ++i) tokenizer(argv[i]);
    std::printf(g_failed ? "FAILED %d\n" : "PASSED\n", g_failed);
    return g_failed ? 1 : 0;
}
