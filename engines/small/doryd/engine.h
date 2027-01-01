// The doryd engine process: owns one td_ engine (Dory or Jag) and a tokenizer,
// answers the tetnic's IPC door, renders the chat template, and runs the open
// chats in turns: one td_work at a time, every chat one step per round.
//
// Conversations are kept after their answer. The next turn of the same
// conversation, or a new chat with the same beginning, reads only what is new.
//
// When nobody has asked for a while the engine goes to sleep: the weights and
// the kept conversations are freed, the door and the tokenizer stay. Only a
// chat or `wake` wakes it. It loads on a thread of its own, so the door
// answers meanwhile and the chats that came wait in line.
#pragma once
#include "door.h"
#include "gguf_meta.h"
#include "td_api.h"
#include "template.h"
#include "tokenizer.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <deque>
#include <memory>
#include <string>
#include <sys/types.h>
#include <thread>
#include <vector>

namespace doryd {

struct EngineConfig {
    const char * gguf = nullptr;
    std::string model_name;     // what `info` reports; default: the file's general.name
    td_backend backend = TD_BACKEND_AUTO;
    int threads = 4;
    int max_ctx = 12288;
    int snapshot_block = 128;
    int max_sessions = 4;       // at most so many chats at once, and conversations kept; fewer where memory is short
    double idle_s = 900;        // asleep after so long without a question; 0 = never
    bool reuse = true;          // go on from kept conversations; off = read every prompt from the start
};

// Of the machine's memory the engine takes at most one part in this many.
constexpr int kMemoryShare = 3;
// Beside weights and conversations: graphs, saved states, tokenizer (measured with Dory on Metal: 0.6 GB with one).
constexpr int64_t kWorkSpace = 1ll << 30;

// Conversations of `state` bytes that fit into the engine's share of `machine` bytes, 1 to `limit`.
inline int sessions_that_fit(int64_t machine, int64_t weights, int64_t state, int limit) {
    const int64_t fit = (machine / kMemoryShare - weights - kWorkSpace) / std::max<int64_t>(state, 1);
    return (int) std::max<int64_t>(1, std::min<int64_t>(fit, limit));
}

using Client = std::vector<std::string>;  // the ROUTER identity frames of one connection

class Engine {
public:
    // `stop` turns true when the process is to end.
    bool open(const EngineConfig & cfg, Door * door, const volatile std::sig_atomic_t * stop, std::string * error);
    // Waits for the next request and answers all that are there. A chat joins the line.
    void answer_door() { answer_door(wait_ms()); }
    // One prompt pass or one word for every running chat; falls asleep and wakes up.
    void run_round();
    // Ends the open chats with an error frame and frees the model. False if a
    // load is still under way: it can not be stopped, only the process can end.
    bool close();

private:
    struct Chat;
    struct Slot;     // one kept conversation: a td_seq and the tokens it holds
    using ChatPtr = std::shared_ptr<Chat>;
    enum class State { asleep, waking, awake };

    EngineConfig cfg_;
    Door * door_ = nullptr;
    const volatile std::sig_atomic_t * stop_ = nullptr;
    td_engine * engine_ = nullptr;
    td_info info_{};                    // all zero while the file is another than the one last awake
    bool known_ = true;                 // false: the file in the model's place could not be read; asleep until it can
    Tokenizer tok_;
    int think_open_ = -1, think_close_ = -1;
    double default_temperature_ = 1.0, default_repetition_ = 1.0;
    int64_t default_top_k_ = -1;
    int sessions_ = 0;          // chats at once, and conversations kept; more wait in line
    int keep_snapshots_ = 0;
    uint64_t clock_ = 0;

    State state_ = State::asleep;
    std::thread loader_;
    td_info loaded_info_{};             // the loader's, as load_error_: read after the join
    std::atomic<bool> loaded_{false};   // the loader is done, well or not
    std::string load_error_;
    double wake_s_ = 0;                 // how long the last load took
    std::chrono::steady_clock::time_point last_, load_began_;
    struct FileMark { dev_t dev; ino_t ino; off_t size; time_t time; } file_{};

    bool read_meta(std::string * error);
    static bool mark(const char * path, FileMark * m);
    void wake();
    void fit_sessions();
    bool settle(std::string * error);
    void sleep();

    std::vector<std::shared_ptr<Slot>> slots_;
    std::deque<ChatPtr> live_;  // running chats first, waiting ones behind them

    int wait_ms() const;
    void answer_door(int wait);
    void dispatch(const MpValue & req, const Client & client);
    std::vector<int> prompt_ids(const MpValue & req) const;
    void start_chat(const MpValue & req, const Client & client);
    bool read_by_another(const ChatPtr & c) const;
    bool give_slot(const ChatPtr & c);
    void step_prompt(const ChatPtr & c, bool alone);
    void step_word(const ChatPtr & c);
    void emit(const ChatPtr & c, bool last);
    bool work(const ChatPtr & c, const int32_t * tokens, int n, bool want);
    void finish(const ChatPtr & c, const char * reason);
    void fail(const ChatPtr & c, const std::string & message, const char * code);
    void send(const ChatPtr & c, const MpValue & frame);
};

} // namespace doryd
