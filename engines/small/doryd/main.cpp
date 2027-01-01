// doryd: the Dory engine process. One model instance, one IPC door
// (ZMQ ROUTER on ipc:// or tcp://127.0.0.1), no HTTP port. Chat
// requests are accepted on the door and answered by a single-td_work
// scheduler that steps every live sequence round-robin.
#include "engine.h"
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {
volatile std::sig_atomic_t g_stop = 0;
void on_stop(int) { g_stop = 1; }
} // namespace

int main(int argc, char ** argv) {
    doryd::EngineConfig cfg;
    const char * endpoint = "ipc:///tmp/doryd.ipc";
    const auto usage = [] {
        std::fprintf(stderr, "usage: doryd --gguf <file> [--endpoint ipc:///tmp/doryd.ipc | tcp://127.0.0.1:<port>]\n"
                             "             [--model-name <name>] [--backend auto|cpu|metal] [--threads N] [--ctx N] [--snapshot-block N] [--max-sessions N, default 4, fewer where memory is short] [--reuse on|off]\n"
                             "             [--idle-minutes N, asleep after so long without a question, default 15, 0 = never]\n");
        return 2;
    };
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const char * value = argv[i + 1];
        const int number = std::atoi(value);
        const bool positive = number > 0;
        if (key == "--gguf") cfg.gguf = value;
        else if (key == "--endpoint") endpoint = value;
        else if (key == "--model-name") cfg.model_name = value;
        else if (key == "--backend" && !std::strcmp(value, "auto")) cfg.backend = TD_BACKEND_AUTO;
        else if (key == "--backend" && !std::strcmp(value, "cpu")) cfg.backend = TD_BACKEND_CPU;
        else if (key == "--backend" && !std::strcmp(value, "metal")) cfg.backend = TD_BACKEND_METAL;
        else if (key == "--reuse" && (!std::strcmp(value, "on") || !std::strcmp(value, "off"))) cfg.reuse = value[1] == 'n';
        else if (key == "--idle-minutes" && *value >= '0' && *value <= '9') cfg.idle_s = std::atof(value) * 60;
        else if (key == "--threads" && positive) cfg.threads = number;
        else if (key == "--ctx" && positive) cfg.max_ctx = number;
        else if (key == "--snapshot-block" && positive) cfg.snapshot_block = number;
        else if (key == "--max-sessions" && positive) cfg.max_sessions = number;
        else { std::fprintf(stderr, "bad argument: %s %s\n", argv[i], value); return usage(); }
    }
    if (!cfg.gguf || argc % 2 == 0) return usage();

    std::signal(SIGINT, on_stop);
    std::signal(SIGTERM, on_stop);

    doryd::Door door;
    doryd::Engine engine;
    std::string error;
    // Bound before the model is loaded: a client that asks early gets its
    // answer as soon as the engine is ready.
    const bool ready = door.bind(endpoint, &error) && engine.open(cfg, &door, &g_stop, &error);
    if (ready) std::fprintf(stderr, "doryd listening on %s, model %s\n", endpoint, cfg.gguf);
    else std::fprintf(stderr, "doryd: %s\n", error.c_str());

    while (ready && !g_stop) {
        engine.answer_door();
        engine.run_round();
    }
    const bool closed = engine.close();
    door.shutdown();
    if (ready) std::fprintf(stderr, "doryd stopped\n");
    if (!closed) std::_Exit(0);  // stopped while the weights were still being read
    return ready ? 0 : 1;
}
