# The small engine: Dory and LFM on a Mac or on Linux

Our own C++ engine for two small models, and a small service called `doryd` that connects them to a tetnic. No Python, no NVIDIA card. On a Mac it uses Apple's graphics chip (Metal), on Linux the processor.

**State: early.** It passes our tests on an M4 iMac and on Intel processors. It has worked behind the published tetnic 1.0 on Linux. On a Mac it hasn't been tried together with a tetnic yet.

| | LFM3 1.7B | Dory 2.0 4B (NVIDIA) |
|---|---|---|
| Good for | quick help on almost any computer | harder questions, if you have some patience |
| Writing on an iMac M4, 16 GB | 75 tokens/s | 15 tokens/s |
| Memory of the whole Mac, one short conversation | 1.8 GB | 4.2 GB |
| Model file | 1.1 GB | 2.7 GB |

**On an old processor take LFM.** Behind a tetnic on a Xeon E5-2689, Dory needed 3 to 6 minutes before a new conversation began.

## Build

You need CMake, a C++17 compiler and ZeroMQ.

```bash
# Ubuntu, Debian
sudo apt install cmake g++ libzmq5
# Mac, with Homebrew
brew install cmake zeromq
```

Then, in this folder:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Get a model

Please read the licence of each model on its page first.

```bash
mkdir -p models
# LFM3 1.7B, by Liquid AI
curl -L -o models/LFM3-1.7B-Q4_K_M.gguf https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q4_K_M.gguf
# Dory 2.0 4B, by NVIDIA, converted by niruai
curl -L -o models/Dory2.0-4B-Q4_K_M.gguf https://huggingface.co/niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf
```

## Start it

```bash
../../start/small-engine.sh lfm models
```

Or `dory` instead of `lfm`. If your tetnic runs on the same computer, you don't have to enter anything: tetnic 1.0 for Linux looks for an engine at `127.0.0.1:8113` and finds the model by itself. If Jag from the tetnic's own setup already runs there, stop him first; only one engine can use that door.

The door listens on this computer only and has no key. Nobody else on your network can reach it.

## Good to know

- **It sleeps** after 15 minutes without a question, gives its memory back, and wakes with the next question.
- **Several people** take turns, word by word. They share the speed of one.
- **It takes at most a third of the computer's memory.** On a Mac with 16 GB that's one conversation with Dory or four with LFM.
- **Settings** are listed at the top of `start/small-engine.sh`.

## Test it

```bash
build/unit_test models/LFM3-1.7B-Q4_K_M.gguf
build/door_test people 2 -- build/doryd-lfm --gguf models/LFM3-1.7B-Q4_K_M.gguf --endpoint ipc:///tmp/small-test.ipc
```

Both end with `PASSED`.

## What's inside

| Folder | What |
|---|---|
| `dory/`, `jag/` | the two models, each behind the same small interface (`td_api.h`). Jag is what we call LFM3 in a tetnic |
| `dory/ggml/` | the open library [ggml](https://github.com/ggml-org/ggml), from a [fork](https://github.com/shan18/llama.cpp) that knows Dory, with changes of ours for Metal |
| `doryd/` | the service: conversations, tools, sleeping, and the door to the tetnic |
| `tests/` | the tests from above |

**Thanks to** the authors of ggml and llama.cpp, whose work does the sums and was our yardstick, to shan18 for Dory in ggml, and to NVIDIA and Liquid AI for the models. ggml is under the MIT licence, see `dory/ggml/LICENSE`. The way both models are computed (`dory/td_api.cpp`, `jag/td_api.cpp`) follows that fork of llama.cpp, which is under the same MIT licence. The rest is our own code, under Apache 2.0 like this repository.

What comes next, with pages, shared beginnings and one step for everybody: [engineering plan](../../plans/dory-and-lfm/ENGINEERING-PLAN.md).
