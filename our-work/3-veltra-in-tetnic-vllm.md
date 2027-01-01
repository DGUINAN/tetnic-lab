# 3. Veltra inside our engine

**In one sentence:** our engine keeps the books, Veltra does the sums, and so a model on a plain processor gets pages, shared beginnings and several people at once.

## What it is

Veltra computes quickly on a processor, but it holds one conversation. [tetnic-vllm](https://github.com/DGUINAN/tetnic-vllm) can look after many conversations. We joined them: `engine/vt_api.h` and `vt_api.cpp` are the interface, `python/vllm_veltra` is the connection to our engine.

## Our approach

- **Our engine owns the numbers of the pages, Veltra owns their content.** A page contains everything that belongs to its words: keys, values and the index for sparse attention.
- **One call per step** (`vt_step`): words, positions and page tables of all people go in, the scores for the next words come out.
- **The part that can't be cut into pages** is the running state of the recurrent layers. It's saved at the end of each page. A known beginning therefore needs both: the pages and the state. If the state is gone, it's computed again from the stored words.
- **Veltra's kernels stayed as they were.** They just read through page tables.

## What we measured

- With and without pages: **bit for bit the same** scores, with the real model, up to 3,000 tokens.
- With a shared beginning of 2,560 tokens: the next 8 steps bit for bit the same.
- Four texts of up to 6,000 tokens at once: each answer the same as alone.
- A beginning that is already known starts after 4.5 to 7.8 seconds. Reading goes at 115 tokens per second, so 6,000 new tokens would take about 50 seconds.

| People at once, one Xeon processor, different questions | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Tokens per second, all together | 16 | 22 | 28 | 34 |

**This table needs a newer part, the shared step for all people. It isn't in this repository yet.** The version here computes the people of one step one after the other.

## How to run it

**Not for production yet.** We've run it through the engine's own interface, not as a server for days on end. If you'd like to try it:

```bash
cd engines/veltra
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target veltra_vt
```

Then, in a Python environment with tetnic-vllm built for processors:

```bash
pip install ./python
export VELTRA_VT_LIB=$PWD/build/libveltra_vt.so
python -m vllm_veltra.mkmodel models/qwen4-35b-a3b.vlt models/qwen4-vllm --tokenizer hf/qwen4-35b-a3b
VELTRA_THREADS=18 python tests/real_vllm_ttft.py models/qwen4-vllm 16384 1024
```

The last line asks a question, reads a long text and reads it once more from memory. Two things to know:

- On processors with two memory areas set `VLLM_CPU_MEMORY_NODES=0,1`. Without it all of our engine's memory landed in one area, and the speed fell from 16 to 10.5 tokens per second.
- The helper model doesn't work in here yet.

For daily use today: Veltra's server behind a tetnic, [page 2](2-ready-for-agents.md).

## On the way to a first-class endpoint

This piece **is** the way. What's left, in this order:

1. one interface for all our kernels, so that this runner becomes an ordinary part of tetnic-vllm,
2. the shared step for all people, tested as strictly as the pages,
3. reading the ordinary GGUF file instead of a converted one,
4. the helper model inside the engine,
5. a trial with one of our own agents, and then it's an endpoint like any other.
