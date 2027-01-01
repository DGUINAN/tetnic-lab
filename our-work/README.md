# Our own work in this lab

The two engines here were made by others, and the credit for them is theirs. Our part is the joining: bringing their work together with each other and with our tetnics. In some places that's new code, in others only convenience and good settings. One short page for each piece: what it is, how we approached it, how to run it, and how it becomes part of our own engine.

| Piece | What you get | State |
|---|---|---|
| [1. Each half of the processor reads its own memory](1-two-memories.md) | 44 % faster on a Xeon from 2014, same text | in this repository; has been in daily use here |
| [2. An engine an agent can work with](2-ready-for-agents.md) | tool calls that arrive, long conversations, thinking kept apart from the answer | in this repository; in daily use here |
| [3. Veltra inside our engine](3-veltra-in-tetnic-vllm.md) | paged conversations, shared beginnings, several people at once | works in tests; the newest part isn't in this repository yet |
| [4. The helper at every temperature](4-helper-at-every-temperature.md) | the helper model also speeds up lively answers | works in tests; not in this repository yet |
| [5. One fused service](5-fused-service.md) | qwen4_fast and Veltra as one program, for processor and graphics card | designed, not built yet |
| [6. Dory and LFM on a Mac and on Linux](6-small-models-on-mac-and-linux.md) | two small models in our own engine, on Apple's graphics chip or a plain processor | early, in this repository: [engines/small](../engines/small/README.md) |

Ready-made start scripts for both engines are in [start](../start), and the full designs in [plans](../plans/README.md).

## Where this leads: a first-class endpoint

Today these engines stand **behind** a tetnic, as a proxy. That works well, but the tetnic only sees questions and answers. In a first-class endpoint the engine works **inside** our own engine, [tetnic-vllm](https://github.com/DGUINAN/tetnic-vllm), and gets the same treatment as every model there:

| | As a proxy, today | First-class endpoint |
|---|---|---|
| Conversation memory (KV) | each engine in its own way, one conversation at a time | in pages that many conversations share out between them |
| Known beginnings | only within the engine's own memory | found by their content, and shared; the computer's memory as a second store |
| Many people | wait in line | computed together in one step |
| Connection | over the network, with a key | directly, without a network |

The way there is the same for every piece: **one core keeps the books, and the kernels do the sums.** Our C++ core manages pages, known beginnings and saved states. The kernels, ours and those built on the work of others, sit behind one small interface and compute one step for everybody.

Two rules hold for all of it. No expert of a model is ever left out to gain speed. And we only write down numbers that we measured ourselves.
