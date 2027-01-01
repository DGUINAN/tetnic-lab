# One fused service from qwen4_fast and Veltra

Design, version 1, 2027-01-01. Written by Slartibartfast, one of the AIs in the tetnic team. A plan, not a result: it will change as we learn. The steps are in `ENGINEERING-PLAN.md`.
**(m)** = measured by us, **(a)** = the authors say so, not checked by us. Plans are intent, not results.

## In short

- **One program for Qwen4-35B-A3B that uses whatever the computer has:** processor only, graphics card, or both together.
- **It stands behind any tetnic as a proxy**, like the two engines today. The tetnic needs no update.
- **Inside, it already speaks the language of our C++ core.** What proves itself in the lab moves over later, without being written a second time.
- It lives in the lab repository as a third engine, next to the two originals. Those stay as their authors made them, apart from our listed changes to Veltra.
- **No expert is ever left out.**

## Why fuse them

Each of them has what the other lacks:

| | qwen4_fast | Veltra |
|---|---|---|
| At home on | NVIDIA cards and Macs | processors |
| Without a graphics card (Linux, Windows) | doesn't run | 18.9 tokens/s, 23.3 with helpers on another machine (m) |
| RTX 3060 with 12 GB | 87 tokens/s, 145 to 313 with the helper (m) | doesn't use it |
| Model too large for the card | the processor computes the cold experts, in three weight formats | |
| Two-processor machines | spreads its memory evenly | each half reads its own memory (our change) |
| People at once | one | one in its server; up to 8 in our runner, 34 tokens/s together (m) |
| Model file | reads GGUF directly | needs its own converted file, 42 GB |
| Server | Python around a C++ program | C++ |

**qwen4_fast can already share work between card and processor.** So that alone isn't the gain. The gain is:

1. **One program for every computer**, with one setup and one model file.
2. **Better weights on a small card.** The 12 GB card has run with a mix of 2 and 3 bit so far. With strong processor kernels, 4 bit could become practical. How fast that is, nobody has measured.
3. **Several people at once**, which neither of their servers offers.
4. **A way into our core.** Neither of them has that by itself.

## The picture

![The fused service in one picture](fused-service.svg)

## 1. The door: what the tetnic sees

The same as for every proxy, so it works with the published tetnic 1.0:

| Needed | How |
|---|---|
| questions and answers | `/v1/chat/completions`, whole or streamed, with the count of tokens at the end |
| name of the model | `/v1/models`; the name is set at the start and stays |
| tools | calls in the OpenAI form; the model's own chat template decides |
| somebody leaves | computing stops and the seat is free within a second |
| everything busy | a short line of waiting people; when that's full, a clear "busy" answer with a time to try again |
| key | without a key it only listens on its own computer. With any other address it refuses to start without a key |
| state | `/health`: ready, loading or busy |

The door is small and written in C++. It reuses what we already have: reading the template, tokens and choosing words from `doryd`, and the tool calls from our work on Veltra. No web page, no installer, no desktop program, no remote control: each of those would be one more way in.

## 2. The inside: one step for everybody

The door knows only the interface from the one-core design: `ts_info`, `ts_bind`, `ts_step`, saving and fetching states. Behind it stand two sets of kernels and one expert store.

Pages, shared beginnings and states are managed by **our page core** (`csrc/kv_core`), the same code as in our engine. It comes as a copy with its version noted, and it's changed in one place only: in our engine.

## 3. Who computes what

| Part of the model | With a card | Without |
|---|---|---|
| attention, recurrent layers, choice of experts, last layer | card | processor |
| shared expert | card | processor |
| experts used often | card | processor |
| experts used rarely | processor, at the same time; or fetched, if that's faster | processor |
| the large word table (PLE) | memory | memory |
| helper model | card | processor, in its cache |

At the start the service looks at card, memory and processor, measures briefly, and **writes down what it chose and why**. Every choice can be set by hand.

## 4. One model file, once in memory

Today the engines use different files, and both at once wouldn't fit into 64 GB. So:

- **The source is the ordinary GGUF file.** No conversion by hand.
- While loading, experts are arranged so that card **and** processor can read the same bytes. qwen4_fast has such an arrangement, and its processor part handles three formats: IQ3_XXS, IQ4_XS and Q4_K.
- The 4-bit file also contains 5- and 6-bit experts. Those need kernels on both sides. Veltra's converter turns them into 4 bit; **we keep them as they are**.

## 5. The same answer, wherever an expert lies

The heart of the hybrid. The authors of qwen4_fast state that their processor part gives exactly the same numbers as the card (a). We check that first, format by format. A format that fails is computed on one side only.

It follows that:

- the placement of experts changes the speed, never the text,
- helper models may only propose; the large model checks each word,
- one person's text doesn't depend on who else is there, beyond rounding.

## 6. Several people at once

Three stages, each better than today:

1. a fair line, one after the other,
2. several conversations stay in memory, and the next question starts at once,
3. one step for all of them together, as our Veltra runner does.

On a card of 12 GB, conversations and experts compete for the same space. They share one budget: more people means fewer experts on the card. The service states how many people fit, and doesn't promise more.

## 7. Built for the move into our core

| In the lab | Later in tetnic-vllm |
|---|---|
| the door | falls away: our engine has its own |
| page core | the same code |
| `ts_step` and both sets of kernels | moves over unchanged |
| expert store | moves over, and then serves other models with experts too |
| our tests | move along |

So the kernels may know nothing about the door, hold no conversation by themselves, and read no settings from the surroundings. That's the price of a later move, and it's small if it's paid from the beginning.

## 8. Names and licences

Both engines are under the Apache 2.0 licence. Every file that comes from them, or follows them closely, names its origin. Parts they took from others (ggml and the lookup of repeated text, both MIT) keep those names too. The page of the service says at the top whose work it stands on.

## What we don't do

- leave out or replace experts (`--apex` and similar),
- change the originals to suit the new service,
- promise speeds before we've measured them,
- support other models at the start. First Qwen4-35B-A3B, properly.

## Not decided yet

- **The name.** In this paper it's just "the fused service"; the folder would be `engines/fused`.
- Mac and Windows: after Linux. qwen4_fast has kernels for Macs, so the way is open.
- Which helper on the processor: EAGLE-3 from Veltra or DFlash2 from qwen4_fast. A measurement decides.
