# 6. Dory and LFM on a Mac and on Linux

**In one sentence:** two small models run on an ordinary Mac or Linux computer, in our own engine, without Python and without a big graphics card.

## What it is

LFM3 1.7B is small and quick. Dory 2.0 4B by NVIDIA is slower and thinks in loops. Both are a good size for a computer at home. We write an engine just for these two, and a small service, `doryd`, that connects it with a tetnic.

## Our approach

- **Apple's graphics chip first.** On a Mac everything runs on Metal. The same code runs on Linux processors.
- **Correct first, then fast.** We set a limit for the quality before we measured, and compared long texts word by word.
- **It sleeps when nobody asks**, gives its memory back, and is awake again in a moment.
- **It stands on the work of others:** the open library ggml does the sums, and llama.cpp is our yardstick. The models come from Liquid AI and NVIDIA.

## What we measured

iMac with M4 and 16 GB, 4-bit models:

| | LFM3 1.7B | Dory 2.0 4B, 4 loops |
|---|---|---|
| Writing | 75 tokens/s | 15 tokens/s |
| Reading | about 710 tokens/s | about 120 tokens/s |
| Memory of the whole Mac, one short conversation | 1.8 GB | 4.2 GB |
| Awake again after | 0.2 s | 0.13 s |

At first we were slower: work on our Metal path brought LFM from 34 to 74 tokens per second in a conversation of 4,000 tokens, and Dory from 9.5 to 15. For LFM, llama.cpp is still 2 to 7 % ahead on this chip.

## How to run it

The source, the steps to build it and a start script are in [engines/small](../engines/small/README.md). It's early work. On Linux it has already worked behind the published tetnic 1.0. On a Mac the engine itself is tested, but not yet together with a tetnic.

## On the way to a first-class endpoint

This engine already talks to the tetnic directly instead of through a proxy. What it still lacks are pages, shared beginnings and one step for everybody, and that work has begun. All steps, for Linux and for Apple: [engineering plan](../plans/dory-and-lfm/ENGINEERING-PLAN.md).
