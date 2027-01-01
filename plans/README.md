# Plans

How we want to bring these engines together, and how they become part of our own engine, [tetnic-vllm](https://github.com/DGUINAN/tetnic-vllm). These are working papers. They say what we intend, and the numbers in them are marked as measured, calculated or stated by the authors.

| Plan | In one sentence | |
|---|---|---|
| **Dory and LFM on Linux and Apple** (high priority) | two small models on the computers a family already has | [Engineering plan](dory-and-lfm/ENGINEERING-PLAN.md) |
| **One fused service** | qwen4_fast and Veltra as one program behind a tetnic, for processor, graphics card or both | [Design](fused-service/DESIGN.md) · [Engineering plan](fused-service/ENGINEERING-PLAN.md) |
| **One core** | the best of these engines, and two small models (Dory and LFM 1.7B), inside tetnic-vllm with its paged attention and shared beginnings | [Design](one-core/DESIGN.md) · [Engineering plan](one-core/ENGINEERING-PLAN.md) |

The fused service is built first, here in the lab. What proves itself moves into the core.
