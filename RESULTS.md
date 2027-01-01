# What we measured

One person at a time, greedy, texts read. These are our own runs; other machines will differ.

## qwen4_fast on an RTX 3060 (12 GB)

Ryzen 9 5950X, 2026-12-22, qwen4_fast at `d0e0fcf`, unchanged. Weights: the project's own mix of 2 and 3 bit (`iq3_xxs`). 66% of the experts were on the card, the rest in the computer's memory. Longest conversation: 65,536 tokens.

| Text | Model alone | With the DFlash2 helper model |
|---|---|---|
| prose | 88 tokens per second | 145 |
| JSON | 87 | 218 |
| code | 88 | 226 |
| editing given code | 87 | 313 |

With and without the helper model, the output was the same token for token in all four tests.

**Behind a tetnic (2027-01-01, qwen4_fast v0.4.1, tetnic 1.0 on another computer, helper on):** a story of 2,500 tokens came at 105 tokens per second and code at 147, measured from the question to the last word, with all the work of the tetnic in between. A short question was answered in about 2 seconds, and a text of 18,000 tokens in 14 seconds (three rounds, because the model used the tetnic's tools); the next question about the same text took 1.2 seconds. With four people at once, the first words came after 1.4, 3.1, 4.9 and 6.6 seconds. Streaming, tool calls, a reader who leaves in the middle and the key all worked. One run each.

These speeds are the work of qwen4_fast's authors. The weights are smaller than the 4 bit ones used below, so the two tables can't be compared directly.

## Veltra, processor only

Qwen4-35B-A3B in 4 bit (Q4_K), no graphics card, all experts in use. The model file is 42 GB; the smallest computer here has 61 GB of memory.

| Computer | Setting | Tokens per second |
|---|---|---|
| Ryzen 9 5900HX, 8 cores | helper models (EAGLE-3 and MTP) | 23.3 |
| Xeon E5-2696 v3, one of two processors, 16 threads | our memory split, see `CHANGES.md` | 17.3 |
| Ryzen 9 5950X, 16 cores | no helper model | 18.9 |

**Our start script, tried on 2027-01-01:** one Xeon E5-2699 v3 from 2014 with a single memory area, 18 threads, three questions (a story, code, an explanation) of up to 400 tokens at temperature 0, measured from the question to the last word:

| Helper | Tokens per second, all three together |
|---|---|
| off | 12.7 |
| EAGLE-3 | 15.6 |
| EAGLE-3 and MTP (the script's choice here) | 15.5 |

The text was the same in all runs, character by character.

Veltra also has faster settings that leave out some of the experts (`--apex` and others). We don't use them and give no numbers for them.

## Several people at once

- qwen4_fast has one seat. The others wait in line.
- Veltra's own server: not measured by us yet.
- Veltra inside our engine (experimental), one Xeon processor, different questions: 16 tokens per second for one person, 22 in total for two, 28 for four, 34 for eight. The shared step behind these numbers isn't in this repository yet, see [our-work](our-work/3-veltra-in-tetnic-vllm.md).
