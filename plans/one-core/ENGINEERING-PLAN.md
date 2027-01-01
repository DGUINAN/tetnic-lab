# Engineering plan: one core for Dory, LFM and the lab engines

Version 1, 2027-01-01. Belongs to `DESIGN.md`. Every step is useful alone, has its own branch, and ends with numbers. A step is finished when its test has passed and it's on the main line, not when the code exists.

## Overview

| Step | What | Needs | State |
|---|---|---|---|
| 0 | Bring in the small engines (Dory and LFM for Mac and processor) | nothing | built and tested |
| 1 | Pages in the small engine: Dory first, then LFM | nothing | **started** |
| 2 | Proof for LFM in the big engine | nothing for the processor; a window on a card for the rest | next |
| 3 | Dory for NVIDIA cards on the main line | a window on a card | prepared |
| 4 | One interface `ts_*` | step 1 | |
| 5 | Veltra's kernels in the core | step 4 | the runner exists |
| 6 | qwen4_fast's ways on the card | a window on the RTX 3060 | comparison prepared |
| 7 | The hybrid: one expert store | steps 5 and 6 | |
| 8 | Helper models for all | steps 3, 5, 7 | |
| 9 | One pass for everybody in the small engine | step 1 | |

Steps 5 to 7 are built once, as the fused service in our lab (`../fused-service/`), and then move over here. Steps 1, 2 and 3 don't wait for each other. **LFM on a Mac waits for none of them except step 0.**

## Step 0: bring in the small engines

Only new files, built and tested on their own. Nothing changes for the running engines.

## Step 1: pages in the small engine

1. Build `csrc/kv_core` outside the big engine, for Linux and Mac. Add the one missing open header with its licence.
2. Dory: one pool for all conversations; attention reads through page tables. Neighbouring pages are read in one piece, so that one person loses nothing.
3. Dory: shared beginnings, with loop count and salt in the hash.
4. The same for LFM, with the window.

**Passed when:** 1, 2 and 4 people get the same words as before on the processor; on the Mac a first difference only where two words are nearly equal (closer than 0.01); ten rounds of conversation with and without sharing are the same; somebody leaving in the middle harms nobody; 200 short chats leave no memory behind; a full pool makes new people wait and breaks nobody; one person at most 3 % slower; memory of the whole Mac before and after.

## Step 2: proof for LFM in the big engine

1. Run LFM 1.7B on the processor path: with and without prefix caching, alone and with 4 others, compare words and scores.
2. Cross the window of 256 words and page ends on purpose: that's where faults hide.
3. The same on a card, when one is free.
4. Keep it as a test in the repository. Today there are tests for the parts, none for shared beginnings.

**Passed when:** same words at temperature 0, and a repeated beginning of 10,000 words is measurably not read again. If it fails, the repair is part of this step.

## Step 3: Dory for NVIDIA cards

Start: the authors' change plus our three corrections. Beside it: loading GGUF files, and several cache sets.

1. Bring it up to the main line as its own branch, without the small engines.
2. Read the changes in shared code by themselves. They concern **all** models: `cudagraph_utils.py` (recorded graphs per variant), `core.py` and `input_processor.py` (salt), `gdn_attn.py`.
3. Run the authors' 38 model tests on a card. On a computer without a card 15 passed; the other 23 need the built engine or a card.
4. Run the models our agents use, before and after: same words, same speed, same memory, same start.
5. Then GGUF, then precision and loops: 2 loops as the ordinary setting, 4 for agent work, as NVIDIA advises.

**Passed when:** all 38 tests pass, our other models are unchanged, and Dory gives the same words with and without a shared beginning at 1, 2 and 4 loops.

## Step 4: one interface

1. Write `ts_api.h` and a small program that tests any implementation: pages mixed up on purpose, people coming and going, states saved and fetched.
2. Move Dory and LFM over, then Veltra's runner. The old names stay until all callers have moved.
3. `doryd` and the big engine's thin class use the same header.

**Passed when:** the same test program passes for all three, and a deliberately wrong page table makes it fail.

## Step 5: Veltra's kernels in the core

The runner exists: paged, shared beginnings, bit-identical (m). It lives in our Veltra copy, outside the main line.

1. Bring the runner and its kernels into `csrc/`, with names and licence. No server, no installer.
2. Merge the shared pass for several people (bit-identical in its test).
3. A saved state that is missing is rebuilt. The runner can do that (m); prove that it also works through the big engine, where the code still calls it an error.
4. Each processor half reads its own memory. One conversation uses less than half of what the memory of one Xeon processor can deliver (c, from 1.7 GB per word and 63 GB/s (m)).
5. Compare the quality with the original GGUF: the present file turns some 5- and 6-bit parts into 4-bit.

**Passed when:** not slower than today (16 / 28 / 34 tokens/s for 1 / 4 / 8 people on one Xeon processor), same words as the runner alone, and a quality test against the original file.

## Step 6: qwen4_fast's ways on the card

1. **Measure first.** The comparison of one expert layer, theirs against ours, lies ready and was never run. It takes one window on the RTX 3060.
2. If theirs is clearly faster: tiles and joined steps, written anew in our core, for Qwen4's sizes first.
3. If not, we leave ours as it is and write that down.

**Passed when:** same numbers as our present kernels within rounding, and faster in the whole engine, not only in the small comparison.

## Step 7: the hybrid

1. **Same numbers on card and processor for every expert format.** Nothing else starts before this.
2. One store: where each expert lies, how often it's used, what it costs on each way. It builds on our expert cache in `csrc/strata`.
3. Card and processor at the same time; then fetching ahead; then moving experts between steps.
4. Memory for experts and for conversations comes out of one budget.

**Passed when:** the words don't change no matter how the experts are spread (all on the card, half, none), and on the RTX 3060 we're at least as fast as qwen4_fast with the same weights: 87 tokens/s without helper (m).

## Step 8: helper models

1. Looking up repeated text and the helper model together: both exist in our engine for cards, one by one.
2. The same for the processor runner.
3. Dory guesses for itself with 1 loop. First count how often 1 loop and 4 loops choose the same word; build only if that pays.

**Passed when:** same words with and without, and faster for prose too, not only for code.

## Step 9: one pass for everybody in the small engine

LFM on an M4 iMac, 4 people together: 76 tokens/s today (m), 155 to 172 expected (c). Dory's gain is unknown. It comes after the pages, because memory decides first whether a second person fits at all.

## How we work

- **Measure on the machine it's meant for**, and compare with the same weights and the same settings on both sides.
- **Write the test first**, and prove that it can fail.
- **No experiments on engines our agents are using.** Windows are agreed with the agent, who hears about it before and after.
- One person builds, another one reads.
- New kernels are written in C++. Python only connects.

## Risks

| Risk | What we do |
|---|---|
| Dory's changes in shared code disturb another model | step 3, points 2 and 4, before any merge |
| Page tables cost one person speed on the Mac | neighbouring pages in one piece; limit 3 % |
| Saved states of Dory (52 MB each) fill the memory | a budget of their own; fewer saved points |
| Expert numbers on card and processor can't be made equal for a format | that format stays on one side only |
| No free card for tests | steps 1, 2 (processor), 4 and 5 go on without a card |
