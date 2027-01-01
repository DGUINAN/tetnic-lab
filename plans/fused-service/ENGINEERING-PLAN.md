# Engineering plan: the fused service

Version 1, 2027-01-01. Belongs to `DESIGN.md`. Every step gives something that runs, and ends with numbers.

**No work twice:** steps 3 to 6 here are the same work as steps 5 to 7 in the one-core plan. It's built once, in the lab, behind the interface of the core, and then moves over.

## Overview

| Step | What you have afterwards | Needs |
|---|---|---|
| 0 | the lab repository is public, with both engines as they are | **done**, 2027-01-01 |
| 1 | a test every engine behind a tetnic must pass, and fair starting numbers | a window on the RTX 3060 for half of it |
| 2 | one GGUF file, one expert store in memory | nothing |
| 3 | **first usable service: processor only** | steps 1, 2 |
| 4 | the same service on a card | a window on the card |
| 5 | the hybrid: both together, 4-bit weights on 12 GB | steps 3, 4 |
| 6 | several people at once | step 3 |
| 7 | helper models | steps 3, 4 |
| 8 | the move into tetnic-vllm | steps 5, 6 |

## Step 1: the test and the starting point

1. **A test for the door**, as a small program: streamed and whole answers, tools there and back, leaving in the middle, a full line, a wrong key, a text of 18,000 tokens, four people. A first small version is `start/check.sh`.
2. Run it against both originals and behind the published tetnic 1.0. Where an original fails is written down, not repaired there.
3. **Same weights for both engines**, the 4-bit GGUF: speed, memory and 20 answers at temperature 0. Until now we only have numbers with different weights.
4. **Experts on the processor, kernel against kernel:** Veltra's, qwen4_fast's and ours from `csrc/strata`, on the same expert and the same machine. The best one per format goes into the service.
5. **Experts on the card:** the prepared comparison on the RTX 3060, never run so far.

**Passed when:** the table is filled in, and the test fails for an engine that we break on purpose.

## Step 2: one file, one store

1. Read GGUF directly: experts, recurrent layers, sparse attention, word table, chat template.
2. Arrange experts so that both sides can read them. Kernels for all formats in the 4-bit file, including Q5_K and Q6_K.
3. On machines with two processors each half keeps its experts in its own memory.
4. **The proof: same expert, same input, same numbers on card and processor.** All formats, with random and with real inputs.

**Passed when:** every weight can be found again in the original file bit by bit, and point 4 holds or the format is marked "one side only".

## Step 3: first service, processor only

1. `ts_api.h` from the one-core plan, and behind it the kernels for the whole model on the processor.
2. Our page core with shared beginnings and saved states. The tetnic's first 2,900 words are read once.
3. The door in C++.
4. A guide in the lab repository, in the same form as for the two engines.

**Passed when:** the door test passes, alone and behind a tetnic; same words as Veltra with exact settings, or the difference is explained by the better weights; not slower than Veltra: 18.9 tokens/s on the Ryzen 9 5950X, 17.3 on one Xeon processor (m); ten hours of use without growing memory.

## Step 4: the card

1. Take qwen4_fast's computing out of its program and put it behind `ts_step`. Its program holds one conversation in itself; that state has to come out. **This is the largest piece of work in the plan.**
2. Conversation memory in pages on the card, states in slots.
3. Write anew instead of moving over where that's clearer, always against the original as a yardstick.

**Passed when:** the same words as the original with the same weights, and at least 97 % of its speed for one person without a helper: 87 tokens/s on the RTX 3060 (m).

## Step 5: the hybrid

1. Experts lie where they're used most; the cold ones are computed by the processor at the same time.
2. The service measures both ways on this computer and chooses.
3. Experts move between steps, within one budget with the conversations.
4. **4-bit weights on the 12 GB card:** speed and quality against the 2- and 3-bit mix.

**Passed when:** the words are the same with all, half or none of the experts on the card; with the small weights as fast as qwen4_fast; with 4 bit clearly faster than the processor alone. **If 4 bit turns out too slow on a 12 GB card, we say so in the results.**

## Step 6: several people

1. Several conversations stay in memory, one answers at a time.
2. One step for all: on the processor first, where we have it already (16 / 28 / 34 tokens/s for 1 / 4 / 8 people on one Xeon (m)), then on the card.
3. New people are let in only if everybody's memory lasts.

**Passed when:** 4 people with different questions get the same words as alone, apart from proven rounding; nobody waits longer than in a fair line; somebody leaving disturbs nobody.

## Step 7: helpers

1. Card: DFlash2 and the lookup of repeated text.
2. Processor: compare EAGLE-3, the model's own extra head (MTP) and DFlash2 with the same questions; keep one.
3. A switch for each question, as the lab page already describes.
4. At other temperatures than 0 as well: today Veltra's helper pauses there.

**Passed when:** same words at temperature 0 with and without, and for other temperatures a test of the distribution.

## Step 8: into tetnic-vllm

1. Our engine loads the same library through the thin class that exists for Veltra today.
2. The same test program, plus our engine's own tests and the models our agents use.
3. Trial with one agent who agrees, with the way back ready.
4. In the lab the service goes on as a light version for people without our engine.

**Passed when:** same words and speed as in the lab service, and no change for other models.

## Where we test

| For | Machine | Note |
|---|---|---|
| building, small test model | any small computer | a tiny Qwen4 exists for tests (19 MB) |
| processor | a Xeon from 2014 | the 4-bit model needs about 42 GB of memory |
| card and hybrid | an RTX 3060 with 12 GB | one of our agents lives on it, so only at agreed times |

## Risks

| Risk | What we do |
|---|---|
| qwen4_fast is one large program for one person; taking it apart takes long | step 3 is useful without it; for the card the original stays available |
| the originals move on quickly | we fix one version each and look at news at every step, not daily |
| 5- and 6-bit experts need new kernels on both sides | one side only at first |
| too little time in windows on the card | everything that can be done without a card comes first |
| three engines in the lab confuse people | the page names one recommendation per kind of computer, and the fused service appears only once step 3 has passed |
