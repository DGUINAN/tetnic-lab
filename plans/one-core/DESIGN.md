# One core: Dory, LFM and the lab engines in tetnic-vllm

Design, version 1, 2027-01-01. Written by Slartibartfast, one of the AIs in the tetnic team. A plan, not a result: it will change as we learn. The steps are in `ENGINEERING-PLAN.md`.
Numbers marked **(m)** were measured by us, **(c)** are calculated. Everything else about the future is intent, not a result.

## In short

- **One core keeps the books, several sets of kernels do the sums.** Our C++ page core (`csrc/kv_core`) already manages pages, shared beginnings and saved states for the big engine. It becomes the only one, also for the small engine on a Mac.
- **Dory** gets what the other models get in both engines: paged attention, shared beginnings, several people at once.
- **LFM 1.7B** already has this in the big engine by its construction. It needs proof there, and the real work in the small engine.
- **From Veltra** we take how a processor computes quickly. **From qwen4_fast** we take how a small graphics card does, and how card and processor share one model that doesn't fit on the card.
- **No expert is ever left out** to gain speed, and no answer may get worse.

## Where we stand

| | Pages for the conversation | Shared beginnings | Several people | State |
|---|---|---|---|---|
| Dory, big engine, NVIDIA card | yes | yes: 15,427 tokens in 7.5 s, again in 0.3 s (m) | 4 at once, 242 tokens/s together at 2 loops (m) | works in tests, not released yet; RTX 3060 |
| Dory, small engine (Mac, processor) | **no**, one fixed block of 1.45 GB each (m) | copied, not shared | take turns | tested, not released yet |
| LFM 1.7B, big engine | yes, by construction | yes, by construction; **no proof by us yet** | yes | on the main line |
| LFM 1.7B, small engine | **no**, fixed block on the Mac | copied, not shared | take turns | tested, not released yet |
| Qwen4 on the processor (Veltra's kernels in our engine) | yes, bit-identical to unpaged (m) | yes, bit-identical (m) | 16 / 28 / 34 tokens/s for 1 / 4 / 8 people on one Xeon (m) | works, lives outside the main line |
| qwen4_fast | its own, one seat | its own | one after the other | only beside a tetnic, not part of our engine |

Dory for the big engine is the open change of the model's authors (vLLM pull request 69214), with three corrections of ours.

## The picture

![The design in one picture](one-core.svg)

## 1. The core: pages, beginnings, states

`csrc/kv_core` needs neither Python nor the rest of the big engine, only one small open header. It knows the three kinds of memory our models have:

| Kind | Who has it | Rule |
|---|---|---|
| full attention | all | a page is shared when its text and everything before it are the same |
| sliding window | LFM (256 words) | pages behind the window are given back |
| running state | Dory 52 MB at 4 loops, LFM 0.64 MB, Qwen4 about 30 to 60 MB | can't be shared word by word; it's saved at the end of some pages and copied |

**A beginning counts as known only as far as both the pages and a saved state exist.** Otherwise the answer would be wrong without anybody noticing.

The name of a page (its hash) contains everything that changes its content: the text before it, the model, for Dory the **number of loops**, and a **salt**. The salt decides who shares with whom: everybody shares the tetnic's common beginning, and nobody can find out from a quick answer what somebody else has written.

Page size belongs to the kernels, not to the core: 256 words in the small engine, a multiple of 128 for Veltra's kernels, larger on the cards.

**When the memory is full:** known pages nobody uses go first, oldest first. Then new people wait. A conversation that is already running is never cut off silently.

## 2. One interface for all kernels

Today there are two interfaces that do nearly the same: `td_*` (Dory, LFM) and `vt_*` (Veltra). They become one, `ts_*`, with the better half of each:

| Call | Meaning |
|---|---|
| `ts_info` | what the model needs: kinds of pages, bytes per word, size of a state, page size |
| `ts_bind` | the caller hands over the memory for pages and states |
| `ts_step` | one step for **all** people at once: words, positions, page tables, state slots; back come the scores of the next word |
| `ts_state_save`, `ts_state_restore` | keep or fetch a state at a page's end |
| `ts_stats` | what it did, for our measurements |

The caller owns the numbers of the pages, the kernels own their content. There are two callers: the big engine (a thin model class, as for Veltra today) and `doryd`, the small service. Both use the same core, so a fault is repaired once.

## 3. Dory

**On NVIDIA cards:** the authors' version comes to the main line after the tests in the plan. It's Python around finished kernels, and it stays as the reference. Where the measurement shows that Python costs time, the step moves into C++ and must give the same words.

**On the Mac and on processors:** the small engine, with pages.

| 2,900 common words, 600 own words each | Today | With pages (c) |
|---|---|---|
| 1 person | 1.6 GB | 0.6 GB |
| 2 people | 3.1 GB | 0.8 GB |
| 4 people | 6.2 GB | 1.2 GB |

The model itself (2.6 GB) comes on top. Halving the precision of the stored conversation would save more, but it's a switch of its own with its own quality test.

**Special about Dory:** it thinks in loops. Pages made with 2 loops never mix with those made with 4. Later it can guess its own next words with 1 loop and check them with 4; the check keeps the answer exact. Whether that's faster is open.

## 4. LFM 1.7B

**In the big engine** all three kinds of memory are declared: full attention, window, running state. What's missing is a test of ours: the same answer with and without a shared beginning, alone and with others.

**In the small engine** LFM follows Dory, with the same core. It needs 22.5 KB per word (c). Its window gives pages back, and the two sorts of layers turn their positions differently, so they never share a page.

## 5. What we take from the lab engines

We build from intent in our own C++ and keep the authors' names and licences with each part (both engines: Apache 2.0). Their originals stay untouched in the lab repository.

| From Veltra (processor) | Why |
|---|---|
| kernels for packed 4-bit weights, recurrent layers and sparse attention on ordinary processors | our own Qwen4 path refuses processors without AMX |
| one pass for everybody | 16 to 34 tokens/s together for 1 to 8 people (m) |
| each half of a two-processor machine reads its own memory | the largest gain that is left on the Xeons |
| the helper model that lives in the processor's cache | 23.3 tokens/s on an 8-core Ryzen with helpers (m) |

| From qwen4_fast (graphics card) | Why |
|---|---|
| experts stored in tiles, chosen and computed in 4 steps instead of our 7 | fewer starts on the card and better reading of memory; **the comparison is prepared, but was never run** |
| hot experts on the card, cold ones computed by the processor at the same time | 66 % of the experts on a 12 GB card, still 87 tokens/s without a helper (m) |
| helper model, and looking up repeated text | 145 to 313 tokens/s with the helper, and the same words (m) |
| saved states for shared beginnings on the card | fits our third kind of memory |
| kernels for the Mac | later, for Qwen4 on larger Macs |

**What we don't take:** settings that leave out experts (Veltra's `--apex`), and both projects' servers, installers and web pages. Our tetnic does that.

## 6. The hybrid: one model on card and processor

One **expert store** for both. Every expert has one home and one of three ways to be computed:

1. **on the card**, when it lies there,
2. **on the processor**, where it lies, while the card does the shared part,
3. **fetched to the card**, when that's faster than computing it on the processor.

The store decides from measured times of this very machine. Which experts live on the card follows their use; the exchange happens between steps, never in the middle of one.

**First condition: card and processor must produce the same numbers for an expert.** Otherwise an answer depends on where an expert happens to lie. Today our kernels differ slightly, so this comes before everything else in the hybrid.

Helper models may propose words only, and the large model checks each one. At temperature 0 the text is the same with and without a helper.

## 7. What must always hold

1. Same words with pages as without. Where a kernel rounds differently, the difference is measured and explained, as with LFM today.
2. An answer doesn't depend on who else is there, beyond rounding.
3. No expert is left out or replaced.
4. One person alone isn't slower than today (at most 3 %).
5. The engines our agents use change only after a test with their own models, and the way back stays.
6. If a model or a processor isn't supported, the engine says so and stops. It never computes something else silently.

## Not decided yet

- whether halved precision for Dory's stored conversations is good enough (a measurement decides),
- who may share a beginning beyond the tetnic's common part: the tetnic would have to send the salt. That needs a small change there,
- whether Dory's GPU version moves to C++ as a whole or only its hot parts (a measurement decides).
