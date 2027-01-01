# Engineering plan: Dory and LFM on Linux and Apple

Version 1, 2027-01-01. **High priority.** It comes before the fused service and the hybrid, because these two models are what a family can run on the computers it already has.

**(m)** = measured by us, **(c)** = calculated. Everything else about the future is intent. The wider design is in [One core](../one-core/DESIGN.md).

## The two models

| | LFM3 1.7B | Dory 2.0 4B (Nemotron Labs, by NVIDIA) |
|---|---|---|
| Good for | quick help on almost any computer | harder questions, where a slower answer is fine |
| File, 4 bit | 1.1 GB | 2.7 GB |
| Special | very light, and its memory for a conversation is small | thinks in loops: the same layers run up to 4 times for each word |

## One engine per kind of computer

| Computer | Engine | How |
|---|---|---|
| Mac with Apple silicon | small engine, C++ | on the graphics part of the chip (Metal) |
| Linux, processor only | small engine, C++ | the same code |
| Linux, NVIDIA card | [tetnic-vllm](https://github.com/DGUINAN/tetnic-vllm) | with paged attention, shared beginnings, many people |

The small engine is our own code for the two models, on top of the open library ggml (MIT). A small service sits in front of it, called `doryd`. It talks to the tetnic directly, without Python, and lets the model sleep when nobody asks.

## Where we stand

**On a Mac** (iMac with M4 and 16 GB):

| | LFM3 1.7B | Dory 2.0 4B, 4 loops |
|---|---|---|
| Writing | 75 tokens/s (m) | 15 tokens/s (m) |
| Reading | about 710 tokens/s (m) | about 120 tokens/s (m) |
| Memory of the whole Mac, one short conversation | 1.8 GB (m) | 4.2 GB (m) |
| Asleep | up to 0.24 GB (m) | up to 0.3 GB (m) |
| Awake again after | 0.2 s (m) | 0.13 s (m) |
| Quality | as the reference, llama.cpp, on two long texts (m) | as our processor path, within the limit set beforehand (m) |
| Ten minutes without a break | steady (m) | not tested |

**On Linux:**

| | LFM3 1.7B | Dory 2.0 4B |
|---|---|---|
| Small laptop processor (i5-1135G7) | 34 tokens/s with 2,900 tokens in the conversation (m) | works, all tests passed (m) |
| Behind the published tetnic 1.0 | works: chat, tools, several turns, sleep (m) | works, but on an old Xeon a new conversation needs 3 to 6 minutes to begin (m) |
| NVIDIA card | supported in tetnic-vllm; our own test of shared beginnings is missing | in tests on an RTX 3060: 4 people at once, 242 tokens/s together at 2 loops (m), not released yet |

**Not proven yet:** anything behind a tetnic on a Mac, Dory with two or more conversations on Metal, hours of steady use, and any Apple chip other than the M4.

## What's in the way

1. **Each conversation has its own fixed block of memory.** Dory needs about 1.5 GB for each (c), so a Mac with 16 GB keeps one conversation.
2. **People take turns.** Four people share the speed of one.
3. **Shared beginnings are copied**, not shared. Every tetnic starts with about 2,900 tokens that are the same for everybody.

## The steps

| Step | What you have afterwards | Apple | Linux | State |
|---|---|---|---|---|
| 1 | the source of the small engine in the open | ✓ | ✓ | **done**: [engines/small](../../engines/small/README.md) |
| 2 | LFM behind a tetnic on a Mac | ✓ | done | next |
| 3 | pages for conversations, Dory first | ✓ | ✓ | **started** |
| 4 | shared beginnings | ✓ | ✓ | after 3 |
| 5 | one step for everybody | ✓ | ✓ | after 3 |
| 6 | Dory and LFM on NVIDIA cards, released and proven | | ✓ | prepared |
| 7 | more speed for one person | ✓ | ✓ | after 3 |
| 8 | a simple start for families | ✓ | ✓ | script for the Mac exists |

Steps 2, 3 and 6 don't wait for each other.

### Step 1: the source in the open

Both models, the service and their tests, with a guide to build them on a Mac and on Linux. Names and licences of ggml and of everything else we stand on are listed.

**Passed when:** a fresh copy builds on both systems by following only the guide, and the basic test passes for both models.

### Step 2: behind a tetnic on a Mac

1. Start a tetnic and the service on the same Mac, in a throwaway group.
2. The same test as on Linux: chat, streaming, tools, somebody leaving, two people, five turns, sleeping and waking.
3. Then Dory.
4. Hours of use, with the memory of the **whole** Mac watched. The figure a single process shows is too low on Metal; we fell for that once.

**Passed when:** everything works as on Linux, memory doesn't grow over eight hours, and the Mac stays pleasant for its owner.

### Step 3: pages

1. Use the page core of our big engine (`csrc/kv_core`, C++). It builds unchanged on Linux and on a Mac (m).
2. One pool of pages for all conversations. Attention reads through a list of pages.
3. Dory first, because it has the larger need. Then LFM, whose window of 256 words gives pages back.

| Dory: 2,900 common tokens, 600 of each person's own | Today (c) | With pages (c) |
|---|---|---|
| 1 person | 1.6 GB | 0.6 GB |
| 2 people | 3.1 GB | 0.8 GB |
| 4 people | 6.2 GB | 1.2 GB |

The model itself comes on top.

**Passed when:** the same words as before on the processor; on Metal a first difference only where two words are nearly equal (closer than 0.01); one person at most 3 % slower; 200 short chats leave no memory behind; a full pool makes new people wait and harms nobody.

### Step 4: shared beginnings

1. The common beginning is read once and used by everybody.
2. The part that can't be cut into pages is saved at the end of a page: 52 MB for Dory, 0.64 MB for LFM (c).
3. What belongs to one person is found again only by that person.

**Passed when:** ten turns with and without sharing give the same answers, and the first word of a known beginning on the M4 comes within half a second for LFM.

### Step 5: one step for everybody

| LFM, all people together, tokens/s | Today (m) | One step for all (c) |
|---|---|---|
| M4, 2 people | 76 | 86 to 91 |
| M4, 4 people | 76 | 155 to 172 |
| laptop processor, 4 people | 34 | 48 to 50 |

One person alone gains nothing here. For Dory the gain is unknown, so we measure it before building.

**Passed when:** each person gets the same answer as alone, apart from differences between nearly equal words, and the table's right column is replaced by measured numbers.

### Step 6: NVIDIA cards

1. **Dory:** the model authors' open change for vLLM, with our three corrections. It touches parts that all models use, so the models we run every day are tested before and after.
2. **LFM:** the same answers with and without a shared beginning, alone and with others, also across the edge of its window of 256 words.

**Passed when:** the authors' tests pass, both models give the same words with and without shared beginnings, and no other model has changed.

### Step 7: more speed

1. **Where does the time go?** Measure layer by layer on Metal and on processors before changing anything.
2. **Halved precision** for Dory's stored conversation: less memory and less to read. A switch of its own, with its own quality test.
3. **Guessing ahead for Dory:** first look up repeated text, then let 1 loop guess and 4 loops check. On Metal, checking several words at once gives slightly different numbers than one at a time (m). Until that's solved, guessing stays off.
4. **More machines:** other Apple chips, newer Intel and AMD processors, and ARM.

**Passed when:** faster in the whole engine, not only in a small test, and the quality limits still hold.

### Step 8: a simple start

1. One start for both systems. It looks at the memory and suggests a model; **the owner chooses**.
2. The engine takes at most a third of the computer's memory. On a Mac with 16 GB that means one conversation with Dory or four with LFM until step 3 is done.
3. It starts with the computer, sleeps when unused, and can be removed without leftovers.

**Passed when:** somebody who has never used a terminal has it running with a few clicks.

## How we measure

- The limit is written down **before** the measurement.
- Quality comes first: long texts, compared word by word with a reference.
- On a Mac we count the memory of the whole machine.
- Speed is compared only with the same model file and the same length of text.
- Nothing is left out of a model to make it faster.
