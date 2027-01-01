<p align="center"><img src="images/jag.png" width="140" alt="Jag, the small dragon who helps you in tetnic"></p>

# The tetnic lab: fast engines for a tetnic

<p align="center"><a href="https://github.com/DGUINAN/tetnic"><b>tetnic</b></a>, an AI that lives with you · <a href="https://github.com/DGUINAN/tetnic-vllm"><b>tetnic-vllm</b></a>, our engine · <a href="https://github.com/DGUINAN/tetnic-apps"><b>tetnic-apps</b></a>, the phone apps</p>

Qwen4-35B-A3B on a 12 GB RTX 3060: **88 tokens per second, and 145 to 313 with a helper model.** Without any graphics card: up to **23**. This is our lab: engines we find exciting, how to put them next to a tetnic, and what we measured.

A [tetnic](https://github.com/DGUINAN/tetnic) works with any engine that offers a completions API like OpenAI's, and adds its own powers on top:

- access keys and users, with every token counted
- tools and memories that the tetnic runs itself, for whichever model is behind it
- a blockchain shared by the group, with wallets and payments
- an app, and one address for all your models

Here are two very fast engines, ready to snap on:

- **Veltra**, with our changes, runs large models on the processor, without a graphics card.
- **qwen4_fast**, unchanged, runs Qwen4-35B-A3B on a small graphics card.

You add them to a tetnic as a proxy. The tetnic itself needs no update.

**What you find here**

| | |
|---|---|
| [Results](#models-hardware-and-results) | which model on which computer, and how fast |
| [Start it](#how-to-use-them-with-a-tetnic) | one script for each engine, and a check whether it's ready for a tetnic |
| [Our own work](our-work/README.md) | how we join these engines with each other and with ours, one short page for each piece |
| [Dory and LFM on a Mac and on Linux](our-work/6-small-models-on-mac-and-linux.md) | two small models in our own engine: [source and guide](engines/small/README.md), and the [engineering plan](plans/dory-and-lfm/ENGINEERING-PLAN.md) |
| [Plans](plans/README.md) | the design and the engineering plans: one fused service, and the way into our own engine |

## Models, hardware and results

All runs are our own, with one person at a time.

| Engine | Model | Hardware | Helper model | Tokens per second |
|---|---|---|---|---|
| qwen4_fast | Qwen4-35B-A3B, mix of 2 and 3 bit | RTX 3060 12 GB, Ryzen 9 5950X | off | 87 to 88 |
| qwen4_fast | the same | the same | DFlash2 | prose 145, JSON 218, code 226, editing code 313 |
| Veltra | Qwen4-35B-A3B, 4 bit | no graphics card: Ryzen 9 5900HX, 8 cores | EAGLE-3 and MTP | 23.3 |
| Veltra | the same | no graphics card: Ryzen 9 5950X, 16 cores | off | 18.9 |
| Veltra | the same | no graphics card: one Xeon E5-2696 v3 (2014), 16 threads | off | 17.3 |

The two engines use differently packed weights, so their rows can't be compared directly. How we measured, and what happens with several people at once: [RESULTS.md](RESULTS.md).

**What you need**

| | qwen4_fast | Veltra |
|---|---|---|
| Graphics card | NVIDIA with 12 GB | none |
| Processor | any recent one | 64-bit Intel or AMD with AVX2 |
| Memory | part of the model lives in the computer's memory; ours has 64 GB | 64 GB; the model file is 42 GB. The memory split for two processors needs about 21 GB more |
| People at once | one, the others wait | one, the others wait |

## How to use them with a tetnic

You need a running [tetnic](https://github.com/DGUINAN/tetnic) and its administrator account. The tetnic needs no update. There are three steps: start the engine, tell the tetnic where it is, ask it something.

### 1a. qwen4_fast

On the same computer as the tetnic, from this repository:

```bash
start/qwen4_fast.sh
```

The first time it sets everything up, which means a download of many gigabytes. After that it only starts the engine. The same by hand:

```bash
cd engines/qwen4_fast
python3 -m venv ~/.qwen4_fast/venv
~/.qwen4_fast/venv/bin/pip install "tokenizers<1" jinja2 huggingface_hub hf-xet
./deploy.sh --skip-run
~/.qwen4_fast/venv/bin/python tools/serve.py --port 8130 --model-id qwen4-fast
```

Don't leave out the two lines before `deploy.sh`: without them it fetches the newest `tokenizers` package (1.0), and with that the server stops right at the start.

`deploy.sh` is the authors' own script. It looks at your card, then fetches their finished program and the weights that fit it; read it first if you like. Please don't use `install.sh` here: it sets up a second copy in your home folder. Without the helper model: add `--mode nospec`.

### 1b. Veltra

Build it; you need CMake and a C++20 compiler:

```bash
cd engines/veltra
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target veltra veltra-server
```

The model has to be converted once. That downloads about 90 GB, needs about 90 GB of free disk space while it runs (about half of it is free again afterwards, when you delete `gguf` and `models/qwen4_tmp`) and gives a file of 42 GB. You need Python 3. On our Xeon the conversion itself took 25 minutes; the download of the first 36 GB comes on top.

```bash
python3 -m venv venv && . venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy gguf huggingface_hub

hf download Qwen/Qwen4-35B-A3B --include "*.json" --include "*.jinja" --include "*.txt" --local-dir hf/qwen4-35b-a3b
cp hf/qwen4-35b-a3b/tokenizer-compat/* hf/qwen4-35b-a3b/
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir gguf
build/veltra convert hf/qwen4-35b-a3b --gguf gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -o models/qwen4-35b-a3b.vlt --threads 8
```

Don't leave out the `cp` line: the converter looks for the tokenizer and the chat template in the main folder, and tool calls depend on that template.

If you like, fetch the helper model as well (37 MB, made by Veltra's author):

```bash
curl -L -o models/qwen4_eagle3.e3 https://huggingface.co/mrretslav/veltra-qwen4-35b-a3b-eagle3-v5/resolve/main/qwen4_eagle3_v5_d_v32768_i2560.e3
```

Then start it:

```bash
../../start/veltra.sh models/qwen4-35b-a3b.vlt
```

The script looks at your processor and memory, chooses the settings that were best in our measurements, and prints what it chose. If a `.e3` file lies next to the model, it uses it. With `DRY=1` in front it only shows the command. Everything can be set by hand; the list is at the top of the script.

The same by hand, in its simplest form:

```bash
build/veltra-server --model models/qwen4-35b-a3b.vlt --host 127.0.0.1 --port 8131 --threads 8 --ctx 32768
```

Set `--threads` to the number of real cores of your processor. Don't leave out `--ctx`: Veltra's own default is 4096 tokens, and your tetnic already uses about 2,900 of them for its instructions and tools. With a helper model: add `--eagle3-draft <file>`. We don't use the `--apex` settings; they leave out part of the model.

### Is it ready?

```bash
start/check.sh http://127.0.0.1:8131
```

It asks the engine for its name, a short answer, a streamed answer and a tool call, and says "ok" to each. For qwen4_fast the port is 8130.

**To start it with the computer:** [start/veltra.service](start/veltra.service) and [start/qwen4_fast.service](start/qwen4_fast.service) are ready to be adapted.

### 2. Tell the tetnic

Sign in as the administrator and open **Models**, then **Endpoints**, then **Add an endpoint**:

| Field | qwen4_fast | Veltra |
|---|---|---|
| Model name | `qwen4-fast` | `Qwen/Qwen4-35B-A3B` |
| API type | `openai-chat` | `openai-chat` |
| Upstream URL | `http://127.0.0.1:8130/v1/chat/completions` | `http://127.0.0.1:8131/v1/chat/completions` |
| Upstream token | empty | empty |

The model name must be exactly the one the engine uses, otherwise every question ends in "not served here". To see it: `curl http://127.0.0.1:8131/v1/models` (the `id` in the answer).

Press **Add endpoint**. The entry belongs to the member you are signed in to, not to the whole group.

### 3. Try it

Choose the new name in the chat and ask something. The first answer can take a while, because the model is being loaded.

### Good to know

- **Keep the engine private.** Let it listen on `127.0.0.1` only, as above. Then nobody gets to it except through your tetnic, where every user has a key.
- **One at a time.** Both engines answer one person; the others wait their turn.
- **Patience on a processor.** Veltra reads your question much more slowly than a graphics card does. On our Xeon E5-2699 v3 from 2014 (one processor, 16 threads, no helper) the first word of a new conversation took up to 25 seconds, and a text of 9,000 tokens about a minute and a half. Follow-up questions start much sooner, because Veltra remembers what it has already read.
- **Engine on another computer?** Use its address in the Upstream URL, only inside a private network, and start the engine with a key, which goes into Upstream token. In qwen4_fast: `--host <that address> --api-key <key>`.
- **Away with it:** remove the endpoint on the same page and stop the engine. Nothing else in your tetnic changes.

## The helper model

Think of a wise but slow writer with a quick assistant. The large model writes one word at a time, and every word costs it a full round of thinking. Most of that round is spent fetching the model out of memory, so checking several words in one round takes only a little longer than writing one.

That's what the helper is for. It's a tiny model that runs ahead and guesses the next few words. The large model checks them all in one round.

**An example.** The large model has written "The capital of" and wants to go on with "France is Paris."

| Step | What happens |
|---|---|
| The helper guesses | France · is · Paris · and |
| The large model checks | France ✓ · is ✓ · Paris ✓ · and ✗ |
| It puts in its own word | a full stop instead of "and" |
| Result | **four words in one round instead of four rounds** |

Then the guessing starts again from there.

**Does the answer get worse?** No. The helper only suggests; the large model decides every word. In our four tests with qwen4_fast, the text was exactly the same with and without the helper.

**How much faster is it?** That depends on how easy the text is to guess. Tokens per second with qwen4_fast on an RTX 3060:

| Text | Without | With the helper |
|---|---|---|
| prose | 88 | 145 |
| code | 88 | 226 |
| changing code that is already there | 87 | 313 |

(A token is a word or a piece of one.)

**There are several kinds of helpers:**

| Kind | How it guesses | Used here by |
|---|---|---|
| DFlash2 | a small separate model that guesses a whole group of words at once | qwen4_fast |
| EAGLE-3 | a small separate model that guesses one word after another | Veltra |
| MTP | a small extra part of the large model itself | Veltra |
| Looking up | no model at all: it finds the same passage earlier in the text and suggests what came next | qwen4_fast |

None of these was invented by us. They can be combined: looking up is made for text that repeats, and the small models can also guess new text.

The helper needs a little space on the card or in memory. You can switch it on and off:

| Engine | Helper on | Helper off |
|---|---|---|
| qwen4_fast | the default (`--mode hybrid`) | start with `--mode nospec` |
| Veltra | start with `--eagle3-draft <file>` | start with `--no-spec`, or send `"speculative": false` with a single request |

With Veltra the helper only steps in when the answer is not left to chance, that is at temperature 0. At other temperatures Veltra writes without it, at the speed of the rows without a helper.

## Your choice of engine

Every engine with a completions API can stand behind a tetnic as a proxy. The choice is yours.

What a proxy can't pass on is the work inside our own engine, [tetnic-vllm](https://github.com/DGUINAN/tetnic-vllm): our caching, our work on the conversation memory (KV cache) and on running many conversations in parallel, and our newer research. Those come only with our own engine.

**The most important difference is many people at once.** Engines built for top speed usually serve one conversation at a time, or only a few. qwen4_fast has one seat: while it answers one person, the others wait in line. That is fine for one person at home. For a family, a team or several agents working together, our own engine is the better choice.

We get excited when other open source solves an important problem, and we try to bring it in. That is what is happening with these two.

## Our own work

The engines are the work of others. What we add is the joining, and in places it's only convenience and good settings: making the engines fit for agents, letting them share pages and beginnings with our own engine, and fusing both into one service. Each piece has a short page, with what it is, how we did it, how to run it and how it becomes a first-class endpoint in a tetnic: **[our-work](our-work/README.md)**. The long versions are in **[plans](plans/README.md)**.

## Why they are here

1. **A closer bond with tetnic.** The engine and the tetnic understand each other: streaming, tools, stopping when somebody leaves, and waiting in line when the engine is busy.
2. **Getting ready for the next step.** Both are on their way into our own engine, [tetnic-vllm](https://github.com/DGUINAN/tetnic-vllm). There they gain what it already does, such as paged attention and many conversations at once, and processor and graphics card work on one model together.

## Who made them

Veltra was made by [MrRetslav](https://github.com/MrRetslav/veltra-public) and qwen4_fast by [chenwainuo](https://github.com/chenwainuo/qwen4_fast). The ideas and almost all of the code are theirs, and we are grateful for it. The speeds on the 3060 are their work too. Everything here is under the Apache 2.0 licence: both engines, our changes to Veltra (listed in [CHANGES.md](CHANGES.md)) and our own pages. Each engine keeps its own licence file and notices in its folder.
