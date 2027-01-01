# 2. An engine an agent can work with

**In one sentence:** we taught Veltra's server what an AI agent needs for a day's work.

## What it is

A fast engine isn't enough for an agent. It calls tools, reads long conversations and has to know when an answer is finished. In the original server, tools weren't passed on to the model, and the agent told stories about calling a tool instead of calling it.

## Our approach

- **Tools** go into the question the way the model learned them, and its calls come back in the usual OpenAI form.
- **The model's own chat template decides**, the one inside the model file. If that file carries something that isn't a template, the server refuses to start with it instead of guessing.
- **Thinking and answer are kept apart** (`--split-reasoning`), so nobody mistakes one for the other.
- **Long conversations:** up to 1,048,576 tokens instead of 32,768, as far as the memory lasts. The EAGLE-3 helper keeps working past 40,000.
- **Limits by the owner:** longest answer, and the usual temperature.

## What we measured

| | Before | After |
|---|---|---|
| Valid tool calls in our test, first with a general template, then with the model's own | 10 of 12 | **12 of 12** |
| An agent repeating itself in a loop | happened | gone in our test |
| Speed with both helpers, Ryzen 9 5900HX, 8 cores | 20.3 tokens/s (EAGLE-3 only) | 23.2 tokens/s (with MTP, and threads on real cores) |

One of our agents has been living on this engine since December 2026.

## How to run it

Build it and convert the model as described on the [main page](../README.md). Fetch the helper from its authors:

```bash
curl -L -o engines/veltra/models/qwen4_eagle3.e3 \
  https://huggingface.co/mrretslav/veltra-qwen4-35b-a3b-eagle3-v5/resolve/main/qwen4_eagle3_v5_d_v32768_i2560.e3
```

Then, from the main folder of this repository:

```bash
start/veltra.sh engines/veltra/models/qwen4-35b-a3b.vlt
start/check.sh http://127.0.0.1:8131
```

The first line starts it with fitting settings, the second asks for an answer, a stream and a tool call. To start it with the computer, adapt [start/veltra.service](../start/veltra.service). After that, tell your tetnic the address, as on the main page.

What the script sets, and why:

- `--threads`: the number of real cores.
- `--mtp --adaptive-draft` made our Ryzen faster, and a Xeon with the memory split **slower** (15.3 instead of 17.1 tokens/s). So the script leaves them out there. `MTP=on` or `MTP=off` decides it by hand.
- We don't use the `--apex` settings. They leave out part of the model.
- Our own engine also sets tuning values like those in [Veltra's README](../engines/veltra/README.md), so your speed may differ.
- One person at a time; the others wait.

## On the way to a first-class endpoint

In our own engine all this is already there for every model: tools, templates, limits, and keys for each person. So this server isn't moved over. What stays are its tests. Every engine we bring in has to pass the same twelve tool calls.
