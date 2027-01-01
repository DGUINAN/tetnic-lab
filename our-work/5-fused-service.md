# 5. One fused service

**In one sentence:** qwen4_fast and Veltra become one program that uses whatever a computer has: processor, graphics card, or both.

**State: designed, not built yet.** There is nothing to run here so far. The full [design](../plans/fused-service/DESIGN.md) and the [engineering plan](../plans/fused-service/ENGINEERING-PLAN.md) are open.

## What it is

qwen4_fast is at home on graphics cards, Veltra on processors. qwen4_fast can already let the processor compute part of the experts. What's missing is one program for every computer, room for better weights on a small card, and a place for more than one person.

## Our approach

- **One door** for the tetnic: questions, streaming, tools, a fair line, a key.
- **One model file**, the ordinary GGUF, and every expert only once in the main memory.
- **One expert store.** Experts that are used often lie on the card. The processor computes the others where they lie, at the same time.
- **The same numbers on both sides.** That's the first test, before anything is made fast. Where an expert lies may change the speed, never the text.
- **Our page core** looks after the conversations from the beginning.

## The order of work

1. Compare both engines fairly, with the same weights.
2. One file, one expert store, equal numbers on card and processor.
3. A first version for the processor only. This is the first one you can use.
4. The graphics card, then both together.
5. Several people, and the helper models.

## How to run it

Not yet. Today you choose: with a 12 GB NVIDIA card [qwen4_fast](../README.md#1a-qwen4_fast), without one [Veltra](../README.md#1b-veltra).

## On the way to a first-class endpoint

The fused service is built on the same interface and the same page core as our own engine. When it has proven itself, the kernels and the expert store move over as they are, and only the door stays behind. So each part is written once.
