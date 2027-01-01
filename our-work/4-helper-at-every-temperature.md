# 4. The helper at every temperature

**In one sentence:** the helper model also works when answers are allowed to be lively, and the helper still has no influence on the text.

## What it is

A helper guesses the next words, and the large model checks them ([explained here](../README.md#the-helper-model)). At temperature 0 that's easy: there's exactly one right word. At higher temperatures the word is drawn by lot, and two draws rarely agree. That's why Veltra's EAGLE-3 helper pauses there.

## Our approach

**Helper and large model use the same dice.** For every place in the text, the throw is fixed beforehand from a seed. The large model chooses its word with this throw, and the helper guesses with the same one. If both think alike, they now arrive at the same word.

The check becomes simple again: equal or not equal. And the answer depends only on the seed and the large model, **not on whether a helper was there**. The words are drawn with exactly the probabilities the model gives them. The method behind it is known as the Gumbel-max trick, and sharing the dice between two models isn't our invention either. Our part is bringing it into this engine.

## What we measured

Two questions at temperature 0.6 and top-p 0.95, on a Xeon that was busy with other work at the time:

| | Without | With the same dice |
|---|---|---|
| Tokens per second | 8.0 and 7.3 | **11.3 and 8.5** |
| Guesses accepted | 24 and 8 | 174 and 69 |

The answer for a given seed was the same with and without the helper. At temperature 0 nothing changed, byte for byte. Two questions are a beginning, not proof for every kind of text.

## How to run it

**It isn't in this repository yet.** It will come as a switch that's off by default. Until then: for work with tools and code, temperature 0 is a good choice, and the helper runs at full speed there.

## On the way to a first-class endpoint

In our engine, choosing words is done in one place for all models. That's where the shared dice belong, as a choice for each question. Then every helper gains from it, on graphics cards too. Before that we test with many more questions, and count whether the words really come as often as they should.
