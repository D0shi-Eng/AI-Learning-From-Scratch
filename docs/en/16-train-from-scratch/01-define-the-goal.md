<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/01-define-the-goal.md) · [Previous: Generated content and detecting it](../12-generative-ai/07-generated-content-ethics.md) · [Next: Collect a corpus](../16-train-from-scratch/02-collect-a-corpus.md)
<!-- /nav -->

# Define your model's goal

## What you will learn

- Writing your model's goal in one sentence that can be measured.
- Working out the model size, the amount of data and the time before you write a single line.
- Knowing what a small model can and cannot do.

## The problem

This module starts a complete project: a language model you train yourself from scratch on Arabic and English text, in two sizes, one million parameters and then ten million. Most projects of this kind fail before the first training step, because their owner started with the code and never said what they wanted. They train for days and then cannot tell whether it worked, or find out after a week that the data is not enough, or that the card's memory does not fit. This lesson prevents that with one page you write before anything else.

## An everyday example

An engineer does not start a bridge by pouring concrete. They start with questions: how many cars will cross it, what is the maximum load, how much money and time are there? Then they calculate, then draw, then build. If the calculation shows that the money is not enough, they change the design on paper, which is far cheaper than changing it after the foundations are poured. Training a model is the same: the paper calculation takes an hour, and the mistake it reveals can save you a week of card time.

## The idea in a picture

```mermaid
flowchart LR
    G["Goal: what and for whom?"] --> M["Metric: how do I know it worked?"]
    M --> B["Budget: data, memory, time"]
    B --> S["Size: number of parameters"]
    S -->|"Does not fit?"| G
```

## Explanation

**Start with the goal sentence.** A good sentence says what the model will do, on which texts, and how you will measure success. A bad one: "a smart model that understands Arabic". A good one: "a model that continues Arabic and English sentences from Wikipedia, whose loss on unseen text is clearly below a bigram model's". The first can neither fail nor succeed. The second has a number to measure.

**Choose the metric before training.** Our main metric is the validation loss: the mean cross-entropy of the next token on text the model never trained on. We will compare it with two baselines. The first is uniform guessing, whose loss is $\ln V$ where $V$ is the vocabulary size. The second is a bigram model that knows only the previous token, like the one you built at the start of the path. If the transformer does not beat the bigram, something is wrong, however nice its sentences look.

**Count the parameters.** In the transformer we will write, each layer holds about $12d^2$ parameters, where $d$ is the width: $4d^2$ for attention and $8d^2$ for the feed-forward network. Add the token table $V \times d$, which we use for both input and output. The total is about $12Ld^2 + Vd$, where $L$ is the number of layers.

**Count the data.** The Chinchilla paper found that the best use of a fixed compute budget comes at about 20 training tokens per parameter. This is a rule of thumb, not a law, but it gives you a starting point: a 10M model needs about 200 million tokens. If your data is smaller you have two options: a smaller model, or repeating the data several times, which helps up to about four times and then gives less.

**Count the compute.** Training a model with $N$ parameters on $D$ tokens takes about $6ND$ operations: two for the forward pass and four for the backward. Divide that by what your card actually achieves per second, not by the figure in its specification, because small models do not keep the whole card busy. We will measure that figure in the training lesson.

**Know a small model's limits.** A ten-million-parameter model will learn spelling, word shapes and some common phrases, and will write sentences that look right at the start. It will not answer questions, will not know facts reliably and will not follow instructions. That is not failure. The point of the project is to understand every part by hand and to watch the loss improve with size and data. The same tools are the ones used for large models.

**Write the project sheet.** In one file: the goal sentence, the metric and the two baselines, the data with its licence and size, the model size, the expected memory and time, and what you will do if memory does not fit. You will return to this sheet in every lesson of the module.

## Work it out by hand

Our larger model: $V = 8192$, $d = 320$, $L = 6$.

$$12 \times 6 \times 320^2 = 7{,}372{,}800 \qquad 8192 \times 320 = 2{,}621{,}440$$

The total is about 10 million. The data by Chinchilla: $20 \times 10^7 = 2 \times 10^8$ tokens. The compute: $6 \times 10^7 \times 2 \times 10^8 = 1.2 \times 10^{16}$ operations. The uniform guessing baseline: $\ln 8192 = 9.01$.

## Try it in code

Now we count from the model itself instead of the approximate formula. The model lives in `labs/llm/model.py`, and we will write it line by line in lesson seven.

```python
import math
from labs.llm.model import GPT, SIZES

for name, config in SIZES.items():
    n = GPT(config).count()
    formula = 12 * config.layers * config.width ** 2 + config.vocab * config.width
    tokens = 20 * n
    print(f"{name:>3}: parameters={n:,} formula={formula:,} chinchilla tokens={tokens / 1e6:.0f}M compute={6 * n * tokens:.1e}")
print(f"uniform guessing loss = ln {SIZES['10m'].vocab} = {math.log(SIZES['10m'].vocab):.2f}")
```

```text
 1m: parameters=977,120 formula=962,560 chinchilla tokens=20M compute=1.1e+14
10m: parameters=10,101,760 formula=9,994,240 chinchilla tokens=202M compute=1.2e+16
uniform guessing loss = ln 8192 = 9.01
```

The formula is very close. The small gap comes from biases, normalisation layers and the position table. Notice that the token table takes about two thirds of the 1M model, because the width is small and the vocabulary is large. That is why we do not shrink the vocabulary much for small models.

## Common mistakes

- **Starting with code before the goal sentence.** You will not know when to stop.
- **Judging success by reading generated sentences.** The eye is fooled. Loss on unseen data is not.
- **Forgetting the baseline.** A loss of 4.5 means nothing until you compare it with the bigram.
- **Working out the time from the card's specification.** Small models use a small part of it.
- **A model bigger than the data.** Ten million parameters on a million tokens will memorise the text and not learn.

## Exercises

**1.** Write a measurable goal sentence for a model that continues Arabic cooking recipes.

<details>
<summary>Solution</summary>

For example: "a model that continues Arabic recipes, whose loss on 500 held-out recipes is at least 0.5 below the bigram's, and which names an ingredient that appears in the recipe in 8 of 10 completions checked by a person".

</details>

**2.** A model has $d = 512$, $L = 8$ and $V = 16000$. About how many parameters, and how many tokens does it need by Chinchilla?

<details>
<summary>Solution</summary>

$12 \times 8 \times 512^2 = 25.2$ million, and $16000 \times 512 = 8.2$ million, so about 33 million in total. The data is about 670 million tokens.

</details>

**3.** You have only 50 million tokens. Which size do you choose?

<details>
<summary>Solution</summary>

By the rule, about 2.5 million parameters. If you repeat the data four times (200 million training tokens) you can go up to about 10 million, while watching the gap between training and validation loss.

</details>

## Summary

- The goal sentence names the task, the data and the way of measuring.
- Parameters are about $12Ld^2 + Vd$, data about 20 tokens per parameter, compute about $6ND$.
- Always compare with uniform guessing and with the bigram.
- A small model learns the shape of a language, not its knowledge.

## References

1. Hoffmann et al. (2022), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
2. Kaplan et al. (2020), [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
3. Muennighoff et al. (2023), [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/01-define-the-goal.md) · [Previous: Generated content and detecting it](../12-generative-ai/07-generated-content-ethics.md) · [Next: Collect a corpus](../16-train-from-scratch/02-collect-a-corpus.md)
<!-- /nav -->
