<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/03-benchmarks.md) · [Previous: Perplexity](../18-evaluation/02-perplexity.md) · [Next: Build your own eval](../18-evaluation/04-build-your-eval.md)
<!-- /nav -->

# Benchmarks and how they mislead

## What you will learn

- How benchmarks measure a model with multiple-choice questions without it writing an answer.
- Length bias and correcting it by dividing by the number of tokens.
- Contamination: when test questions appear in the training data.

## The problem

You read that a model scored 85% on MMLU or HellaSwag. What does the number mean? How did they measure it? A small model cannot write "B" as an answer to a question, so how is it measured? And most important: did the model see the same questions while training on the internet? This lesson builds a small benchmark for our two models and answers all three questions.

## An everyday example

An oral exam for a child who cannot write yet: you read four endings to a sentence and watch which seems natural to them. You do not ask them to write; you measure which option they recognise most. But beware: a long option seems odd just because it is long.

## The idea in a picture

```mermaid
flowchart TB
    P["Sentence start"] --> A["Option 1"]
    P --> B["Option 2"]
    P --> C["Option 3"]
    P --> D["Option 4"]
    A & B & C & D --> S["Sum of log p per option"]
    S --> M["The highest is the model's answer"]
```

## Explanation

**Choosing by probability.** We put the start of the question, then compute the probability of each option after it: the sum of the log probabilities of its tokens one after another. The most probable option is the model's answer. This is how even a model that does not follow instructions is measured, and it is how tools such as lm-evaluation-harness handle most benchmarks.

**Length bias.** Every extra token adds a negative number to the sum, so long options lose just for their length. The common correction: divide the sum by the number of tokens, comparing the mean probability per token. Some divide by characters or bytes instead. Dividing is not always better, as it can favour a strange long option, so we measure both ways.

**Our benchmark.** We took 200 Arabic and 200 English sentences from the half reserved for testing. Each sentence was cut at a random word, and the options were the real next word plus three random words from other sentences in the same language. Chance gives 25%. This resembles completion benchmarks such as LAMBADA and HellaSwag, in a simpler form.

**Contamination.** Large models are trained on the internet, and benchmarks are published on the internet. If the model saw the question and its answer, its score measures memorisation. The usual check: look for sequences of several words that match between test questions and training data. We checked the first eight words of test sentences across the whole training text and found some: Wikipedia repeats phrases between articles even after removing duplicate pages. Their share is small and does not change the picture, but it shows contamination happens even when you try to prevent it.

## Work it out by hand

One start and two options. The first is one token with probability 0.05: $\ln 0.05 = -3.0$. The second is three tokens with probabilities 0.2, 0.5 and 0.6: the sum is $-1.61 - 0.69 - 0.51 = -2.81$. By sum the second wins narrowly. By mean: the first is $-3.0$ and the second $-0.94$, so the second wins widely. The two methods agree here, but had the second option's first token had probability 0.1, the first would win by sum and the second by mean.

## Try it in code

```python
import math

options = {"one rare token": [0.05], "three common tokens": [0.1, 0.5, 0.6]}
for name, probs in options.items():
    total = sum(math.log(p) for p in probs)
    print(f"{name:20} sum={total:.2f} mean={total / len(probs):.2f}")

def ngrams(text, n):
    words = text.split()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}

train_text = "the river flows north through the old city and reaches the sea after two hundred kilometres"
questions = ["the river flows north through the old city", "a new bridge crosses the river near the market"]
train_grams = ngrams(train_text, 5)
for q in questions:
    print(f"contaminated={bool(ngrams(q, 5) & train_grams)}: {q}")
```

```text
one rare token       sum=-3.00 mean=-3.00
three common tokens  sum=-3.51 mean=-1.17
contaminated=True: the river flows north through the old city
contaminated=False: a new bridge crosses the river near the market
```

Now our real benchmark on the 1M and 10M models, both ways, with a confidence interval explained in lesson six, and the contamination check:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained models and a graphics card -->
```python
import random, numpy as np
from pathlib import Path
from labs.llm.evaluate import bootstrap, pick
from labs.llm.finetune import sentences
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
_, test_sentences = sentences(tok, data)
rng, items = random.Random(0), []
for lang in ("ar", "en"):
    pool = [w for s in test_sentences[lang] for w in s.split()]
    for s in rng.sample(test_sentences[lang], 200):
        words = s.split()
        k = rng.randint(5, len(words) - 1)
        options = [words[k]] + rng.sample([w for w in pool if w != words[k]], 3)
        rng.shuffle(options)
        items.append((lang, " ".join(words[:k]), [" " + o for o in options], options.index(words[k])))

for size in ("1m", "10m"):
    model, _ = load(f"runs/{size}/best.pt", "cuda")
    for normalise in (False, True):
        hits = [int(pick(model, tok, p, c, normalise) == a) for _, p, c, a in items]
        by_lang = {l: np.mean([h for h, item in zip(hits, items) if item[0] == l]) for l in ("ar", "en")}
        low, high = bootstrap(hits)
        print(f"{size:3} {'mean' if normalise else 'sum ':4} accuracy={np.mean(hits):.3f} [{low:.3f}, {high:.3f}] ar={by_lang['ar']:.2f} en={by_lang['en']:.2f}")

train_text = tok.decode(np.fromfile(data / "train.bin", dtype=np.uint16).tolist())
for lang in ("ar", "en"):
    sample = random.Random(0).sample(test_sentences[lang], 200)
    found = sum(" ".join(s.split()[:8]) in train_text for s in sample)
    print(f"{lang}: test sentences whose first 8 words appear in training: {found} of 200")
```

```text
1m  sum  accuracy=0.468 [0.417, 0.515] ar=0.43 en=0.51
1m  mean accuracy=0.535 [0.487, 0.585] ar=0.47 en=0.60
10m sum  accuracy=0.615 [0.565, 0.660] ar=0.59 en=0.64
10m mean accuracy=0.662 [0.615, 0.710] ar=0.58 en=0.74
ar: test sentences whose first 8 words appear in training: 5 of 200
en: test sentences whose first 8 words appear in training: 6 of 200
```

Chance is 25%. The one-million model is clearly above it, and the ten-million model is higher still by more than both confidence intervals. Dividing by the number of tokens raised overall accuracy for both models, with most of the gain in English, while the ten-million model's Arabic barely changed. Contamination exists in a few sentences in both languages.

## Common mistakes

- **Comparing numbers measured with different settings.** Sum versus mean and the number of examples in the prompt change the number a lot.
- **Forgetting the space before the option.** The token " word" differs from "word", and the model learned the first.
- **Believing a number without a contamination check.**
- **A benchmark without a baseline.** 40% looks weak until you know chance is 25%.
- **Numbers without a confidence interval.** 200 questions give a margin of several points.

## Exercises

**1.** A five-option question. What is chance accuracy? And the accuracy of a model that always picks the shortest option, if the correct one is the shortest in 30% of questions?

<details>
<summary>Solution</summary>

Chance is 20%. The shortest-option model gets 30% without any understanding, which is why the benchmark's own biases must be checked.

</details>

**2.** Why do we cut the sentence at the fifth word at least?

<details>
<summary>Solution</summary>

So there is enough context to single out the correct word. After one or two words many words fit.

</details>

**3.** You find that 40% of a benchmark's questions appear verbatim in the training data. What do you do?

<details>
<summary>Solution</summary>

Measure accuracy on the clean questions alone and publish it beside the full number, or build new, unpublished questions.

</details>

## Summary

- Benchmarks pick the most probable option, so the model need not write.
- The sum is biased against long options, and the mean partly corrects it. Measure both.
- Check contamination with word sequences that match training.
- Our models: 1M then 10M above chance by a clear margin, with non-overlapping confidence intervals.

## References

1. Hendrycks et al. (2020), [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300)
2. Zellers et al. (2019), [HellaSwag: Can a Machine Really Finish Your Sentence?](https://arxiv.org/abs/1905.07830)
3. Paperno et al. (2016), [The LAMBADA dataset](https://arxiv.org/abs/1606.06031)
4. EleutherAI, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
5. Sainz et al. (2023), [NLP Evaluation in trouble: On the Need to Measure LLM Data Contamination](https://arxiv.org/abs/2310.18018)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/03-benchmarks.md) · [Previous: Perplexity](../18-evaluation/02-perplexity.md) · [Next: Build your own eval](../18-evaluation/04-build-your-eval.md)
<!-- /nav -->
