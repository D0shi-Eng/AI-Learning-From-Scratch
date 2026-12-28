<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/02-perplexity.md) · [Previous: Why evaluation matters more than training](../18-evaluation/01-why-evaluate.md) · [Next: Benchmarks and how they mislead](../18-evaluation/03-benchmarks.md)
<!-- /nav -->

# Perplexity

## What you will learn

- Perplexity: the meaning of e raised to the loss.
- Why perplexity cannot be compared between models with different vocabularies.
- Bits per character: a metric that does not depend on how text is split.

## The problem

The ten-million model's loss is 3.94 on Arabic and 3.06 on English. Does that mean it is better at English? And if you read that another model has a loss of 2.5, is it better than ours? In both cases: not necessarily. The loss is per token, and a token's length differs between languages and between tokenizers. This lesson turns the loss into numbers with a comparable meaning.

## An everyday example

Two players guess a word. The first guesses the next letter, the second the next syllable. The second misses more per guess because there are more choices, but needs fewer guesses to finish the word. To compare them fairly, count errors per word, not per guess.

## The idea in a picture

```mermaid
flowchart TB
    L["Loss per token"] -->|"e^L"| P["Perplexity"]
    L -->|"÷ ln 2"| B["Bits per token"]
    B -->|"÷ chars per token"| C["Bits per character"]
```

## Explanation

**Perplexity.** The loss is the mean of $-\ln p$ for the correct token. The perplexity is $e^{L}$. If the model spread its probability evenly over $k$ tokens, the correct one among them, its loss would be $\ln k$ and its perplexity exactly $k$. So we read perplexity as: it is as if the model hesitated at each position between this many equal choices. A model guessing randomly among 8192 tokens has a perplexity of 8192.

**The comparison problem.** Perplexity is per token. If a tokenizer cuts text into longer tokens, each token is harder to guess, so perplexity is higher, even if the model is better over the whole text. If it cuts text into characters, perplexity is very small because each character is relatively easy. So compare perplexity only between models using the same tokenizer on the same text, as we compared 1M and 10M.

**Bits per character.** We convert the loss to bits by dividing by $\ln 2$, then divide by the average number of characters per token. The result: how many bits the model needs to encode each character of the text. This number does not depend on the splitting, so it can be compared between different models, and it is tied directly to compression: a model needing two bits per character can compress text to a quarter of its size at eight bits per character.

**Across languages.** Even bits per character do not compare the two languages directly: an Arabic letter carries more information than an English one because short vowels are not written, and Arabic words are shorter. But it compares the model's progress in each language, and compares two models in the same language however differently they split text.

## Work it out by hand

Our model's loss on Arabic is 3.94. The perplexity is $e^{3.94} = 51$: as if it hesitated among 51 tokens at each position, out of 8192. In bits: $3.94 / 0.693 = 5.68$ bits per token. An Arabic token in our tokenizer is 3.0 characters on average, so the result is $5.68 / 3.0 = 1.89$ bits per character.

## Try it in code

```python
import math
from labs.llm.evaluate import bits_per_char, perplexity

print("uniform over 8192 tokens:", round(perplexity(math.log(8192))))
probabilities = [0.5, 0.25, 0.1, 0.4]
loss = -sum(math.log(p) for p in probabilities) / len(probabilities)
print(f"loss={loss:.3f} perplexity={perplexity(loss):.2f}")

# the same text split two ways: each model gives the whole text the same probability 2^-40
text_bits, chars = 40, 20
for name, tokens in (("long tokens", 5), ("short tokens", 20)):
    loss = text_bits * math.log(2) / tokens
    print(f"{name:12} loss per token={loss:.2f} perplexity={perplexity(loss):6.1f} bits per char={bits_per_char(loss, chars / tokens):.2f}")
```

```text
uniform over 8192 tokens: 8192
loss=1.325 perplexity=3.76
long tokens  loss per token=5.55 perplexity= 256.0 bits per char=2.00
short tokens loss per token=1.39 perplexity=   4.0 bits per char=2.00
```

Both models gave the text the same probability, yet perplexity differs 64-fold between the two splits. Bits per character are equal, which is correct. Now our two real models:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained models and a graphics card -->
```python
import numpy as np
from pathlib import Path
from labs.llm.evaluate import bits_per_char, perplexity
from labs.llm.report import language_losses, load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
chars = {}
for lang in ("ar", "en"):
    ids = np.fromfile(data / f"valid_{lang}.bin", dtype=np.uint16)
    chars[lang] = len(tok.decode(ids.tolist())) / len(ids)
print("characters per token:", {k: round(v, 2) for k, v in chars.items()})
for size in ("1m", "10m"):
    model, _ = load(f"runs/{size}/best.pt", "cuda")
    for lang, loss in language_losses(model, data, "cuda").items():
        print(f"{size:3} {lang}: loss={loss:.3f} perplexity={perplexity(loss):6.1f} bits per char={bits_per_char(loss, chars[lang]):.2f}")
```

```text
characters per token: {'ar': 3.0, 'en': 3.29}
1m  ar: loss=5.104 perplexity= 164.7 bits per char=2.45
1m  en: loss=4.230 perplexity=  68.7 bits per char=1.85
10m ar: loss=3.941 perplexity=  51.5 bits per char=1.89
10m en: loss=3.064 perplexity=  21.4 bits per char=1.34
```

The ten-million model cut perplexity to about a third in both languages. Bits per character show that Arabic is harder for it even after removing the effect of splitting, which is expected: its text in training is less than a third of the English. For comparison, the best large models reach under one bit per character in English.

## Common mistakes

- **Comparing perplexity across different tokenizers.** Use bits per character.
- **Mixing up ln and log2.** The loss in PyTorch uses the natural logarithm.
- **Computing perplexity over every token including padding.** Padding must be excluded.
- **A very low perplexity on validation text.** Usually a leak from training.
- **Judging task ability from perplexity alone.**

## Exercises

**1.** A loss of 3.06 on English with 3.29 characters per token. Compute the perplexity and bits per character.

<details>
<summary>Solution</summary>

Perplexity $e^{3.06} = 21.3$. Bits $3.06 / 0.693 / 3.29 = 1.34$ bits per character.

</details>

**2.** What is the perplexity of a model that always gives the correct token a probability of 1?

<details>
<summary>Solution</summary>

The loss is zero and the perplexity $e^0 = 1$: no hesitation at all. That is the lower bound.

</details>

**3.** Model A has a perplexity of 20 with a 32k vocabulary, and model B 12 with 8k. Which is better?

<details>
<summary>Solution</summary>

You cannot tell. Compute bits per character for each on the same text.

</details>

## Summary

- Perplexity $e^L$: the number of equal choices the model hesitates between.
- Compare perplexity only with one tokenizer and one text.
- Bits per character $= L / \ln 2 /$ characters per token, independent of splitting.
- Our model: 1.89 bits per Arabic character and 1.34 per English one.

## References

1. Jurafsky & Martin, [Speech and Language Processing, chapter 3: N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/)
2. Gao et al. (2020), [The Pile: An 800GB Dataset of Diverse Text](https://arxiv.org/abs/2101.00027)
3. Delétang et al. (2023), [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/02-perplexity.md) · [Previous: Why evaluation matters more than training](../18-evaluation/01-why-evaluate.md) · [Next: Benchmarks and how they mislead](../18-evaluation/03-benchmarks.md)
<!-- /nav -->
