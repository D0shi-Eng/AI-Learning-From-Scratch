<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/02-sampling-and-temperature.md) · [Previous: What is a large language model?](../11-llms/01-what-is-an-llm.md) · [Next: The context window](../11-llms/03-context-window.md)
<!-- /nav -->

# Temperature and sampling

## What you will learn

- How we choose the next token from the distribution: greedy and sampling.
- Temperature, top-k and top-p, and what each does to the distribution.
- The effect of temperature on our model's text, measured.

## The problem

The model gives probabilities, not a word. If we always pick the highest, the text becomes dull and falls into repetition loops. If we sample from the whole distribution, we may pick a silly rare token from thousands of low-probability tokens, and the text degrades. The selection method changes the output a lot without any change to the model.

## An everyday example

A cook choosing spices: if they always used only salt and pepper, all their dishes would be alike. If they grabbed any jar from the shelf at random, they might put cinnamon in the fish. A good cook chooses among the best few suitable options, with a little adventure.

## The idea in a picture

```mermaid
flowchart TB
    L["Logits"] --> T["÷ temperature T"]
    T --> K["Top-k: keep the top k"]
    K --> P["Top-p: keep the smallest set summing to p"]
    P --> S["softmax then sample"]
```

## Explanation

**Temperature.** We divide the logits by $T$ before softmax. $T < 1$ magnifies differences so the distribution becomes sharper, and in the limit $T \to 0$ it becomes greedy choice. $T > 1$ shrinks differences so the distribution approaches uniform. $T = 1$ is the distribution the model learned, as is.

**Top-k.** We keep the top $k$ tokens and set the rest to $-\infty$, then renormalise. This cuts the long tail of silly tokens. The problem is that $k$ is fixed: sometimes there is only one sensible option, sometimes a hundred.

**Top-p (nucleus sampling).** We sort tokens in descending order and keep the smallest set whose probabilities sum to $p$, such as 0.9. If the model is confident, the set is small; if it hesitates, it grows. This adapts to the situation, which is why it is the most common. Another modern method is min-p: keep every token whose probability exceeds a fraction of the top token's probability.

**When to use which?** For programming, maths and extraction we want precision: low or zero temperature. For creative writing and brainstorming we want variety: a temperature around 0.8 to 1 with top-p. Zero temperature gives the same result every time, which is useful for tests and evaluation.

## Work it out by hand

Two logits $[2, 1]$. At $T = 1$: $e^2 = 7.39$ and $e^1 = 2.72$, so the probabilities are $0.73$ and $0.27$. At $T = 0.5$ the logits become $[4, 2]$: $54.6$ and $7.39$, so $0.88$ and $0.12$. At $T = 2$ they become $[1, 0.5]$: $2.72$ and $1.65$, so $0.62$ and $0.38$.

## Try it in code

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
tokens = ["coffee", "tea", "milk", "juice", "water", "soup", "ink", "sand"]
logits = np.array([3.0, 2.5, 1.5, 1.0, 0.8, -1.0, -3.0, -4.0])

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

for T in (0.5, 1.0, 2.0):
    p = softmax(logits / T)
    print(f"T={T}: {p}  top token share {p[0]:.2f}")

def top_k(p, k):
    keep = np.zeros_like(p)
    best = np.argsort(-p)[:k]
    keep[best] = p[best]
    return keep / keep.sum()

def top_p(p, threshold):
    order = np.argsort(-p)
    cumulative = np.cumsum(p[order])
    count = np.searchsorted(cumulative, threshold) + 1      # the smallest set reaching the threshold
    keep = np.zeros_like(p)
    keep[order[:count]] = p[order[:count]]
    return keep / keep.sum()

p = softmax(logits)
print("top-k=3 keeps:", [t for t, q in zip(tokens, top_k(p, 3)) if q > 0])
print("top-p=0.9 keeps:", [t for t, q in zip(tokens, top_p(p, 0.9)) if q > 0])
confident = softmax(np.array([8.0, 2.0, 1.0, 0.5, 0.0, -1.0, -3.0, -4.0]))
print("top-p=0.9 when the model is confident keeps:", [t for t, q in zip(tokens, top_p(confident, 0.9)) if q > 0])

rng = np.random.default_rng(0)
for T in (0.5, 1.0, 2.0):
    picks = rng.choice(tokens, size=1000, p=softmax(logits / T))
    print(f"T={T}: 1000 samples, odd choices (soup/ink/sand): {np.isin(picks, ['soup', 'ink', 'sand']).sum()}")
```

```text
T=0.5: [0.69  0.254 0.034 0.013 0.008 0.    0.    0.   ]  top token share 0.69
T=1.0: [0.477 0.289 0.106 0.065 0.053 0.009 0.001 0.   ]  top token share 0.48
T=2.0: [0.316 0.246 0.149 0.116 0.105 0.043 0.016 0.01 ]  top token share 0.32
top-k=3 keeps: ['coffee', 'tea', 'milk']
top-p=0.9 keeps: ['coffee', 'tea', 'milk', 'juice']
top-p=0.9 when the model is confident keeps: ['coffee']
T=0.5: 1000 samples, odd choices (soup/ink/sand): 0
T=1.0: 1000 samples, odd choices (soup/ink/sand): 11
T=2.0: 1000 samples, odd choices (soup/ink/sand): 58
```

Low temperature gives the top token most of the probability, high temperature spreads it. Top-k always kept three, while top-p kept four when the model hesitated and only one when it was confident. The last count shows the danger: at temperature 2, we chose "soup", "ink" or "sand" as a drink 58 times out of a thousand, and never at 0.5. Now on our real model, we continue "The city of" at three temperatures:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model on the author's machine -->
```python
import torch
from pathlib import Path
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
llm, _ = load("runs/10m/best.pt", "cpu")
prompt = torch.tensor([tokenizer.encode("The city of")])
for T in (0.3, 1.0, 1.5):
    out = llm.generate(prompt, 40, temperature=T, generator=torch.Generator().manual_seed(0))[0, prompt.shape[1]:].tolist()
    print(f"T={T}: distinct tokens {len(set(out)) / len(out):.0%} | {tokenizer.decode(out)[:110]!r}")
```

```text
T=0.3: distinct tokens 55% | ' Santa Cruz de Agua, is the capital of the province of Santa Cruz de Agua.\nThe city is on the border'
T=1.0: distinct tokens 80% | ' Montenegro, where the islands of Pedig officially officially became a part of the Russian Empire. It was know'
T=1.5: distinct tokens 98% | ' Montenegro language. It has rich people living in officially about 23.6 millionirrit receiving administrative'
```

At 0.3 the text is coherent but repeats itself, and only about half its tokens are distinct. At 1.0 it is more varied and still readable. At 1.5 almost every token is new, and the text collapses into a meaningless mixture with Arabic letters inside an English sentence. The same model in all three cases; the whole difference is the selection method.

## Common mistakes

- **High temperature for code or arithmetic.** One wrong token ruins the answer.
- **Zero temperature for creative writing.** Dull text and repetition.
- **Thinking temperature makes the model "smarter" or "dumber".** It changes only the selection, not the knowledge.
- **Combining a small top-k with a small top-p without understanding.** It can turn into greedy choice.
- **Comparing two models with different sampling settings.** Fix the settings and the seed.

## Exercises

**1.** Compute the probabilities of logits $[1, 0]$ at $T = 0.25$.

<details>
<summary>Solution</summary>

They become $[4, 0]$: $e^4 = 54.6$, so $54.6 / 55.6 = 0.98$ and $0.02$.

</details>

**2.** Sorted probabilities $[0.5, 0.3, 0.1, 0.06, 0.04]$. What does top-p = 0.85 keep?

<details>
<summary>Solution</summary>

The cumulative sums are 0.5, 0.8, 0.9: we need three tokens to pass 0.85.

</details>

**3.** Why is top-p usually better than top-k?

<details>
<summary>Solution</summary>

Because it adapts to the model's confidence: a small set when it is confident, a large one when there are many sensible options.

</details>

## Summary

- Greedy choice is fixed and dull; full sampling is risky.
- Temperature sharpens or flattens the distribution.
- Top-k cuts a fixed number, top-p adapts to confidence.
- We measured: temperature 1.5 turns our model's text into a meaningless mixture.

## References

1. Holtzman et al. (2019), [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)
2. Fan, Lewis & Dauphin (2018), [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833)
3. Nguyen et al. (2024), [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/02-sampling-and-temperature.md) · [Previous: What is a large language model?](../11-llms/01-what-is-an-llm.md) · [Next: The context window](../11-llms/03-context-window.md)
<!-- /nav -->
