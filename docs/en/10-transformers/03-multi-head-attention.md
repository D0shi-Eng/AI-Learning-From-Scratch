<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/03-multi-head-attention.md) · [Previous: Self-attention by hand](../10-transformers/02-self-attention.md) · [Next: Positional encoding and RoPE](../10-transformers/04-positional-encoding.md)
<!-- /nav -->

# Multi-head attention

## What you will learn

- Why we use several attention heads instead of one.
- How we split the width across heads without adding parameters.
- What the heads of our trained model actually learned.

## The problem

A single attention head gives each word one row of weights: one average. But a word needs different things at once. A verb needs its subject to agree in number, needs the previous word to complete the phrase, and needs the paragraph's topic. One average mixes all of these. The solution: several heads, each with its own weights.

## An everyday example

A committee assessing a project: an engineer looks at the design, an accountant at the cost, a lawyer at the contracts. Each reads the same file but focuses on something different, then the committee combines their views into one decision. If one person read it trying to attend to everything, details would get lost.

## The idea in a picture

```mermaid
flowchart TB
    X["X: width 320"] --> H1["Head 1: 64"]
    X --> H2["Head 2: 64"]
    X --> H3["..."]
    X --> H5["Head 5: 64"]
    H1 --> C["Concatenate: 320"]
    H2 --> C
    H3 --> C
    H5 --> C
    C --> O["Output projection W_O"]
```

## Explanation

**Splitting.** In our model the width is 320 and there are 5 heads. We compute $Q$, $K$ and $V$ at width 320 as for a single head, then split each vector into 5 pieces of length 64. Each head computes attention on its own pieces, with its own weight matrix. Then we concatenate the five heads' outputs to get back to 320, and multiply by an output matrix $W_O$ that mixes them.

**Cost.** The number of parameters does not change with the number of heads: $W_Q$, $W_K$, $W_V$ and $W_O$ are each $320 \times 320$ however we split them. What changes is that we have 5 attention weight matrices instead of one. More heads mean more patterns, but each head works in a narrower space.

**In code.** We reshape from (batch, length, width) to (batch, heads, length, head width), so one matrix multiplication computes all heads together. This is what `labs/llm/model.py` does in two lines, then it calls `F.scaled_dot_product_attention`, which fuses the multiplication, softmax and mask into one fast operation.

**Specialisation.** We do not tell any head what to do. Specialisation emerges from training. The best-known patterns observed in real models: a head that attends to the previous word, and "induction" heads that look for an earlier occurrence of the current token and copy what followed it. We will see the first in our model.

## Work it out by hand

A model with width 320 and 5 heads: head width $320 / 5 = 64$. The parameters of $W_Q, W_K, W_V$ together: $3 \times 320 \times 320 = 307{,}200$, plus $960$ biases. And $W_O$: $320 \times 320 + 320 = 102{,}720$. The total is $410{,}880$ per attention layer, whether there are 1, 5 or 10 heads.

## Try it in code

```python
import math
import torch
from torch.nn import functional as F
from labs.llm.model import Attention, Config

torch.manual_seed(0)
config = Config(width=320, heads=5)
attention = Attention(config).eval()
x = torch.randn(2, 10, 320)

def by_hand(x, heads):
    batch, length, width = x.shape
    q, k, v = attention.qkv(x).split(width, dim=2)
    q, k, v = (t.view(batch, length, heads, -1).transpose(1, 2) for t in (q, k, v))   # (batch, heads, length, 64)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    future = torch.ones(length, length, dtype=torch.bool).triu(1)
    weights = scores.masked_fill(future, float("-inf")).softmax(-1)
    return attention.out((weights @ v).transpose(1, 2).reshape(batch, length, width)), weights

with torch.no_grad():
    mine, weights = by_hand(x, 5)
    print("weights shape (batch, heads, length, length):", tuple(weights.shape))
    print("hand-written equals labs Attention:", torch.allclose(mine, attention(x), atol=1e-5))
    print("heads disagree with each other:", not torch.allclose(weights[:, 0], weights[:, 1]))
print("parameters:", sum(p.numel() for p in attention.parameters()))
for heads in (1, 5, 10):
    print(f"{heads:2} heads -> head width {320 // heads:3}, parameters {sum(p.numel() for p in Attention(Config(width=320, heads=heads)).parameters())}")
```

```text
weights shape (batch, heads, length, length): (2, 5, 10, 10)
hand-written equals labs Attention: True
heads disagree with each other: True
parameters: 410880
 1 heads -> head width 320, parameters 410880
 5 heads -> head width  64, parameters 410880
10 heads -> head width  32, parameters 410880
```

The hand-written code matches the lab module to the fifth decimal, and the parameter count stays fixed however the heads change. Now we ask the trained ten-million model: on 256 tokens of Wikipedia, how much of its attention does each head put on the immediately previous token, and what is the average distance it looks back?

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and the Wikipedia files on the author's machine -->
```python
from pathlib import Path
from labs.llm.corpus import clean, read_parquet
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
model, _ = load("runs/10m/best.pt", "cpu")
text = " ".join(clean(t) for _, t in read_parquet(Path("datasets/wikipedia/20231101.simple-train-00000-of-00001.parquet"), 20000))
tokens = torch.tensor([tokenizer.encode(text)[:256]])
def head_weights(module, x):
    batch, length, width = x.shape
    q, k, _ = module.qkv(x).split(width, dim=2)
    q, k = (t.view(batch, length, module.heads, -1).transpose(1, 2) for t in (q, k))
    future = torch.ones(length, length, dtype=torch.bool).triu(1)
    return (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).masked_fill(future, float("-inf")).softmax(-1)[0]

maps = []
for block in model.blocks:
    block.attention.register_forward_hook(lambda module, inputs, output: maps.append(head_weights(module, inputs[0])))
with torch.no_grad():
    model(tokens)
position = torch.arange(256)
distance = (position[:, None] - position[None, :]).float()
for layer in (0, 2, 5):
    row = []
    for head in range(5):
        w = maps[layer][head]
        previous = w[position[1:], position[1:] - 1].mean().item()
        row.append(f"{previous:.2f}/{(w * distance).sum(1).mean().item():3.0f}")
    print(f"layer {layer}: previous-token share / mean distance per head: {row}")
```

```text
layer 0: previous-token share / mean distance per head: ['0.06/ 23', '0.02/ 67', '0.59/ 10', '0.02/ 66', '0.02/ 49']
layer 2: previous-token share / mean distance per head: ['0.13/  6', '0.03/ 28', '0.83/  1', '0.21/  3', '0.06/ 12']
layer 5: previous-token share / mean distance per head: ['0.21/ 11', '0.06/ 26', '0.12/ 19', '0.13/ 10', '0.04/ 30']
```

Each head took a different role without being asked. The third head in the third layer puts most of its attention on the immediately previous token, with a mean distance of one token: the "previous token" head known from large models. Other heads in the same layer look dozens of tokens back, gathering the paragraph's context. This is what a single head cannot do.

## Common mistakes

- **A width not divisible by the number of heads.** 320 over 6 is not an integer.
- **Forgetting `transpose` before `reshape` when merging heads.** It mixes head pieces with no visible error.
- **Thinking more heads means more parameters.** The count is fixed.
- **Too many heads with a small width.** A head of width 8 cannot represent rich relations.
- **Judging a head's role from one sentence.** Measure on lots of text.

## Exercises

**1.** Width 768 and 12 heads. What is the head width?

<details>
<summary>Solution</summary>

$768 / 12 = 64$.

</details>

**2.** How many attention weight matrices does a model with 6 layers and 5 heads produce per sentence?

<details>
<summary>Solution</summary>

$6 \times 5 = 30$ matrices, each of size (length × length).

</details>

**3.** Why do we need $W_O$ after concatenation?

<details>
<summary>Solution</summary>

Because concatenation places the heads' outputs side by side without interaction; $W_O$ mixes them so each head's information affects every output dimension.

</details>

## Summary

- Several heads mean several attention patterns in the same layer.
- We split the width across heads, so parameters do not grow.
- Our hand-written code matches `labs/llm/model.py`.
- We measured a previous-token head and long-context heads in our model.

## References

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Voita et al. (2019), [Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned](https://arxiv.org/abs/1905.09418)
3. Olsson et al. (2022), [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/03-multi-head-attention.md) · [Previous: Self-attention by hand](../10-transformers/02-self-attention.md) · [Next: Positional encoding and RoPE](../10-transformers/04-positional-encoding.md)
<!-- /nav -->
