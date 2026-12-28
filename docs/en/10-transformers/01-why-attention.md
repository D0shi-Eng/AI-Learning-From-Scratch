<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/01-why-attention.md) · [Previous: RNNs and LSTMs](../09-nlp/07-rnn-and-lstm.md) · [Next: Self-attention by hand](../10-transformers/02-self-attention.md)
<!-- /nav -->

# Why did we need attention?

## What you will learn

- Why recurrent networks struggle with distant dependencies, and how attention fixes it.
- The core idea: every position looks directly at every position and picks what it needs.
- Rerunning the memory experiment from the previous module with a single attention layer.

## The problem

In the last lesson of module 09 we measured that an LSTM remembers the first token across 20 steps and fails across 50. The reason is that information passes step by step through a single fixed-size state, and each step adds noise and takes from the gradient. A second problem: reading is sequential, so a GPU cannot process the tenth word before the ninth. In 2017, researchers at Google proposed an architecture that drops recurrence entirely and relies on attention alone, and called it the Transformer. Every large language model today is built on it.

## An everyday example

A student revising for an exam. The recurrent way: read the book once from the start and try to carry everything in memory until reaching the question. The attention way: the book lies open, and for each question they turn straight to the page that matters. The distance between the question and the page no longer matters; what matters is knowing where to look.

## The idea in a picture

```mermaid
flowchart LR
    subgraph RNN["Recurrent: a chain"]
        A1["x₁"] --> A2["x₂"] --> A3["..."] --> A4["x₅₀"]
    end
    subgraph ATT["Attention: direct links"]
        B4["x₅₀"] -.-> B1["x₁"]
        B4 -.-> B2["x₂"]
        B4 -.-> B3["..."]
    end
```

## Explanation

**Path length.** In a recurrent network, for information to travel from position 1 to position 50, it passes through 49 consecutive operations. In attention, position 50 computes its relation to position 1 directly in one operation. The path length between any two positions becomes 1 instead of their distance, and the gradient flows back along this short path without vanishing.

**How does it choose?** Each position makes a "question" (query), and each position offers a "label" (key). We compare the question with every label by dot product, and turn the results into weights summing to one with softmax. Then we take a weighted average of the positions' "values". If the model learns that the first position matters, it gives it a large weight however far it is. We compute this by hand in the next lesson.

**Parallelism.** Computing attention for all positions is one big matrix multiplication, not a step-by-step loop. This is what made training models with billions of parameters on trillions of tokens possible on GPUs. The price: every position compares itself with every position, so the cost grows with the square of the sequence length. We return to this in the efficient attention lesson.

**Position.** Attention alone does not know order: it sees positions as a set. So we add to each token a representation of its position. In our experiment we use a learned position embedding, as in the module 16 model, and we explain the alternatives in the positional encoding lesson.

## Work it out by hand

Suppose the last position gives the first position a score of 5, and each of the other 49 positions a score of 0. After softmax: the first one's weight is $e^5 / (e^5 + 49) = 148.4 / 197.4 = 0.75$. With 200 positions: $148.4 / (148.4 + 199) = 0.43$. The weight drops with length because there is a lot of noise, but the model can raise the score to, say, 8: $e^8 = 2981$, giving $2981 / 3180 = 0.94$.

## Try it in code

```python
import torch
from torch import nn

def task(n, length, generator):
    x = torch.randint(2, 10, (n, length), generator=generator)
    first = torch.randint(0, 2, (n,), generator=generator)
    x[:, 0] = first
    return x, first

class Looker(nn.Module):
    def __init__(self, length, width=32):
        super().__init__()
        self.embed = nn.Embedding(10, width)
        self.position = nn.Embedding(length, width)            # a learned position embedding
        self.attention = nn.MultiheadAttention(width, 1, batch_first=True)
        self.out = nn.Linear(width, 2)
    def forward(self, x):
        h = self.embed(x) + self.position(torch.arange(x.shape[1]))
        y, weights = self.attention(h[:, -1:], h, h)            # the last position queries every position
        return self.out(y[:, 0]), weights[:, 0]

for length in (5, 20, 50, 200):
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    model = Looker(length)
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    for step in range(600):
        x, y = task(64, length, generator)
        loss = nn.functional.cross_entropy(model(x)[0], y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x, y = task(1000, length, torch.Generator().manual_seed(1))
    with torch.no_grad():
        logits, weights = model(x)
    accuracy = (logits.argmax(1) == y).float().mean().item()
    share = weights[:, 0].mean().item()
    print(f"distance {length:3}: {'remembers' if accuracy > 0.95 else 'fails'}, "
          f"most weight on the first token: {share > 1 / 3}, more than uniform 1/{length}: {share > 1 / length}")
```

```text
distance   5: remembers, most weight on the first token: True, more than uniform 1/5: True
distance  20: remembers, most weight on the first token: True, more than uniform 1/20: True
distance  50: remembers, most weight on the first token: True, more than uniform 1/50: True
distance 200: remembers, most weight on the first token: True, more than uniform 1/200: True
```

With the same small size and the same number of training steps at which the LSTM failed at distance 50, a single attention layer remembers at every distance, up to 200. On our machine the first position's weight was about 1.0 at the two short distances, 0.85 at 50 and 0.5 at 200: the model puts half its attention on one position out of two hundred, a hundred times its uniform share. Accuracy is perfect because that is enough for the signal to beat the noise.

## Common mistakes

- **Forgetting positional encoding.** Without it the model cannot tell which token is first.
- **Thinking attention is free.** Its cost grows with the square of the length.
- **Comparing two models with different sizes or training steps.** Hold everything fixed except the architecture.
- **Reading attention weights as a full explanation of the model's decision.** They are only part of the computation.
- **Thinking a transformer has no sequence at all.** Generation is still token by token; only training is parallel.

## Exercises

**1.** How many consecutive operations does the gradient pass through between position 1 and position 1000 in an RNN, and how many in attention?

<details>
<summary>Solution</summary>

999 in an RNN, and one in an attention layer.

</details>

**2.** The important position scores 6 and the other 99 score zero. What is its weight after softmax?

<details>
<summary>Solution</summary>

$e^6 = 403.4$, and the weight is $403.4 / 502.4 = 0.80$.

</details>

**3.** If we double the sequence length, how much do attention's comparisons grow?

<details>
<summary>Solution</summary>

Four times, because the number of pairs is the square of the length.

</details>

## Summary

- Recurrent networks pass information step by step and forget it, and they read sequentially.
- Attention links every two positions directly, and is computed entirely with matrix multiplication.
- We measured: one attention layer remembers at distance 200 where the LSTM failed at 50.
- The price is cost growing with the square of the length, and the need for positional encoding.

## References

1. Bahdanau, Cho & Bengio (2014), [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
2. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
3. Alammar (2018), [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/01-why-attention.md) · [Previous: RNNs and LSTMs](../09-nlp/07-rnn-and-lstm.md) · [Next: Self-attention by hand](../10-transformers/02-self-attention.md)
<!-- /nav -->
