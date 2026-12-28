<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/04-positional-encoding.md) · [Previous: Multi-head attention](../10-transformers/03-multi-head-attention.md) · [Next: The complete transformer block](../10-transformers/05-transformer-block.md)
<!-- /nav -->

# Positional encoding and RoPE

## What you will learn

- Why attention alone does not know order.
- Three ways to add position: learned, sinusoidal, and rotary (RoPE).
- Proving in code that RoPE makes attention depend only on relative distance.

## The problem

Attention compares every query with every key, and nothing in the equation says who came first. If we shuffle the words, the outputs shuffle the same way and nothing else changes: "the cat eats the fish" and "the fish eats the cat" become the same set of words. We must inject position into the representation somehow, and the method also decides the maximum length the model can read.

## An everyday example

Numbered theatre seats: if tickets were handed out without numbers, the usher would know who came but not who sits where. An absolute seat number (row 5, seat 12) is one way; another is for each person to be known by their neighbour: "I sit three seats after Ahmad". The second way works in any theatre whatever its size.

## The idea in a picture

```mermaid
flowchart TB
    T["Token embedding"] --> A["Absolute: add a position vector"]
    T --> R["Relative RoPE: rotate q and k by an angle set by position"]
    A --> A1["Learned: a table with a maximum"]
    A --> A2["Sinusoidal: sin and cos functions"]
    R --> R1["q_m·k_n depends only on m−n"]
```

## Explanation

**Learned.** A table with one row per position, added to the token embedding and learned like any other weights. This is what our module 16 model and GPT-2 use. Simple and effective, but with a hard limit: our model knows only 256 positions, and position 257 has no row at all.

**Sinusoidal.** The original transformer used fixed functions: dimension $2i$ at position $p$ equals $\sin(p / 10000^{2i/d})$, and dimension $2i+1$ the $\cos$ of the same angle. Each pair of dimensions is a clock turning at a different speed: the first dimensions turn fast and distinguish neighbouring positions, the last turn slowly and distinguish distant ones. It needs no training and gives a value for any position.

**Rotary (RoPE).** Instead of adding to the representation, we take each pair of dimensions in the query and key and rotate it by an angle equal to the position times that pair's speed. The property of rotation: the dot product of two rotated vectors depends only on the difference of their angles. So the attention score between position $m$ and position $n$ depends on $m - n$, not on $m$ and $n$ separately. This is why most modern models, such as Llama and Qwen, use it, and why their context can be extended by adjusting the speeds.

## Work it out by hand

A single pair of dimensions, $q = [1, 0]$ and $k = [1, 0]$, with a speed of 0.5 radians per position. At positions $m = 3$ and $n = 1$: we rotate $q$ by 1.5 and $k$ by 0.5, and the dot product is $\cos(1.5 - 0.5) = \cos 1 = 0.54$. At positions 10 and 8: the angles are 5 and 4, and the product is $\cos(5 - 4) = 0.54$ as well. Same distance, same score.

## Try it in code

```python
import torch
from torch import nn

torch.manual_seed(0)
attention = nn.MultiheadAttention(8, 2, batch_first=True).eval()
x = torch.randn(1, 5, 8)
shuffle = torch.tensor([3, 0, 4, 1, 2])
with torch.no_grad():
    out, _ = attention(x, x, x)
    out_shuffled, _ = attention(x[:, shuffle], x[:, shuffle], x[:, shuffle])
print("no positions: shuffling the input only shuffles the output:", torch.allclose(out[:, shuffle], out_shuffled, atol=1e-6))

def sinusoidal(length, width):
    position = torch.arange(length).float()[:, None]
    speed = 10000 ** (-torch.arange(0, width, 2).float() / width)
    table = torch.zeros(length, width)
    table[:, 0::2], table[:, 1::2] = torch.sin(position * speed), torch.cos(position * speed)
    return table

table = sinusoidal(1000, 16)
print("sinusoidal positions 0..2, first 4 dims:\n", table[:3, :4].round(decimals=2))
print("every position up to 1000 is distinct:", len({tuple(row.round(decimals=4).tolist()) for row in table}) == 1000)

def rope(v, position, base=10000.0):
    width = v.shape[-1]
    angle = position * base ** (-torch.arange(0, width, 2).float() / width)
    even, odd = v[..., 0::2], v[..., 1::2]
    out = torch.empty_like(v)
    out[..., 0::2] = even * torch.cos(angle) - odd * torch.sin(angle)     # rotate each pair of dimensions
    out[..., 1::2] = even * torch.sin(angle) + odd * torch.cos(angle)
    return out

q, k = torch.randn(2, 64)
score = lambda m, n: (rope(q, m) @ rope(k, n)).item()
same = lambda a, b: abs(a - b) < 1e-3
print(f"RoPE score at (3, 1): {score(3, 1):.2f}, same at (10, 8): {same(score(3, 1), score(10, 8))}, same at (500, 498): {same(score(3, 1), score(500, 498))}")
print(f"different distance (3, 0) gives a different score: {not same(score(3, 1), score(3, 0))}")
print(f"at distance 0 the score equals plain q.k: {same(score(7, 7), (q @ k).item())}")
print("rotation keeps length:", torch.allclose(rope(q, 123).norm(), q.norm()))
```

```text
no positions: shuffling the input only shuffles the output: True
sinusoidal positions 0..2, first 4 dims:
 tensor([[ 0.0000,  1.0000,  0.0000,  1.0000],
        [ 0.8400,  0.5400,  0.3100,  0.9500],
        [ 0.9100, -0.4200,  0.5900,  0.8100]])
every position up to 1000 is distinct: True
RoPE score at (3, 1): -3.61, same at (10, 8): True, same at (500, 498): True
different distance (3, 0) gives a different score: True
at distance 0 the score equals plain q.k: True
rotation keeps length: True
```

Without position, shuffling the input only shuffled the output: the model does not see order. The sinusoidal table gives every position up to a thousand a distinct fingerprint. With RoPE, the score is the same at positions (3, 1), (10, 8) and (500, 498) because the distance is 2 in all three, at distance zero the original dot product returns, and rotation does not change the vector's length.

## Common mistakes

- **Exceeding the context length in a model with learned positions.** It causes an index error or random behaviour.
- **Applying RoPE to the values.** It applies to queries and keys only.
- **Rotating queries by one position and keys by another during generation.** With a KV cache, each key is rotated by its true position once.
- **Thinking sinusoidal encoding generalises without limit.** The model never saw farther positions in training, so it may degrade.
- **Forgetting position entirely.** The model runs but treats text as a bag of words.

## Exercises

**1.** How many parameters does the learned position table add in our model with context 256 and width 320?

<details>
<summary>Solution</summary>

$256 \times 320 = 81{,}920$.

</details>

**2.** In RoPE, is the score at positions (100, 90) equal to the score at (20, 10)?

<details>
<summary>Solution</summary>

Yes, the distance is 10 in both, so with the same query and key the scores are equal.

</details>

**3.** Why do the first dimensions turn faster in sinusoidal encoding?

<details>
<summary>Solution</summary>

Because $10000^{2i/d}$ is small when $i$ is small, so the angle grows quickly with position and distinguishes neighbouring positions.

</details>

## Summary

- Attention without position sees words as a set, and we proved it by shuffling.
- Learned positions are simple and have a hard limit.
- Sinusoidal encoding is fixed and covers any position.
- RoPE rotates q and k so the score depends only on relative distance.

## References

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Su et al. (2021), [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
3. Press, Smith & Lewis (2021), [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/04-positional-encoding.md) · [Previous: Multi-head attention](../10-transformers/03-multi-head-attention.md) · [Next: The complete transformer block](../10-transformers/05-transformer-block.md)
<!-- /nav -->
