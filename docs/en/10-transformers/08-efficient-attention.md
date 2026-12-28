<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/08-efficient-attention.md) · [Previous: BERT, GPT and T5](../10-transformers/07-encoder-decoder.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# Efficient attention

## What you will learn

- Why attention's cost grows with the square of the length, and where the memory goes.
- The idea of FlashAttention: computing in tiles without storing the full attention matrix.
- A real measurement on the GPU: hand-written attention versus fused.

## The problem

The attention matrix has size (length × length) per head. At length 1000 it is a million numbers, at length 100 thousand it is ten billion. Modern models read whole books with contexts of hundreds of thousands of tokens. If we stored the full matrix, no GPU would hold it. The solutions mostly do not change the mathematics, but the way of computing.

## An everyday example

Adding up the marks of every student in a school: the naive way writes all the marks on a huge board and then computes the mean. The smart way goes through the classes one by one and keeps only the running sum and count. Same result, and the board is no longer needed.

## The idea in a picture

```mermaid
flowchart LR
    subgraph N["Naive"]
        N1["Q·Kᵀ full in memory"] --> N2["softmax"] --> N3["·V"]
    end
    subgraph F["Fused"]
        F1["A tile of K and V"] --> F2["Update max, sum and output"]
        F2 -->|"next tile"| F1
    end
```

## Explanation

**Where is the cost?** The computation itself grows with the square of the length, but the bigger problem is usually memory and its movement. The naive way writes the score matrix to GPU memory, then reads it for softmax, then writes the weights, then reads them to multiply by $V$. We saw in module 20 that the GPU computes much faster than it moves data, so this movement is what slows things down.

**Softmax in pieces.** The mathematical idea that makes tiling possible: we can compute softmax and the weighted average over successive pieces if we keep three things per row: the largest score seen so far, the sum of exponentials, and the partial output. When a new piece arrives with a larger score, we rescale what we gathered by multiplying by $e^{\text{old} - \text{new}}$.

**FlashAttention (2022).** It applies this idea inside a single kernel on the GPU: it loads a tile of $Q$ and tiles of $K$ and $V$ into the small fast memory inside the processor, computes and updates, and never writes the attention matrix. The result is mathematically identical, and memory grows linearly with length rather than with its square. This is what `F.scaled_dot_product_attention` in our model calls automatically when it can.

**Solutions that change the mathematics.** Sliding-window attention: each token sees only the last $w$ tokens, and stacked layers widen the reach. Grouped-query attention (GQA): several query heads share one key and value, shrinking the KV cache memory a lot during generation, as we will see in module 11. And there are fully linear alternatives such as state space models (Mamba) that return to the idea of a recurrent state in a parallelisable way.

## Work it out by hand

At length 16384 with 8 heads, the score matrix is $8 \times 16384^2 = 2.15 \times 10^9$ numbers. In bf16 (two bytes) that is $4.3 \times 10^9$ bytes, or 4 GiB, softmax writes a second copy of the same size, and the mask is a third matrix. Meanwhile $Q$, $K$ and $V$ are each $8 \times 16384 \times 64 \times 2$ bytes $= 16$ MiB only. The gap between square and linear here is about 250 times.

## Try it in code

```python
import math
import torch
from torch.nn import functional as F

torch.manual_seed(0)
length, dim, tile = 512, 64, 64
q, k, v = torch.randn(3, length, dim, dtype=torch.float64)

def naive(q, k, v):
    scores = q @ k.T / math.sqrt(dim)                       # a full length x length matrix
    return scores.softmax(-1) @ v, scores.numel()

def tiled(q, k, v):
    best = torch.full((length, 1), -math.inf, dtype=q.dtype)    # largest score per row so far
    total = torch.zeros(length, 1, dtype=q.dtype)               # sum of exponentials
    out = torch.zeros_like(q)
    for start in range(0, length, tile):
        scores = q @ k[start:start + tile].T / math.sqrt(dim)    # only a length x 64 tile
        new_best = torch.maximum(best, scores.max(-1, keepdim=True).values)
        scale = torch.exp(best - new_best)                       # rescale what we gathered
        weights = torch.exp(scores - new_best)
        total = total * scale + weights.sum(-1, keepdim=True)
        out = out * scale + weights @ v[start:start + tile]
        best = new_best
    return out / total, length * tile

full, full_size = naive(q, k, v)
pieces, tile_size = tiled(q, k, v)
print("tiled result equals full attention:", torch.allclose(full, pieces))
print(f"largest score block held: full {full_size:,} numbers, tiled {tile_size:,} numbers ({full_size // tile_size}x less)")
print("matches PyTorch's fused attention:", torch.allclose(full, F.scaled_dot_product_attention(q[None], k[None], v[None])[0]))

for n in (1_024, 16_384, 131_072):
    print(f"length {n:>7,}: score matrix for 8 heads in bf16 = {8 * n * n * 2 / 2 ** 30:8.2f} GiB, Q+K+V = {3 * 8 * n * 64 * 2 / 2 ** 20:6.0f} MiB")
```

```text
tiled result equals full attention: True
largest score block held: full 262,144 numbers, tiled 32,768 numbers (8x less)
matches PyTorch's fused attention: True
length   1,024: score matrix for 8 heads in bf16 =     0.02 GiB, Q+K+V =      3 MiB
length  16,384: score matrix for 8 heads in bf16 =     4.00 GiB, Q+K+V =     48 MiB
length 131,072: score matrix for 8 heads in bf16 =   256.00 GiB, Q+K+V =    384 MiB
```

Computing in tiles gives exactly the same result, and at any moment needs only one eighth of the score matrix. The table shows why this is necessary: with a 131-thousand-token context, the matrix alone is 256 GiB for a single layer, more than any GPU's memory. Now the real measurement on our RTX 5060 Ti, with eight heads of width 64 and a causal mask:

<!-- skip: needs a CUDA GPU -->
```python
import time

def manual(q, k, v):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
    return scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v

fused = lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True)
for n in (1024, 4096, 8192, 16384):
    q, k, v = (torch.randn(1, 8, n, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    row = f"length {n:5}:"
    for name, f in (("manual", manual), ("fused", fused)):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        f(q, k, v)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(5):
            f(q, k, v)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) / 5 * 1000
        row += f"  {name} {ms:6.2f} ms {(torch.cuda.max_memory_allocated() - base) / 2 ** 20:6.0f} MiB"
    print(row)
```

```text
length  1024:  manual   0.29 ms     57 MiB  fused   0.10 ms      1 MiB
length  4096:  manual   8.80 ms    784 MiB  fused   0.91 ms      4 MiB
length  8192:  manual  33.60 ms   3136 MiB  fused   3.23 ms      8 MiB
length 16384:  manual 199.20 ms  12544 MiB  fused  12.08 ms     16 MiB
```

At length 16384, the manual way needed 12.5 GiB of the card's 16 GiB, and 199 milliseconds. The fused kernel needed only 16 MiB, about 800 times less, and was about 16 times faster. Manual memory quadruples each time we double the length, the fused only doubles. The same mathematics; the whole difference is not writing the matrix to memory.

## Common mistakes

- **Writing attention by hand in a real model.** Use `F.scaled_dot_product_attention` or a fused library.
- **Passing a mask matrix instead of `is_causal=True`.** It may prevent the fastest kernel from being used.
- **Thinking FlashAttention is an approximation.** The result is mathematically identical.
- **Timing the GPU without `synchronize`.** Operations are asynchronous, so the timer stops before they finish.
- **Thinking long context is free after FlashAttention.** The computation still grows with the square of the length.

## Exercises

**1.** What is the size of the score matrix for length 32768 and one head in fp32?

<details>
<summary>Solution</summary>

$32768^2 \times 4 = 4.3 \times 10^9$ bytes, or 4 GiB for one head.

</details>

**2.** In tiling, why do we multiply the old sum by $e^{\text{old} - \text{new}}$?

<details>
<summary>Solution</summary>

Because the earlier exponentials were computed by subtracting the old maximum, and when a new maximum appears they must all be relative to it to be consistent with the new ones.

</details>

**3.** A sliding window of width 4096 and 32 layers. What is the farthest distance information can theoretically come from?

<details>
<summary>Solution</summary>

About $32 \times 4096 = 131{,}072$ tokens, because each layer extends the reach by another window.

</details>

## Summary

- The attention matrix grows with the square of the length, and memory and its movement are the bottleneck.
- Softmax is computed in tiles by keeping the maximum and the sum, so the full matrix is not needed.
- We measured: fused is 16 times faster and uses about 800 times less memory at 16384 tokens.
- Windows, GQA and other changes alter the mathematics to cut the cost further.

## References

1. Dao et al. (2022), [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
2. Milakov & Gimelshein (2018), [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
3. Ainslie et al. (2023), [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/08-efficient-attention.md) · [Previous: BERT, GPT and T5](../10-transformers/07-encoder-decoder.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
