<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/05-pruning.md) · [Previous: GGUF and llama.cpp](../19-optimization/04-gguf-and-llama-cpp.md) · [Next: Serving speed and batching](../19-optimization/06-serving-throughput.md)
<!-- /nav -->

# Pruning

## What you will learn

- Pruning: removing the least important weights.
- Unstructured and structured pruning, and the 2:4 pattern.
- Why pruning does not always speed up the model, and how short retraining recovers what was lost.

## The problem

Quantisation shrinks every weight. Pruning removes weights entirely. Experiments say a large share of a trained network's weights can be zeroed without much effect. But is that true in a small language model? And if we zero half the weights, does the model become twice as fast? Both answers need measurement, and the second surprises most people.

## An everyday example

A gardener prunes a tree: cutting weak branches so energy goes to the rest. Cut too much at once and the tree weakens, but it recovers over time if watered. Cut scattered leaves here and there and the tree takes the same space in storage. Cut whole branches and it really shrinks.

## The idea in a picture

```mermaid
flowchart TB
    U["Unstructured: scattered zeros"] -->|"no speed-up without special support"| S1["Same size in computation"]
    P["2:4: two zeros in every four"] -->|"modern cards"| S2["Up to twice the speed"]
    T["Structured: remove rows or heads"] -->|"truly smaller matrices"| S3["Faster everywhere"]
```

## Explanation

**Magnitude pruning.** The simplest importance criterion: the absolute value. We sort each layer's weights and zero the smallest at the required share. The criterion is simple but strong, and most methods start from it. Smarter methods such as SparseGPT use $H$ from the previous lesson, compensating for removed weights just as GPTQ compensates quantisation error.

**Unstructured and structured.** Unstructured pruning zeroes scattered weights, so the matrix keeps its size and is multiplied as is, saving no computation except with special sparse kernels, which only pay off at very high shares of zeros. Structured pruning removes whole rows, columns or attention heads, so the matrices truly shrink and the model speeds up on any device, but it does more damage at the same share.

**The 2:4 pattern.** A middle ground supported by NVIDIA cards since the Ampere generation: in every four adjacent weights exactly two are zero. The card stores the two remaining weights and their positions, and multiplies with half the computation. The share is fixed at 50%, and the damage is close to unstructured pruning at the same share.

**Recovery.** After pruning we continue training a little while keeping the removed weights at zero: after every step we multiply the weights by the mask. The remaining weights adapt to compensate for what was removed. This costs a small part of the original training and recovers most of the loss.

## Work it out by hand

Four weights $[0.3, -0.05, 0.1, -0.4]$ with the 2:4 pattern: we remove the two smallest in absolute value, $-0.05$ and $0.1$, leaving $[0.3, 0, 0, -0.4]$. The card stores $[0.3, -0.4]$ and the positions 0 and 3 in two bits each. The size: two 16-bit weights and four bits of positions, 36 bits instead of 64.

## Try it in code

```python
import torch
from labs.llm.compress import prune

w = torch.tensor([[0.3, -0.5, 0.4, -0.6, 0.02, 0.05, -0.01, 0.03]])
print("magnitude 50%:", prune(w, 0.5).tolist())
groups = w.reshape(-1, 4)
keep = groups.abs().topk(2, dim=1).indices
two_four = torch.zeros_like(groups).scatter(1, keep, groups.gather(1, keep)).reshape(w.shape)
print("2:4 pattern:  ", two_four.tolist())

torch.manual_seed(0)
big = torch.randn(1024, 1024)
sparse = prune(big, 0.5)
print("share of zeros:", (sparse == 0).float().mean().item())
print("stored size unchanged:", sparse.nbytes == big.nbytes, f"({sparse.nbytes / 2 ** 20:.0f} MiB each)")
```

```text
magnitude 50%: [[0.30000001192092896, -0.5, 0.4000000059604645, -0.6000000238418579, 0.0, 0.0, 0.0, 0.0]]
2:4 pattern:   [[0.0, -0.5, 0.0, -0.6000000238418579, 0.0, 0.05000000074505806, 0.0, 0.029999999329447746]]
share of zeros: 0.5
stored size unchanged: True (4 MiB each)
```

Magnitude pruning over the whole row removed the four smallest weights wherever they were, while 2:4 removed two of every four. The pruned matrix keeps the same size in memory, and an ordinary multiply visits every entry, zeros included, because the processor does not know they are zeros. That is why unstructured pruning alone does not speed things up. Now our real model:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from labs.llm.compress import linears, prune
from labs.llm.report import load
from labs.llm.train import evaluate

data = Path("datasets/tokens")
valid = np.fromfile(data / "valid.bin", dtype=np.uint16)
text = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
model, _ = load("runs/10m/best.pt", "cuda")
print(f"original: {evaluate(model, valid, 256, 'cuda'):.4f}")
for share in (0.3, 0.5, 0.7):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for _, layer in linears(m):
            layer.weight.data = prune(layer.weight.data, share)
    print(f"pruned {share:.0%}: {evaluate(m, valid, 256, 'cuda'):.4f}")

m = copy.deepcopy(model)
masks = {}
with torch.no_grad():
    for name, layer in linears(m):
        layer.weight.data = prune(layer.weight.data, 0.5)
        masks[name] = layer.weight.data != 0
optimizer = torch.optim.AdamW(m.parameters(), lr=3e-4)
rng = np.random.default_rng(0)
m.train()
for step in range(500):
    chunk = torch.from_numpy(np.stack([text[s:s + 257] for s in rng.integers(0, len(text) - 257, 32)]).astype(np.int64)).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = m(chunk[:, :-1], chunk[:, 1:])
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    with torch.no_grad():
        for name, layer in linears(m):
            layer.weight.data *= masks[name]          # removed weights stay zero
print(f"50% after 500 recovery steps: {evaluate(m, valid, 256, 'cuda'):.4f}")
```

```text
original: 3.3129
pruned 30%: 3.3705
pruned 50%: 3.7259
pruned 70%: 5.4294
50% after 500 recovery steps: 3.3812
```

Removing 30% of the weights raised the loss a little, half raised it a lot, and 70% wrecked the model. But 500 recovery steps, 3.5% of the original training steps, brought the half-pruned model back close to the original. Our model is small and every weight in it matters relatively. Large models tolerate pruning far better.

## Common mistakes

- **Claiming a speed-up from unstructured pruning.** The matrix keeps its size.
- **Recovery without the mask.** Removed weights return to non-zero values.
- **One share for every layer.** Some layers are more sensitive than others, and measuring each layer guides the shares.
- **Pruning then quantising without measuring the combined effect.** Errors add up.
- **Comparing a pruned and recovered model with an original that did not get the same extra steps.**

## Exercises

**1.** Apply the 2:4 pattern to $[0.2, 0.25, -0.01, 0.6]$.

<details>
<summary>Solution</summary>

The two smallest in absolute value are $-0.01$ and $0.2$, leaving $[0, 0.25, 0, 0.6]$.

</details>

**2.** You removed one whole attention head of five in a 320-wide layer. How many rows do you remove from `qkv`?

<details>
<summary>Solution</summary>

The head width is $320 / 5 = 64$, with 64 rows each in q, k and v, so you remove 192 rows, plus 64 columns of `out`.

</details>

**3.** Recovering the half cost 500 steps. Is the comparison with the original fair?

<details>
<summary>Solution</summary>

Not quite: the pruned model got 500 extra steps. The fairer comparison is with the original after 500 extra steps too, but the original had settled, so it changes little.

</details>

## Summary

- Magnitude pruning zeroes the smallest weights.
- Unstructured pruning does not speed up without support, 2:4 speeds up on modern cards, and structured pruning speeds up everywhere.
- Our model: 30% is tolerable, 50% hurts a lot, and short recovery restores most of it.
- Keep the mask during recovery.

## References

1. Han et al. (2015), [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626)
2. Frankle & Carbin (2018), [The Lottery Ticket Hypothesis](https://arxiv.org/abs/1803.03635)
3. Frantar & Alistarh (2023), [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774)
4. Mishra et al. (2021), [Accelerating Sparse Deep Neural Networks](https://arxiv.org/abs/2104.08378)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/05-pruning.md) · [Previous: GGUF and llama.cpp](../19-optimization/04-gguf-and-llama-cpp.md) · [Next: Serving speed and batching](../19-optimization/06-serving-throughput.md)
<!-- /nav -->
