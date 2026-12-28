<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/02-quantization.md) · [Previous: FP32, FP16 and INT4](../19-optimization/01-number-formats.md) · [Next: GPTQ and AWQ](../19-optimization/03-gptq-and-awq.md)
<!-- /nav -->

# Quantization from scratch

## What you will learn

- Quantising to integers: a scale, then rounding, then clipping.
- Why a single large weight spoils the quantisation of a whole matrix, and how groups fix it.
- The effect of 8, 4 and 3 bits on our model's loss.

## The problem

We saw that sixteen bits are free. What about eight or four? Below eight bits floating-point numbers do not work, so we use integers: with four bits only 16 values, from $-8$ to $7$. We need a way to turn thousands of different weights into these sixteen values with the least error, then measure what it costs the model.

## An everyday example

A ruler with only 16 marks. If the longest piece you measure is a metre, the marks are about 6 centimetres apart. But if among the pieces there is one ten metres long, you stretch the ruler to fit it, the marks become 60 centimetres apart, and every small piece becomes zero. The fix: a ruler for each small group of pieces.

## The idea in a picture

```mermaid
flowchart TB
    W["Group weights"] --> M["Largest absolute value"]
    M --> S["Scale = largest ÷ 7"]
    S --> R["Round w ÷ scale"]
    R --> C["Integer from -8 to 7"]
    C -->|"at use × scale"| D["Approximate weight"]
```

## Explanation

**Symmetric quantisation.** For each group of weights we find the largest absolute value and divide it by the largest available integer, 7 with four bits or 127 with eight, to get the scale. Then we divide each weight by the scale and round it to the nearest integer. At use we multiply the integer by the scale. This method is called RTN, round-to-nearest, the simplest quantisation method.

**Group size.** One scale for the whole matrix is cheap, but one large value makes the quantisation step large for everyone. A scale per row is better. A scale per 64 or 128 adjacent weights is better than both, at the cost of an extra scale per group. This is what we saw in NF4 in the previous module.

**Outliers.** In large models some channels hold values hundreds of times larger than the rest, especially in activations. This is what made quantising large models hard at first, and what led to methods such as LLM.int8, which separates outlier channels and computes them at higher precision, and to the methods of the next lesson.

**What do we quantise?** We quantise the linear weights inside the blocks, which are most of the model's computation. We keep the token matrix tied to the output, because any error in it touches every token in and out, which is what most tools do. We call this weight-only quantisation: activations stay at 16 bits, and weights are decoded before multiplication.

## Work it out by hand

A group $[0.12, -0.03, 0.05, -0.20]$ at four bits. The scale is $0.20 / 7 = 0.0286$. Dividing: $[4.2, -1.05, 1.75, -7]$. Rounding: $[4, -1, 2, -7]$. Decoding: $[0.114, -0.029, 0.057, -0.200]$. The largest error is 0.007. Had we added a weight of 2.0 to the group, the scale would become 0.286, and the first three weights would become $[0, 0, 0]$.

## Try it in code

```python
import torch
from labs.llm.compress import quantize_rtn

group = torch.tensor([[0.12, -0.03, 0.05, -0.20]])
print("decoded:", quantize_rtn(group, bits=4, group=4).round(decimals=3).tolist())
print("with an outlier:", quantize_rtn(torch.tensor([[0.12, -0.03, 0.05, 2.0]]), bits=4, group=4).round(decimals=3).tolist())

torch.manual_seed(0)
w = torch.randn(256, 256) * 0.02
w[3, 7] = 1.0                       # a single outlier
for group_size in (256 * 256, 256, 64):
    q = quantize_rtn(w.reshape(1, -1) if group_size > 256 else w, 4, group_size).reshape(w.shape)
    error = ((q - w).pow(2).mean().sqrt() / w.std()).item()
    zeros = (q == 0).float().mean().item()
    print(f"group={group_size:6} relative error={error:.3f} weights rounded to zero={zeros:.0%}")
```

```text
decoded: [[0.11400000005960464, -0.028999999165534973, 0.05700000002980232, -0.20000000298023224]]
with an outlier: [[0.0, -0.0, 0.0, 2.0]]
group= 65536 relative error=0.981 weights rounded to zero=100%
group=   256 relative error=0.139 weights rounded to zero=18%
group=    64 relative error=0.110 weights rounded to zero=15%
```

One scale for the whole matrix turned most weights into zeros because of one weight. Small groups confined the outlier's effect to its own group. Now our model at the three bit widths:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from labs.llm.compress import linears, quantize_rtn
from labs.llm.report import load
from labs.llm.train import evaluate

valid = np.fromfile(Path("datasets/tokens/valid.bin"), dtype=np.uint16)
model, _ = load("runs/10m/best.pt", "cuda")
print(f"original: {evaluate(model, valid, 256, 'cuda'):.4f}")
quantised = sum(layer.weight.numel() for _, layer in linears(model))
for bits in (8, 4, 3):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for _, layer in linears(m):
            layer.weight.data = quantize_rtn(layer.weight.data, bits, 64)
    size = (model.count() - quantised) * 2 + quantised * (bits + 16 / 64) / 8
    print(f"{bits} bits: validation loss={evaluate(m, valid, 256, 'cuda'):.4f} size with bf16 for the rest={size / 1e6:.1f} MB")
```

```text
original: 3.3129
8 bits: validation loss=3.3131 size with bf16 for the rest=13.1 MB
4 bits: validation loss=3.3547 size with bf16 for the rest=9.4 MB
3 bits: validation loss=3.5784 size with bf16 for the rest=8.5 MB
```

Eight bits with no real loss. Four bits raise the loss by about 0.04, roughly 4% in the correct token's probability. Three bits raise it by more than 0.25, clear damage. The size does not fall in proportion to the bits, because the token matrix stays at 16 bits, and it is a quarter of our model. In large models that matrix is a small share, so the saving approaches the bit ratio.

## Common mistakes

- **One scale per matrix.** A single outlier spoils it.
- **Forgetting the size of the scales.** With groups of 64 and 16-bit scales, it adds a quarter bit per weight.
- **Quantising the token matrix like the rest without measuring.** Its error touches every token.
- **Judging quantisation by weight error.** What matters is output error and the model's loss.
- **Claiming a speed-up from quantisation alone.** It needs a kernel that reads the integers directly.

## Exercises

**1.** Quantise $[0.9, -0.3, 0.6]$ at three bits (from $-4$ to $3$).

<details>
<summary>Solution</summary>

The scale is $0.9 / 3 = 0.3$. Dividing gives $[3, -1, 2]$, no rounding needed. Decoding returns the numbers exactly.

</details>

**2.** A seventy-billion-parameter model at four bits with groups of 128 and 16-bit scales. How large is it?

<details>
<summary>Solution</summary>

$4 + 16/128 = 4.125$ bits per weight: $70 \times 10^9 \times 4.125 / 8 = 36$ gigabytes.

</details>

**3.** Why did our model not shrink to a quarter of its size at four bits?

<details>
<summary>Solution</summary>

Because the token matrix, 2.6 million of the 10.1 million parameters, stayed at 16 bits, and the scales take space too.

</details>

## Summary

- Symmetric quantisation: the scale from the largest value, then rounding to the nearest integer.
- Small groups confine the effect of outliers.
- Our model: 8 bits with no loss, 4 bits with a small loss, 3 bits with clear damage.
- Measure the model's loss, not the weight error.

## References

1. Jacob et al. (2017), [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877)
2. Dettmers et al. (2022), [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)
3. Dettmers & Zettlemoyer (2022), [The case for 4-bit precision: k-bit Inference Scaling Laws](https://arxiv.org/abs/2212.09720)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/02-quantization.md) · [Previous: FP32, FP16 and INT4](../19-optimization/01-number-formats.md) · [Next: GPTQ and AWQ](../19-optimization/03-gptq-and-awq.md)
<!-- /nav -->
