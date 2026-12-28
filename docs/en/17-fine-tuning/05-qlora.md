<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/05-qlora.md) · [Previous: LoRA from scratch](../17-fine-tuning/04-lora.md) · [Next: DPO: tuning on preferences](../17-fine-tuning/06-dpo.md)
<!-- /nav -->

# QLoRA

## What you will learn

- Quantising weights to 4 bits with the NF4 type.
- Why NF4 levels suit weights better than evenly spaced levels.
- QLoRA: a frozen quantised base with full-precision LoRA.

## The problem

LoRA saves the memory of gradients and optimiser, but the original weights stay at 16 bits. A seventy-billion-parameter model needs 140 gigabytes for its weights alone. QLoRA keeps the frozen weights at 4 bits, a quarter of the size, and trains LoRA on top. This is how the QLoRA paper tuned a sixty-five-billion-parameter model on one 48-gigabyte card.

## An everyday example

A large picture you save with few colours: just 16. If you spread the sixteen colours evenly across the spectrum, faces lose detail because most pixels are skin tones. Smarter is to choose more colours where most pixels are. NF4 does this with weights.

## The idea in a picture

```mermaid
flowchart TB
    W["Block of 64 weights"] --> S["Divide by the largest: the scale"]
    S --> N["Nearest of 16 NF4 levels"]
    N --> C["4 bits per weight + one scale per block"]
    C -->|"at use"| D["Decode: level × scale"]
```

## Explanation

**Block quantisation.** We split the weights into blocks of 64 and divide each block by its largest absolute value, so every number lies between $-1$ and $1$. Then we replace each number with the nearest of 16 levels, store the level number in 4 bits, and store the scale once per block. Small blocks stop one large weight from spoiling the precision of millions.

**Why NF4?** Network weights are roughly normally distributed: most are near zero and few are large. Evenly spaced levels waste many of themselves at the edges, where weights are rare. NF4 places the levels so that each interval between them holds about the same number of weights: dense near zero and spread out at the edges. Zero itself is a level, because many weights are very small.

**QLoRA.** We turn the target layers into frozen 4-bit layers and put full-precision LoRA on top. In the forward pass we decode the weights to 16 bits, multiply, then drop the decoded copy. Gradients flow through the base to LoRA, but the base does not change. Merging afterwards requires decoding the base first, so the merged model returns to full precision.

**In our model.** We quantised only the attention layers, to see the idea clearly. Real applications quantise every linear layer and use a library such as bitsandbytes that decodes inside a fast kernel on the card. Our version decodes the whole matrix on every pass, so it is slower, but it shows every step.

## Work it out by hand

A block holds the weights $[0.02, -0.10, 0.05, 0.40]$. The scale is 0.40, and the numbers after division are $[0.05, -0.25, 0.125, 1.0]$. The nearest NF4 levels: $0.0796$, $-0.2844$, $0.1609$ and $1.0$. After decoding: $[0.032, -0.114, 0.064, 0.40]$. The largest error is 0.014. The size: 4 weights × 4 bits = 16 bits, plus one scale. In a block of 64 weights, a 32-bit scale costs half an extra bit per weight.

## Try it in code

```python
import torch
from labs.llm.finetune import NF4, dequantize, quantize

block = torch.tensor([0.02, -0.10, 0.05, 0.40])
codes, scale = quantize(block, block=4)
print("codes:", codes.tolist(), "decoded:", dequantize(codes, scale, block.shape).round(decimals=3).tolist())

torch.manual_seed(0)
weights = torch.randn(320, 960) * 0.02
uniform = torch.linspace(-1, 1, 16)
for name, levels in (("NF4", NF4), ("uniform", uniform)):
    codes, scale = quantize(weights, levels, block=64)
    error = (dequantize(codes, scale, weights.shape, levels) - weights).pow(2).mean().sqrt() / weights.std()
    print(f"{name:8} relative error={error:.3f}")
bits = 32 * weights.numel()
print(f"float32={bits / 8e6:.2f} MB  4-bit with scales={(4 * weights.numel() + 32 * weights.numel() / 64) / 8e6:.2f} MB")
```

```text
codes: [[8, 4, 9, 15]] decoded: [0.03200000151991844, -0.11400000005960464, 0.06400000303983688, 0.4000000059604645]
NF4      relative error=0.092
uniform  relative error=0.101
float32=1.23 MB  4-bit with scales=0.17 MB
```

NF4's error is clearly lower than evenly spaced levels at the same bit count, and the size is under a seventh of `float32`. Now on our real model: we measure the quantisation error on its actual weights, then train QLoRA and compare.

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, torch
from pathlib import Path
from labs.llm.finetune import Linear4bit, accuracy, add_lora, task_data, to_4bit, tune
from labs.llm.report import load, language_losses, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
base, _ = load("runs/10m/best.pt", "cuda")
model = to_4bit(copy.deepcopy(base))
layers = [m for m in model.modules() if isinstance(m, Linear4bit)]
before = sum(m.shape.numel() * 4 for m in layers)
after = sum(m.codes.numel() * 0.5 + m.scale.numel() * 4 for m in layers)
print(f"attention weights: float32={before / 1e6:.2f} MB 4-bit={after / 1e6:.2f} MB")
print("pre-training loss  original:", language_losses(base, data, "cuda"), " 4-bit:", language_losses(model, data, "cuda"))
torch.manual_seed(0)
tune(model, add_lora(model), train, tok, lr=1e-3, device="cuda")
print(f"QLoRA accuracy: {accuracy(model, tok, test, 'cuda'):.3f}")
```

```text
attention weights: float32=9.83 MB 4-bit=1.38 MB
pre-training loss  original: {'ar': 3.941, 'en': 3.064}  4-bit: {'ar': 3.949, 'en': 3.072}
QLoRA accuracy: 0.853
```

The quantised weights are about an eighth of their original size. Note that our `codes` are stored one byte per code for simplicity, so we counted half a byte as real storage would. Quantisation alone raised the model's loss only slightly, then QLoRA reached accuracy close to full-precision LoRA.

## Common mistakes

- **One block for the whole matrix.** A single large weight turns most weights into zero after quantisation.
- **Training the quantised base.** 4-bit numbers cannot be updated with small gradients. The base stays frozen.
- **Merging LoRA into the quantised base and quantising again.** Part of the update is lost. Merge into a full-precision copy.
- **Comparing speed.** Our teaching version is slower, and real libraries decode inside a fast kernel.
- **Forgetting the size of the scales.** Half a bit per weight with blocks of 64.

## Exercises

**1.** A seven-billion-parameter model. How much memory do its weights need at 16 bits and in NF4 with block-64 scales?

<details>
<summary>Solution</summary>

14 gigabytes at 16 bits. In NF4: $7 \times 10^9 \times 4.5 / 8 = 3.9$ gigabytes.

</details>

**2.** Quantise $-0.6$ by hand after dividing by the scale. What is the nearest NF4 level?

<details>
<summary>Solution</summary>

The nearby levels are $-0.6962$ and $-0.5251$. The distances are 0.096 and 0.075, so the nearest is $-0.5251$.

</details>

**3.** Why do smaller blocks raise precision, and what do they cost?

<details>
<summary>Solution</summary>

Each block has a scale suited to its weights, unaffected by a large weight elsewhere. The cost is more scales: blocks of 32 cost one extra bit per weight instead of half.

</details>

## Summary

- Block quantisation: one scale per 64 weights, and a 4-bit level number per weight.
- NF4 levels are dense near zero, so their error is lower for normally distributed weights.
- QLoRA: a frozen 4-bit base with full-precision LoRA on top.
- In our model: an eighth of the size, a small rise in loss and accuracy close to LoRA.

## References

1. Dettmers et al. (2023), [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
2. Dettmers et al. (2022), [LLM.int8()](https://arxiv.org/abs/2208.07339)
3. Hugging Face, [bitsandbytes](https://huggingface.co/docs/bitsandbytes/index)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/05-qlora.md) · [Previous: LoRA from scratch](../17-fine-tuning/04-lora.md) · [Next: DPO: tuning on preferences](../17-fine-tuning/06-dpo.md)
<!-- /nav -->
