<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/01-number-formats.md) · [Previous: Is the difference real?](../18-evaluation/06-statistical-significance.md) · [Next: Quantization from scratch](../19-optimization/02-quantization.md)
<!-- /nav -->

# FP32, FP16 and INT4

## What you will learn

- How a floating-point number is stored: sign, exponent and fraction.
- The difference between float32, float16, bfloat16 and float8 in range and precision.
- What happens to our model if we store its weights in sixteen bits.

## The problem

Every weight in our model is a 32-bit number, 4 bytes. A seven-billion-parameter model therefore needs 28 gigabytes for its weights alone, more than most cards hold. Every byte moved from memory to the processor takes time, and generating tokens is limited by the speed of that movement more than by the speed of computation. So every bit we save makes the model smaller and faster. The question: how many bits does a weight really need? This module answers, starting with understanding the numbers themselves.

## An everyday example

Scientific notation: 6.02 × 10²³. You have limited room to write the number. Give more digits to the exponent and you can write very large and very small numbers, but with fewer digits after the point. Give more digits after the point and you write more precise numbers in a narrower range. Every number format is a choice of this balance.

## The idea in a picture

```mermaid
flowchart TB
    F32["float32: sign 1 · exponent 8 · fraction 23"]
    F16["float16: 1 · 5 · 10"]
    BF16["bfloat16: 1 · 8 · 7"]
    F8["float8 e4m3: 1 · 4 · 3"]
    F32 -->|"same range, less precision"| BF16
    F32 -->|"narrower range, more precision than bf16"| F16
    F16 --> F8
```

## Explanation

**Three parts.** A binary floating-point number is written $(-1)^s \times 1.f \times 2^{e - bias}$. The sign bit $s$; the exponent bits $e$ set the range, how large or small a number can be; and the fraction bits $f$ set the precision, how many nearby numbers we can tell apart.

**float16.** Five exponent bits give a range up to only 65504, and ten fraction bits give about three decimal digits. Weights are small and fit, but gradients and sums inside training can exceed the range and become infinity, or shrink until they become zero. That is why training in float16 needed the loss multiplied by a scale, as we saw in module seven.

**bfloat16.** Google designed it for deep learning: eight exponent bits like float32, so the same range, and only seven fraction bits, about two decimal digits of precision. Experience showed networks tolerate lost precision far better than lost range. That is why bfloat16 became the default for training on modern cards, and we trained our model with it.

**float8.** Two variants: e4m3 with more precision and a range up to 448, and e5m2 with more range and less precision. Modern cards compute with them directly, and they are used for training and running large models, with a scale per matrix that brings its numbers into the narrow range. Below eight bits we move from floating-point numbers to integers with a scale, the subject of the next lesson.

## Work it out by hand

The number 1000.3 in bfloat16. $1000.3 = 1.9537 \times 2^9$. We have seven fraction bits, 128 steps between $2^9 = 512$ and $2^{10} = 1024$, so the step is $512 / 128 = 4$. The nearest multiple of 4 is 1000, so 1000 is stored with an error of 0.3. In float16, ten bits: the step is $512 / 1024 = 0.5$, so 1000.5 is stored. In float32 the step is $512 / 2^{23} \approx 0.00006$, so it is stored almost as is.

## Try it in code

```python
import struct
import torch

for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):
    info = torch.finfo(dtype)
    print(f"{str(dtype):20} bits={info.bits:2} max={info.max:<12.4g} smallest normal={info.tiny:<10.3g} step at 1={info.eps:.3g}")

bits = format(struct.unpack(">I", struct.pack(">f", -6.5))[0], "032b")
print("-6.5 in float32:", bits[0], bits[1:9], bits[9:])

for value in (1000.3, 0.1, 70000.0, 1e-8):
    row = {str(d).split(".")[1]: torch.tensor(value).to(d).float().item() for d in (torch.float16, torch.bfloat16, torch.float8_e4m3fn)}
    print(value, row)
```

```text
torch.float32        bits=32 max=3.403e+38    smallest normal=1.18e-38   step at 1=1.19e-07
torch.float16        bits=16 max=6.55e+04     smallest normal=6.1e-05    step at 1=0.000977
torch.bfloat16       bits=16 max=3.39e+38     smallest normal=1.18e-38   step at 1=0.00781
torch.float8_e4m3fn  bits= 8 max=448          smallest normal=0.0156     step at 1=0.125
torch.float8_e5m2    bits= 8 max=5.734e+04    smallest normal=6.1e-05    step at 1=0.25
-6.5 in float32: 1 10000001 10100000000000000000000
1000.3 {'float16': 1000.5, 'bfloat16': 1000.0, 'float8_e4m3fn': nan}
0.1 {'float16': 0.0999755859375, 'bfloat16': 0.10009765625, 'float8_e4m3fn': 0.1015625}
70000.0 {'float16': inf, 'bfloat16': 70144.0, 'float8_e4m3fn': nan}
1e-08 {'float16': 0.0, 'bfloat16': 1.0011717677116394e-08, 'float8_e4m3fn': 0.0}
```

Note that 70000 becomes infinity in float16 and stays close in bfloat16, and that float8 cannot hold 1000.3 or 70000 at all: they exceed its range and turn into nan. The number $10^{-8}$ becomes zero in float16 and survives in bfloat16. Now our model: what happens to its loss if we store its weights in sixteen bits?

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from labs.llm.report import load
from labs.llm.train import evaluate

valid = np.fromfile(Path("datasets/tokens/valid.bin"), dtype=np.uint16)
model, _ = load("runs/10m/best.pt", "cuda")
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    stored = copy.deepcopy(model).to(dtype).float()      # store, then back to float32, to measure storage alone
    size = sum(p.numel() for p in model.parameters()) * torch.finfo(dtype).bits / 8 / 1e6
    print(f"{str(dtype):15} size={size:5.1f} MB validation loss={evaluate(stored, valid, 256, 'cuda'):.4f}")
```

```text
torch.float32   size= 40.4 MB validation loss=3.3129
torch.float16   size= 20.2 MB validation loss=3.3129
torch.bfloat16  size= 20.2 MB validation loss=3.3128
```

The loss did not change in the fourth digit. Storing weights in sixteen bits is almost free: half the size with no real loss. That is why most models are published in bfloat16 today. The real question starts below eight bits.

## Common mistakes

- **Training in float16 without loss scaling.** Small gradients become zero.
- **Summing many numbers in bfloat16.** Errors accumulate. Sums inside the processor are computed in float32.
- **Confusing range and precision.** bfloat16 has a wider range than float16 and less precision.
- **Computing size from the parameter count alone.** Multiply by the bytes per number.
- **float8 without a scale.** Numbers outside the range become nan or are clipped.

## Exercises

**1.** A thirteen-billion-parameter model. How much memory do its weights need in float32, bfloat16 and float8?

<details>
<summary>Solution</summary>

52, 26 and 13 gigabytes.

</details>

**2.** What is the step between neighbouring numbers near 100 in bfloat16?

<details>
<summary>Solution</summary>

$100$ lies between $64 = 2^6$ and $128$. The step is $64 / 128 = 0.5$.

</details>

**3.** Why does training tolerate bfloat16 better than float16?

<details>
<summary>Solution</summary>

Because bfloat16 has the same range as float32, so small gradients do not become zero and large sums do not become infinity. The lost precision is tolerated because training steps are small and many.

</details>

## Summary

- A floating-point number: a sign, an exponent for range and a fraction for precision.
- bfloat16 has float32's range and two digits of precision, and is the training default.
- float8 needs a scale per matrix.
- Storing our model in sixteen bits halved its size with no change in loss.

## References

1. IEEE, [IEEE 754-2019 Standard for Floating-Point Arithmetic](https://standards.ieee.org/ieee/754/6210/)
2. Kalamkar et al. (2019), [A Study of BFLOAT16 for Deep Learning Training](https://arxiv.org/abs/1905.12322)
3. Micikevicius et al. (2022), [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/01-number-formats.md) · [Previous: Is the difference real?](../18-evaluation/06-statistical-significance.md) · [Next: Quantization from scratch](../19-optimization/02-quantization.md)
<!-- /nav -->
