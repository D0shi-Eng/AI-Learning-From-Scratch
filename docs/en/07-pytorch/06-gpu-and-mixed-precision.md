<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/06-gpu-and-mixed-precision.md) · [Previous: Dataset and DataLoader](../07-pytorch/05-datasets-and-loaders.md) · [Next: Saving models and reproducing results](../07-pytorch/07-saving-and-reproducibility.md)
<!-- /nav -->

# GPUs and mixed precision

## What you will learn

- When a graphics card speeds up your work and when it does not.
- Measuring time and memory on the card correctly.
- Mixed precision: `bfloat16`, `float16` and the difference.

## The problem

You bought a powerful card, moved your model to it, and it got slower! Or `CUDA out of memory` appeared in the first minute. Or you timed a huge multiplication and it took almost nothing. The card is a tool with its own habits, and understanding three things about it solves most problems: transfer, asynchronous work and memory.

## An everyday example

The processor is a brilliant professor who solves any problem quickly, one after another. The card is a stadium of ten thousand pupils who each know only addition and multiplication. With a million multiplications, the stadium wins by a huge margin. For five problems, you waste your time walking there, handing out papers and collecting them. And the paper must fit in the stadium: that is memory.

## The idea in a picture

```mermaid
flowchart LR
    C["Processor"] -->|"data transfer: slow"| M["Card memory"]
    M --> G["Thousands of units in parallel"]
    G --> M
    C -.->|"queues commands and does not wait"| G
```

## Explanation

**Transfer.** The road between the computer's memory and the card's is far slower than the card's own memory. Move the model once and the batch once per step, and do not go back and forth inside the loop.

**Asynchronous work.** When you write `a @ b` on the card, the processor queues the command and moves on at once. So timing with `time` alone is wrong: it measures queueing and not execution. Call `torch.cuda.synchronize()` before each reading of the clock.

**Memory during training** goes to four things: the weights, the gradients (the size of the weights), Adam's state (twice the weights), and intermediate values that grow with batch size. If memory runs out, try in order: a smaller batch with gradient accumulation, then mixed precision, then **gradient checkpointing**, which recomputes intermediate values instead of keeping them.

**Mixed precision.** Most network computation does not need 32 bits. The two 16-bit types share their bits differently:

| | Largest value | Significant digits | Note |
|---|---|---|---|
| `float32` | $3.4 \times 10^{38}$ | about 7 | the reference |
| `bfloat16` | $3.4 \times 10^{38}$ | 2 to 3 | same range with less detail, the easiest |
| `float16` | 65504 | 3 to 4 | needs a GradScaler so small gradients are not lost |

`torch.autocast` picks a suitable type for each operation: matrix products in 16 bits, and sensitive operations such as softmax in 32. The weights stay in `float32`. If your card supports `bfloat16`, use it, since it usually needs no GradScaler.

## Work it out by hand

A model with 100 million parameters, using Adam and `float32`: weights 0.4 gigabytes, gradients 0.4, Adam's state 0.8. The total is 1.6 gigabytes **before** any intermediate value. This part does not change with batch size.

## Try it in code

We start with what runs on any machine: the limits of each type.

```python
import torch

for name, dtype in [("float32", torch.float32), ("bfloat16", torch.bfloat16), ("float16", torch.float16)]:
    print(f"{name:8} largest={torch.finfo(dtype).max:.3g}  1 + 0.001 = {(torch.tensor(1.0, dtype=dtype) + 0.001).item():.6f}")
print("70000 in float16:", torch.tensor(70000.0).half().item(), "  1e-8 in float16:", torch.tensor(1e-8).half().item())
```

```text
float32  largest=3.4e+38  1 + 0.001 = 1.001000
bfloat16 largest=3.39e+38  1 + 0.001 = 1.000000
float16  largest=6.55e+04  1 + 0.001 = 1.000977
70000 in float16: inf   1e-8 in float16: 0.0
```

The next two blocks need a graphics card. The output comes from an RTX 5060 Ti that was running another model at the same time, and the speed figures change from run to run, so read the direction and not the value.

<!-- skip: needs a graphics card -->
```python
import time

def seconds(work, on_card, repeat=50):
    times = []
    for _ in range(repeat):
        if on_card: torch.cuda.synchronize()
        start = time.perf_counter()
        work()
        if on_card: torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return sorted(times)[repeat // 2]                 # the median

for n in (16, 2048):
    a = torch.randn(n, n)
    b = a.to("cuda")
    cpu, card = seconds(lambda: a @ a, False), seconds(lambda: b @ b, True)
    print(f"{n:4}x{n:<4} faster on the {'card' if card < cpu else 'processor'} by {max(cpu, card) / min(cpu, card):.0f}x")
```

```text
16x16   faster on the processor by 9x
2048x2048 faster on the card by 5x
```

The small matrix is faster on the processor and the large one far faster on the card. Now memory and mixed precision in real training steps:

<!-- skip: needs a graphics card -->
```python
from torch import nn

def training(use_bf16, steps=5, batch=8192):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 10)).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.randn(batch, 512, device="cuda"), torch.randint(0, 10, (batch,), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for _ in range(steps):
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    return sum(p.numel() for p in model.parameters()), loss.item(), torch.cuda.max_memory_allocated() / 1e6

for use_bf16 in (False, True):
    count, loss, peak = training(use_bf16)
    print(f"bfloat16={use_bf16!s:5} loss={loss:.3f} peak memory={peak:.0f} MB")
print(f"weights + gradients + Adam = {count * 4 * 4 / 1e6:.0f} MB")
```

```text
bfloat16=False loss=1.994 peak memory=451 MB
bfloat16=True  loss=1.994 peak memory=303 MB
weights + gradients + Adam = 84 MB
```

The loss reached the same level with less intermediate memory. The fixed part (weights, gradients and Adam) did not change, so the saving grows with batch size.

## Common mistakes

- **Timing without `synchronize`.**
- **Keeping the loss in a list without `.item()`**, so memory slowly fills.
- **Using `float16` without a GradScaler.** Small gradients become zero.
- **Relying on `empty_cache()` to solve full memory.** It returns unused memory to the system and does not reduce what your model needs.

## Exercises

**1.** How much fixed memory does training a 1.5-billion-parameter model need with Adam and `float32`? Does it fit in 16 gigabytes?

<details>
<summary>Solution</summary>

$1.5 \times 16 = 24$ gigabytes. It does not fit. We need methods such as LoRA, lower-precision storage or several cards.

</details>

**2.** Your memory fits a batch of 16 and you want the effect of 128. What do you do?

<details>
<summary>Solution</summary>

Accumulate gradients over 8 batches, dividing the loss by 8, then update once.

</details>

**3.** The card is only 30% busy during training. What do you check first?

<details>
<summary>Solution</summary>

The data pipeline: time the data loader alone. Then the batch size, then `.item()` or repeated transfers inside the loop.

</details>

## Summary

- The card is strong only on large parallel work.
- Use `synchronize` before any timing.
- The fixed part of training memory with Adam is about 16 bytes per parameter.
- Start with `bfloat16` if your card supports it.

## References

1. PyTorch, [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
2. PyTorch, [Automatic Mixed Precision package](https://docs.pytorch.org/docs/stable/amp.html)
3. Micikevicius et al. (2017), [Mixed Precision Training](https://arxiv.org/abs/1710.03740)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/06-gpu-and-mixed-precision.md) · [Previous: Dataset and DataLoader](../07-pytorch/05-datasets-and-loaders.md) · [Next: Saving models and reproducing results](../07-pytorch/07-saving-and-reproducibility.md)
<!-- /nav -->
