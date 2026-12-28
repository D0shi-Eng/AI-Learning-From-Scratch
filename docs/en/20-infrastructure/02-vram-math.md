<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/02-vram-math.md) · [Previous: CPU, GPU and TPU](../20-infrastructure/01-cpu-gpu-tpu.md) · [Next: Setting up CUDA](../20-infrastructure/03-cuda-setup.md)
<!-- /nav -->

# VRAM arithmetic

## What you will learn

- Computing training memory: weights, gradients, optimiser state and activations.
- Why activations take most of the memory, and how activation checkpointing lowers it.
- Estimating memory for training, tuning and running a seven-billion-parameter model.

## The problem

The most famous error in deep learning: "CUDA out of memory". It appears minutes after loading, and wastes time on random trials: shrink the batch, then shrink it again. Computing memory in advance tells you before running whether the model fits, what takes the space, and which technique saves it.

## An everyday example

A car trip. The fixed luggage has a known size: weights, gradients and optimiser state. But there is also shopping along the way, which grows with the number of passengers and the length of the trip: those are the activations, growing with batch size and text length. If the car fills up, you can leave some shopping behind and buy it again when needed: that is activation checkpointing.

## The idea in a picture

```mermaid
flowchart LR
    W["Weights: 4 bytes per parameter"]
    G["Gradients: 4"]
    A["Adam: momentum and variance 8"]
    X["Activations: × batch × length × layers"]
    W & G & A --> F["Fixed: 16 bytes per parameter"]
    X --> V["Variable: grows with batch"]
```

## Explanation

**The fixed part.** In mixed-precision training with AdamW: float32 weights take four bytes, gradients four, and Adam's state, the momentum and the variance, eight. The total is 16 bytes per parameter, before any activations. A seven-billion-parameter model therefore needs 112 gigabytes for the fixed part alone.

**Activations.** In the forward pass PyTorch keeps the outputs of every layer, because the backward pass needs them to compute gradients. Their size is proportional to batch × length × width × layers, plus the logits: batch × length × vocabulary. In our model the vocabulary is 8192 and the width only 320, so the logits alone are twenty-five times larger than a whole layer's activations.

**Activation checkpointing.** We do not keep activations inside the blocks, only each block's input. In the backward pass we recompute the block from its input. The price is about a third more computation, and the saving grows with the number of layers. But it does not touch the logits, so if they are the largest part, as in our model, the saving stays limited.

**Tuning and running.** Full tuning needs the same memory as training. LoRA needs gradients and optimiser state only for its few parameters, so bfloat16 weights suffice: two bytes per parameter. QLoRA needs about half a byte. Running needs the weights plus the KV cache from the previous module.

## Work it out by hand

Our model has 10.1 million parameters: the fixed part is $10.1 \times 10^6 \times 16 = 162$ million bytes. The logits for a batch of 32 and length 256: $32 \times 256 \times 8192 = 67$ million numbers. In bfloat16 inside autocast, then a float32 copy for the loss and its gradients: about $67 \times 10^6 \times (2 + 4 + 4) = 671$ million bytes. That alone is more than four times the fixed part.

## Try it in code

```python
def training_memory_gb(params, bytes_per_param=16):
    return params * bytes_per_param / 1e9

def run_memory_gb(params, bits, layers, kv_heads, head_width, context, batch=1):
    weights = params * bits / 8
    cache = 2 * layers * kv_heads * head_width * 2 * context * batch
    return weights / 1e9, cache / 1e9

seven_b = 7e9
print(f"full training or tuning, AdamW mixed precision: {training_memory_gb(seven_b):.0f} GB + activations")
print(f"LoRA, frozen bf16 base: {training_memory_gb(seven_b, 2):.0f} GB + small adapters + activations")
print(f"QLoRA, NF4 base: {training_memory_gb(seven_b, 4.5 / 8):.1f} GB + small adapters + activations")
for bits in (16, 8, 4.5):
    w, kv = run_memory_gb(seven_b, bits, layers=32, kv_heads=8, head_width=128, context=8192)
    print(f"running at {bits:>4} bits: weights {w:.1f} GB + KV cache {kv:.1f} GB at 8k context")

ours = 10_101_760
logits = 32 * 256 * 8192
print(f"our model: fixed part {ours * 16 / 1e6:.0f} MB, logits at batch 32 about {logits * 10 / 1e6:.0f} MB")
```

```text
full training or tuning, AdamW mixed precision: 112 GB + activations
LoRA, frozen bf16 base: 14 GB + small adapters + activations
QLoRA, NF4 base: 3.9 GB + small adapters + activations
running at   16 bits: weights 14.0 GB + KV cache 1.1 GB at 8k context
running at    8 bits: weights 7.0 GB + KV cache 1.1 GB at 8k context
running at  4.5 bits: weights 3.9 GB + KV cache 1.1 GB at 8k context
our model: fixed part 162 MB, logits at batch 32 about 671 MB
```

Running at four bits fits a seven-billion model in an eight-gigabyte card, while training it fully needs several large cards. Now we measure our model's real peak memory at three batch sizes, with and without activation checkpointing:

> This block needs files on your computer. Create them first with the commands in [Train a 1M model](../16-train-from-scratch/09-train-1m.md).

<!-- skip: needs a graphics card -->
```python
import numpy as np, torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from labs.llm.model import GPT, SIZES

text = np.memmap("datasets/tokens/train.bin", dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)

def peak_memory(batch, use_checkpoint):
    torch.manual_seed(0)
    model = GPT(SIZES["10m"]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        chunk = torch.from_numpy(np.stack([text[s:s + 257] for s in rng.integers(0, len(text) - 257, batch)]).astype(np.int64)).cuda()
        x, y = chunk[:, :-1], chunk[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.tokens(x) + model.positions(torch.arange(256, device="cuda"))
            for block in model.blocks:
                h = checkpoint(block, h, use_reentrant=False) if use_checkpoint else block(h)
            loss = F.cross_entropy(model.head(model.norm(h)).flatten(0, 1).float(), y.flatten())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return torch.cuda.max_memory_allocated() / 2 ** 20

for batch in (8, 32, 128):
    print(f"batch {batch:3}: peak {peak_memory(batch, False):5.0f} MiB, with checkpointing {peak_memory(batch, True):5.0f} MiB")
```

```text
batch   8: peak   485 MiB, with checkpointing   355 MiB
batch  32: peak  1481 MiB, with checkpointing   985 MiB
batch 128: peak  5455 MiB, with checkpointing  3513 MiB
```

Memory grows roughly linearly with batch, and the fixed part is small beside it. Checkpointing saved only about a third, because the logits, which it does not touch, are the largest part for us. In large models with dozens of wide layers the saving is much larger.

## Common mistakes

- **Counting the weights only.** Training needs at least four times as much before activations.
- **Forgetting the logits.** With a large vocabulary they can be the largest part.
- **Forgetting PyTorch's reserved memory.** Reserved exceeds used, and nvidia-smi shows the reserved amount.
- **Growing the batch to speed up training until memory fills.** Use gradient accumulation instead, as in lesson five.
- **Ignoring what another program uses on the same card.**

## Exercises

**1.** A one-billion-parameter model. How much memory does the fixed part need in full training, and does it fit in a 16-gigabyte card?

<details>
<summary>Solution</summary>

16 gigabytes for the fixed part alone, so it does not fit with any activations. Options: an 8-bit optimiser, LoRA, or several cards.

</details>

**2.** How large are the logits for a batch of 8, length 4096 and a 128k vocabulary in float32?

<details>
<summary>Solution</summary>

$8 \times 4096 \times 128{,}000 \times 4 = 16.8$ gigabytes. That is why modern libraries compute the loss in chunks without forming the whole logits.

</details>

**3.** Why did checkpointing save only a third in our model?

<details>
<summary>Solution</summary>

Because it saves the blocks' activations, and the logits are larger than all of them and stay stored.

</details>

## Summary

- The fixed part of training is 16 bytes per parameter with AdamW.
- Activations grow with batch and length, and the logits may be the largest.
- Activation checkpointing recomputes to save memory.
- LoRA, QLoRA and quantisation change the whole calculation, so compute before running.

## References

1. Rajbhandari et al. (2019), [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
2. Chen et al. (2016), [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)
3. Korthikanti et al. (2022), [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)
4. PyTorch, [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/02-vram-math.md) · [Previous: CPU, GPU and TPU](../20-infrastructure/01-cpu-gpu-tpu.md) · [Next: Setting up CUDA](../20-infrastructure/03-cuda-setup.md)
<!-- /nav -->
