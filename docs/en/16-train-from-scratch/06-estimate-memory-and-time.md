<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/06-estimate-memory-and-time.md) · [Previous: Design the architecture](../16-train-from-scratch/05-design-the-architecture.md) · [Next: Write the transformer line by line](../16-train-from-scratch/07-write-the-model.md)
<!-- /nav -->

# Estimate memory and time

## What you will learn

- Splitting training memory into weights, gradients, optimiser and activations.
- Calculating the memory before running, then comparing it with a measurement.
- Estimating training time from a measured speed, not from the specification.

## The problem

The worst moment in training is when it stops after an hour with an "out of memory" error, or when you discover after a day that training will take a week. The card we use in this path runs another model at the same time, so about 6 gigabytes of its 16 are available. We need to know before running whether the model fits and how long it will take.

## An everyday example

Before a long trip you calculate the fuel: distance divided by consumption. But you do not use the brochure figure, you use what you measured on past trips with traffic and luggage, and you leave a margin. Estimating training is the same: calculate memory by formula, measure speed with a short trial, multiply, and leave a margin.

## The idea in a picture

```mermaid
flowchart LR
    W["Weights 4 B"] --> T["Fixed memory 16 B per parameter"]
    G["Gradients 4 B"] --> T
    A["Adam: two moments 8 B"] --> T
    T --> M["Total"]
    X["Activations: grow with batch and context"] --> M
```

## Explanation

**Fixed memory.** Each parameter needs 4 bytes for its weight in `float32`, 4 for its gradient and 8 for Adam's two moments. That is 16 bytes per parameter, whatever the batch. A 10M model then needs only 160 megabytes. This part is small for our models and huge for large ones: a seven-billion-parameter model needs 112 gigabytes for this part alone.

**Activations.** In the forward pass PyTorch keeps the outputs of layers to use them in the backward pass. Their size grows with the batch $B$, the context length $T$, the width $d$ and the number of layers $L$: each block keeps about $34BTd$ bytes in `bfloat16`, and the output matrix keeps $BTV$ numbers. Note that the last is large: a batch of 32, a context of 256 and a vocabulary of 8192 give 67 million numbers, 268 megabytes in `float32`, more than the whole model.

**Do not trust the formula alone.** Libraries reserve extra memory for temporary operations and keep freed memory to reuse it. So we measure the peak with `torch.cuda.max_memory_allocated` after a few steps and compare it with the calculation. If they differ a lot, our understanding is wrong somewhere.

**Time.** We run 60 steps, ignore the first 10 because they include setup, and average the rest. From that we get tokens per second, then divide the number of tokens we need by it. Operations per second equal $6N$ times tokens per second, and dividing by the card's peak tells us how much of it we use. For small models this share is low, because time goes into launching many small operations rather than into computation itself.

**The margin.** Add 20% for evaluation and saving, and leave memory for the system and other programs. On a card shared with another model the speed can change from hour to hour, so measure again in the middle of training.

## Work it out by hand

The 10M model with a batch of 32 and a context of 256. Fixed: $10^7 \times 16 = 160$ megabytes. Activations in the blocks: $34 \times 32 \times 256 \times 320 \times 6 = 535$ megabytes. The output: $32 \times 256 \times 8192 = 67$ million numbers, kept about twice (the scores, then the softmax) in `float32`: about 540 megabytes. The total is about 1.2 gigabytes. It fits easily in 6 gigabytes.

## Try it in code

```python
from labs.llm.model import GPT, SIZES

def estimate(config, batch, n):
    fixed = 16 * n
    blocks = 34 * batch * config.context * config.width * config.layers
    output = 2 * 4 * batch * config.context * config.vocab
    return fixed / 1e6, blocks / 1e6, output / 1e6

for name, batch in (("1m", 64), ("10m", 32)):
    config = SIZES[name]
    n = GPT(config).count()
    fixed, blocks, output = estimate(config, batch, n)
    print(f"{name:>3}: fixed={fixed:.0f} MB blocks={blocks:.0f} MB output={output:.0f} MB total={fixed + blocks + output:.0f} MB")

tokens_needed = 115e6
for tokens_per_second in (100e3, 300e3):
    print(f"at {tokens_per_second / 1e3:.0f}k tokens/s: {tokens_needed / tokens_per_second / 60:.0f} minutes")
```

```text
 1m: fixed=16 MB blocks=89 MB output=537 MB total=642 MB
10m: fixed=162 MB blocks=535 MB output=537 MB total=1233 MB
at 100k tokens/s: 19 minutes
at 300k tokens/s: 6 minutes
```

Now the measurement on the card. This block needs a graphics card, and it was measured on an RTX 5060 Ti that was running another model using most of its capacity.

<!-- skip: needs a graphics card -->
```python
import time, torch
from labs.llm.model import GPT, SIZES

for name, batch in (("1m", 64), ("10m", 32)):
    config = SIZES[name]
    torch.manual_seed(0)
    model = GPT(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    x = torch.randint(0, config.vocab, (batch, config.context + 1), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for step in range(60):
        if step == 10:
            torch.cuda.synchronize(); start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x[:, :-1], x[:, 1:])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / 50
    rate = batch * config.context / seconds
    print(f"{name:>3}: peak={torch.cuda.max_memory_allocated() / 1e6:.0f} MB step={seconds * 1e3:.0f} ms "
          f"tokens/s={rate / 1e3:.0f}k flops/s={6 * model.count() * rate / 1e12:.1f}T")
```

```text
 1m: peak=1160 MB step=14 ms tokens/s=584k flops/s=3.4T
10m: peak=1687 MB step=28 ms tokens/s=296k flops/s=18.0T
```

The measurement is about 450 to 520 megabytes above the calculation in both cases. The gap is nearly constant because both cases have the same number of tokens per batch (8192), so the output matrix is the same size. The output is kept in more than two copies: in `bfloat16`, then in `float32` before the loss, then its gradient. This is exactly what measuring reveals: our formula undercounted the copies. The speed is 3.4 and then 18 trillion operations per second, a small part of the card's specification. The larger model keeps the card five times busier, because its operations are larger.

## Common mistakes

- **Counting only the weights.** Gradients and the optimiser multiply the fixed memory by four.
- **Forgetting the output matrix.** With a large vocabulary it is the largest activation in the model.
- **Timing from the first step.** It includes setup and compiling operations, giving a much slower figure.
- **Timing without `synchronize`.** The card runs without waiting, so you time sending the commands, not running them.
- **Calculating from the card's specification.** Use the measured speed.

## Exercises

**1.** How much fixed memory does a one-billion-parameter model need, and does its training fit in 16 gigabytes?

<details>
<summary>Solution</summary>

16 gigabytes for the fixed part alone, so it does not fit with the activations. Solutions: an 8-bit optimiser, splitting the optimiser across several cards, or tuning only a small part of the model as in LoRA.

</details>

**2.** You double the batch from 32 to 64. What happens to the fixed memory and to the activations?

<details>
<summary>Solution</summary>

The fixed memory does not change, and the activations double.

</details>

**3.** The measured speed is 250 thousand tokens per second. How long do 200 million tokens take with a 20% margin?

<details>
<summary>Solution</summary>

$2 \times 10^8 / 2.5 \times 10^5 = 800$ seconds, and with the margin 960 seconds, that is 16 minutes.

</details>

## Summary

- Fixed memory is 16 bytes per parameter with Adam and `float32`.
- Activations grow with the batch and the context, and the output matrix is large with a large vocabulary.
- Measure the peak and the speed with a short trial, ignoring the first steps.
- Work out the time from tokens per second, and add a margin.

## References

1. Korthikanti et al. (2022), [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)
2. Rajbhandari et al. (2019), [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
3. PyTorch, [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/06-estimate-memory-and-time.md) · [Previous: Design the architecture](../16-train-from-scratch/05-design-the-architecture.md) · [Next: Write the transformer line by line](../16-train-from-scratch/07-write-the-model.md)
<!-- /nav -->
