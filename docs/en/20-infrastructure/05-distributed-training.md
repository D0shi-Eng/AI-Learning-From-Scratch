<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/05-distributed-training.md) · [Previous: Cloud and cost](../20-infrastructure/04-cloud-and-cost.md) · [Next: Energy and monitoring](../20-infrastructure/06-energy-and-monitoring.md)
<!-- /nav -->

# Distributed training

## What you will learn

- Data parallelism (DDP): every card holds a full copy, and gradients are combined.
- Sharding the state (ZeRO and FSDP), and tensor and pipeline parallelism.
- Gradient accumulation: a large batch in small memory.

## The problem

A 7-billion model needs 112 gigabytes to train before activations, and no single card is that large. Even if it fit, a month of compute on one card is far too long. The solution is to spread the work across several cards. But cards need to communicate, and communication is slow compared with compute. Every distribution method trades the memory it saves against the communication it costs.

## An everyday example

Marking a thousand exam papers. Method one: each marker takes a quarter of the papers with the full answer key, and at the end they combine the marks: data parallelism. Method two: the answer key is huge, so each marker keeps a quarter of it and borrows the rest from colleagues when needed: FSDP. Method three: each marker marks one question and passes the paper on: pipeline parallelism.

## The idea in a picture

```mermaid
flowchart TB
    B["Batch split over 4 cards"] --> G1["GPU 0"] & G2["GPU 1"] & G3["GPU 2"] & G4["GPU 3"]
    G1 & G2 & G3 & G4 --> R["all-reduce: average the gradients"]
    R --> U["Every card updates its copy with the same gradient"]
```

## Explanation

**Data parallelism.** Every card holds the whole model and takes part of the batch. After the backward pass, the cards exchange gradients and average them (all-reduce), so each updates its copy with the same gradient and the copies stay identical. Mathematically the result equals training with the full batch on one card. This is what PyTorch's `DistributedDataParallel` does, overlapping communication with compute.

**ZeRO and FSDP.** In data parallelism every card duplicates the whole fixed part: 16 bytes per parameter. ZeRO shards it: each card stores part of the optimiser state, then of the gradients, then of the weights themselves, and borrows the rest when needed. With 8 cards memory shrinks about 8 times, at the cost of more communication. PyTorch's `FullyShardedDataParallel` implements this idea.

**Tensor and pipeline parallelism.** Tensor parallelism splits every matrix across several cards, each multiplying a part, and needs very fast links inside one machine. Pipeline parallelism puts different layers on different cards, and passes a stream of small batches through like a production line so cards do not wait. Huge models combine all three.

**Gradient accumulation.** No extra cards: we split the large batch into small parts, add up their gradients, and update once. The result is like the large batch, the memory is that of the small part, and the price is time: the parts are computed one after another. It is data parallelism on one card across time instead of space.

## Work it out by hand

Ring all-reduce over $p$ cards: each card sends and receives about $2(p-1)/p$ of the gradient size. A 7-billion model with bfloat16 gradients of 14 gigabytes, on 8 cards: each card sends $2 \times 7/8 \times 14 = 24.5$ gigabytes per step. Over a 400 gigabyte-per-second link that takes about 0.06 seconds, and over an ordinary 1.25 gigabyte-per-second network (10 gigabit) about 20 seconds. That is why cards need fast links.

## Try it in code

```python
import copy
import torch
from labs.llm.model import GPT, Config

torch.manual_seed(0)
model = GPT(Config(vocab=100, context=16, width=32, layers=2, heads=4))
tokens = torch.randint(0, 100, (8, 17))
x, y = tokens[:, :-1], tokens[:, 1:]

def gradients(m):
    return torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])

full = copy.deepcopy(model)
full(x, y)[1].backward()
reference = gradients(full)

# simulated data parallelism: 4 "cards" each with part of the batch, then average
workers = [copy.deepcopy(model) for _ in range(4)]
for worker, part_x, part_y in zip(workers, x.chunk(4), y.chunk(4)):
    worker(part_x, part_y)[1].backward()
averaged = torch.stack([gradients(w) for w in workers]).mean(0)
print("data parallel equals full batch:", torch.allclose(averaged, reference, atol=1e-6))

# accumulation: same parts on one copy, each loss divided by 4
single = copy.deepcopy(model)
for part_x, part_y in zip(x.chunk(4), y.chunk(4)):
    (single(part_x, part_y)[1] / 4).backward()
print("accumulation equals full batch:", torch.allclose(gradients(single), reference, atol=1e-6))

size_gb, cards = 14, 8
print(f"ring all-reduce traffic per card per step: {2 * (cards - 1) / cards * size_gb:.1f} GB")
```

```text
data parallel equals full batch: True
accumulation equals full batch: True
ring all-reduce traffic per card per step: 24.5 GB
```

All three give the same gradient up to rounding. Note the loss is divided by the number of parts in accumulation: without it the gradient is four times too large. Now the real memory on the card: a batch of 128 directly, and a batch of 128 as four accumulated parts of 32.

> This block needs files on your computer. Create them first with the commands in [Train a 1M model](../16-train-from-scratch/09-train-1m.md).

<!-- skip: needs a graphics card -->
```python
import numpy as np, torch
from labs.llm.model import GPT, SIZES

text = np.memmap("datasets/tokens/train.bin", dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)

def peak(batch, parts):
    torch.manual_seed(0)
    model = GPT(SIZES["10m"]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        for _ in range(parts):
            chunk = torch.from_numpy(np.stack([text[s:s + 257] for s in rng.integers(0, len(text) - 257, batch // parts)]).astype(np.int64)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(chunk[:, :-1], chunk[:, 1:])
            (loss / parts).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return torch.cuda.max_memory_allocated() / 2 ** 20

print(f"batch 128 at once:          {peak(128, 1):5.0f} MiB")
print(f"batch 128 as 4 parts of 32: {peak(128, 4):5.0f} MiB")
```

```text
batch 128 at once:           5965 MiB
batch 128 as 4 parts of 32:  1647 MiB
```

The same batch at about a quarter of the memory. This is what allows large batches on a small card, and it is the first thing to try before thinking about several cards.

## Common mistakes

- **Forgetting to divide the loss in accumulation.** The learning rate effectively multiplies.
- **One seed for all cards when splitting data.** Every card sees the same data.
- **Saving the model from every card.** Save from one card only.
- **Tensor parallelism over a slow network.** Communication eats the whole gain.
- **Distributing before exhausting simple fixes.** Accumulation, mixed precision and checkpointing first.

## Exercises

**1.** A target batch of 512 and the card fits 64. How many parts do you accumulate?

<details>
<summary>Solution</summary>

$512 / 64 = 8$ parts, dividing each loss by 8.

</details>

**2.** How much fixed-part memory per card for a 7-billion model with full ZeRO on 16 cards?

<details>
<summary>Solution</summary>

$112 / 16 = 7$ gigabytes per card, instead of 112.

</details>

**3.** Why does data parallelism match full-batch training?

<details>
<summary>Solution</summary>

Because the gradient of the batch-mean loss equals the average of the gradients of its equal parts, and the same update is applied to every copy.

</details>

## Summary

- Data parallelism: a full copy per card and averaged gradients.
- ZeRO and FSDP shard the state to save memory at the cost of communication.
- Tensor and pipeline parallelism for models that do not fit.
- Gradient accumulation: the same batch at a quarter of the memory in our measurement.

## References

1. Li et al. (2020), [PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704)
2. Rajbhandari et al. (2019), [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
3. Shoeybi et al. (2019), [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)
4. Huang et al. (2018), [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/05-distributed-training.md) · [Previous: Cloud and cost](../20-infrastructure/04-cloud-and-cost.md) · [Next: Energy and monitoring](../20-infrastructure/06-energy-and-monitoring.md)
<!-- /nav -->
