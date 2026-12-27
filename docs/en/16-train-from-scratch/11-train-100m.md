<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/11-train-100m.md) · [Previous: Train a 10M model](../16-train-from-scratch/10-train-10m.md) · [Next: When training fails](../16-train-from-scratch/12-training-failures.md)
<!-- /nav -->

# Planning a 100M model

## What you will learn

- How to scale the project ten times: data, memory, time and money.
- Gradient accumulation to reach a large batch with little memory.
- How to decide before you spend: a small experiment that predicts the large one.

## The problem

You trained two models: one million and ten million. The natural next step is a hundred million, the size at which models start writing coherent paragraphs. But this step is different: it needs seventy times more data than we collected, and days on a single card. This lesson writes the whole plan in numbers. We say it plainly: we did not train a 100M model in this path, so every number here is a calculation or an estimate, not a measured result.

## An everyday example

A small restaurant succeeds, and its owner thinks about a branch ten times bigger. Multiplying everything by ten is not enough: the kitchen needs a different system, the current supplier is not enough, and rent becomes the biggest cost. They first try the new recipes in the small kitchen, then calculate, then decide.

## The idea in a picture

```mermaid
flowchart LR
    S["1M and 10M runs"] --> L["Loss against size"]
    L --> P["Prediction: 100M loss"]
    D["Data: 2 billion tokens"] --> C["Decision"]
    P --> C
    M["Memory, time, money"] --> C
```

## Explanation

**The design.** We grow the width to 768, the layers to 12, the heads to 12 and the context to 512, and keep the vocabulary at 8192. The blocks hold $12 \times 12 \times 768^2 = 85$ million and the token table 6.3 million, about 92 million in total. Growing the vocabulary to 32 thousand would make the token table 25 million, acceptable at this size, but it means training a new tokenizer.

**The data.** By Chinchilla we need about 1.8 billion tokens. Ours are 29 million. The whole Arabic Wikipedia, after the same cleaning rules, gives about 170 million characters, and the whole English one several billion. So the options are a mostly English model, or extra Arabic sources with suitable licences, such as open web text collections, with stricter cleaning because the web is lower quality than Wikipedia. Or we accept less data and repeat it, knowing that repetition helps less after four times.

**Memory.** Fixed: $92 \times 10^6 \times 16 = 1.5$ gigabytes. Block activations for a batch of 8 and a context of 512: $34 \times 8 \times 512 \times 768 \times 12 = 1.3$ gigabytes, and the output matrix about 270 megabytes. About 3 gigabytes in total, so it fits in 6. But a batch of 8 sentences is very small: 4096 tokens. Models this size usually train with batches of half a million tokens.

**Gradient accumulation.** The solution is to pass several small batches and add up their gradients without updating the weights, then update once. The forward and backward pass of each small batch does not change, so memory does not change, but the step is computed on a larger batch. We divide each loss by the number of small batches so the sum is a mean. The only cost is that each update step takes longer.

**Time and money.** We measured about 300 thousand tokens per second for the 10M model on a shared card. A model ten times larger is about ten times slower per token, but it keeps the card busier, so we expect 30 to 60 thousand tokens per second. 1.8 billion tokens then take 8 to 17 hours on our card. In the cloud, with a large card five times faster at about two dollars an hour, the cost is a few dollars. The most expensive part of the project is not compute but collecting and cleaning the data.

**Predict before you spend.** You have two results on the same data: 1M and 10M. Plot the loss against the logarithm of size. Scaling laws say the relationship is close to a straight line in this plot, so you can extend the line to get a rough estimate of the 100M loss. Two points alone are not enough for a reliable prediction: add a third run at 3M before any costly decision.

## Work it out by hand

A small batch of 8 sentences with a context of 512 gives 4096 tokens. We want about 260 thousand tokens per step: $260000 / 4096 \approx 64$ small batches per step. 1.8 billion tokens divided by 262144 tokens per step gives about 6900 update steps.

## Try it in code

```python
import torch
from labs.llm.model import GPT, Config

config = Config(vocab=8192, context=512, width=768, layers=12, heads=12)
n = sum(p.numel() for p in GPT(config).parameters())
tokens = 20 * n
print(f"parameters={n / 1e6:.0f}M chinchilla tokens={tokens / 1e9:.1f}B fixed memory={16 * n / 1e9:.1f} GB")
for rate in (30e3, 60e3):
    print(f"at {rate / 1e3:.0f}k tokens/s: {tokens / rate / 3600:.0f} hours")

torch.manual_seed(0)
small = GPT(Config(vocab=50, context=16, width=32, layers=2, heads=4))
x = torch.randint(0, 50, (8, 17))

small.zero_grad()
small(x[:, :-1], x[:, 1:])[1].backward()
whole = [p.grad.clone() for p in small.parameters()]

small.zero_grad()
for part in x.chunk(4):                                   # 4 small batches of 2 sentences
    (small(part[:, :-1], part[:, 1:])[1] / 4).backward()  # gradients add up in .grad
print("accumulated equals whole batch:", all(torch.allclose(a, p.grad, atol=1e-6) for a, p in zip(whole, small.parameters())))
```

```text
parameters=92M chinchilla tokens=1.8B fixed memory=1.5 GB
at 30k tokens/s: 17 hours
at 60k tokens/s: 8 hours
accumulated equals whole batch: True
```

The actual count matches the calculation: 92 million, and 1.8 billion tokens. Accumulation gives the same gradient as the whole batch. Note that this holds because every sentence has the same length, so the four means carry the same weight.

## Common mistakes

- **Scaling without a third point.** Two points draw any line.
- **Forgetting to divide by the number of small batches.** The gradient grows with their count, acting like a larger learning rate.
- **Repeating small data twenty times.** The model memorises and does not learn.
- **Counting only the card's cost.** Collecting and cleaning data and evaluating the model take most of the time.
- **Publishing a number that was not measured.** The plan is an estimate until the model is actually trained.

## Exercises

**1.** Your memory fits only 4 sentences at a context of 512, and you want 128 sentences per step. How many small batches do you accumulate, and what do you divide by?

<details>
<summary>Solution</summary>

32 small batches, and you divide each loss by 32.

</details>

**2.** The validation loss was 4.48 for the 1M model and 3.31 for the 10M model. If the straight line against log size continues, what do you expect for 100M?

<details>
<summary>Solution</summary>

It fell 1.17 per tenfold, so about 2.1. This is a very optimistic estimate: the curve usually flattens, and the 10M model already repeated our data four times, so a 100M model on the same data would memorise before reaching that number.

</details>

**3.** Why is a larger model faster than expected per parameter on the card?

<details>
<summary>Solution</summary>

Because its operations are larger, so they keep all the card's units busy, and less time is lost launching many small operations.

</details>

## Summary

- A 100M model needs about two billion tokens, seventy times our data.
- Memory fits with a small batch, and gradient accumulation gives a large batch with the same memory.
- The time is hours on one card, and the biggest cost is the data.
- Predict from small runs with at least three points before any large spend.

## References

1. Hoffmann et al. (2022), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
2. Muennighoff et al. (2023), [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)
3. Penedo et al. (2024), [The FineWeb Datasets](https://arxiv.org/abs/2406.17557)
4. Hugging Face, [Performing gradient accumulation](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/11-train-100m.md) · [Previous: Train a 10M model](../16-train-from-scratch/10-train-10m.md) · [Next: When training fails](../16-train-from-scratch/12-training-failures.md)
<!-- /nav -->
