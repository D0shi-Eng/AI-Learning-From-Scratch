<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/06-serving-throughput.md) · [Previous: Pruning](../19-optimization/05-pruning.md) · [Next: CPU, GPU and TPU](../20-infrastructure/01-cpu-gpu-tpu.md)
<!-- /nav -->

# Serving speed and batching

## What you will learn

- The key-value cache: why we do not recompute the whole text for every token.
- The difference between latency and throughput, and the role of batching.
- Computing KV cache memory, and the ideas of PagedAttention and continuous batching.

## The problem

Our model's `generate` passes the whole text through the model to generate every new token. To generate 200 tokens after a 16-token prompt, we compute attention for 16 positions, then 17, then 18, up to 216. Most of this is repetition: the keys and values of earlier tokens do not change. In real serving many requests arrive at once, and the question is not the speed of one request but tokens per second across all users.

## An everyday example

A writer dictates a letter to a secretary. If the secretary rewrote the letter from the start with every new word, the work would get slower as it grew. A smart secretary keeps what is written and adds only the new word. And with ten writers, they write for all of them together, one word for each per round, getting more done per hour, even if each letter is a little slower.

## The idea in a picture

```mermaid
flowchart TB
    P["The whole prompt once"] -->|"store k and v per layer"| C["KV cache"]
    N["The new token alone"] --> A["Attention over the whole cache"]
    C --> A
    A -->|"append the new k and v"| C
    A --> O["Next token"]
```

## Explanation

**The cache.** In attention, each token computes a query $q$ and compares it with the keys $k$ of all earlier tokens, then takes an average of their values $v$. The keys and values of earlier tokens do not change when a new token arrives, because the model is causal. So we store them in a cache per layer and pass the new token alone: it computes its own $q, k, v$, appends $k, v$ to the cache, and computes its attention over the whole cache. The computation per token becomes nearly constant instead of growing with the text length.

**The price of the cache.** The cache grows with length and the number of requests: for each token, in each layer, a key and a value as wide as the model. In large models this memory exceeds the weights themselves at long contexts. That is why techniques such as GQA appeared, where several query heads share one key and value, shrinking the cache several times.

**Latency and throughput.** Latency: how long a single user waits per token. Throughput: how many tokens the server produces per second across all users. Generating one token for one request does not keep the card busy: most of the time is spent waiting for weights to be read from memory or for Python instructions. If we gather many requests into one batch, we read the weights once and use them for all requests, so throughput grows a lot and each step's time rises a little.

**Modern servers.** vLLM stores the cache in small fixed-size pages, like operating-system memory (PagedAttention), so it does not reserve the maximum context for every request, and fits more requests. Continuous batching admits a new request into the batch as soon as another finishes, instead of waiting for the whole batch to end.

## Work it out by hand

Our model's cache: 6 layers, width 320, a key and a value, bfloat16 at two bytes: $6 \times 2 \times 320 \times 2 = 7{,}680$ bytes per token. For a 256-token context and a batch of 32: $7680 \times 256 \times 32 = 63$ million bytes. An eight-billion-parameter model with 32 layers and 8 key heads of width 128 (GQA): $32 \times 2 \times 8 \times 128 \times 2 = 131{,}072$ bytes per token, so an 8192 context for one request needs 1.07 gigabytes.

## Try it in code

```python
import torch
from labs.llm.model import GPT, Config
from labs.llm.serve import generate_cached

torch.manual_seed(0)
model = GPT(Config(vocab=200, context=64, width=64, layers=2, heads=4)).eval()
prompt = torch.randint(0, 200, (3, 8))
print("same tokens as plain generation:", torch.equal(generate_cached(model, prompt, 40), model.generate(prompt, 40, temperature=0)))

prompt_length, steps = 16, 200
without = sum(prompt_length + i for i in range(steps))
with_cache = prompt_length + (steps - 1)
print(f"positions passed through the model for {steps} tokens: without cache={without:,} with cache={with_cache}")
```

```text
same tokens as plain generation: True
positions passed through the model for 200 tokens: without cache=23,100 with cache=215
```

The cache does not change the result: exactly the same tokens. But it cuts the positions computed to generate 200 tokens from over 22 thousand to 215. Now the real speed on the card at three batch sizes:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import time, torch
from labs.llm.report import load
from labs.llm.serve import generate_cached

model, _ = load("runs/10m/best.pt", "cuda")
model.eval()
for batch in (1, 8, 32):
    prompt = torch.randint(0, 8192, (batch, 16), device="cuda")
    for name, run in (("plain", lambda: model.generate(prompt, 200, temperature=0)), ("cache", lambda: generate_cached(model, prompt, 200))):
        run()
        torch.cuda.synchronize()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        print(f"batch={batch:2} {name}: {batch * 200 / seconds:7.0f} tokens/s  {seconds * 1000 / 200:.2f} ms per step")
```

```text
batch= 1 plain:     614 tokens/s  1.63 ms per step
batch= 1 cache:     545 tokens/s  1.83 ms per step
batch= 8 plain:    2658 tokens/s  3.01 ms per step
batch= 8 cache:    4710 tokens/s  1.70 ms per step
batch=32 plain:     787 tokens/s  40.65 ms per step
batch=32 cache:   18094 tokens/s  1.77 ms per step
```

A surprising result at first sight: with a batch of one the cache did not speed up generation. Our model is very small, so the card is not busy computing at all; most of the time goes to Python instructions and kernel launches, and the cache adds concatenations. With large batches computation dominates, so the cache's benefit shows clearly: with the cache, throughput grows with batch size while step time stays nearly flat. Without it the batch of 32 collapsed, because every step recomputes 32 whole texts. With large models and long contexts the cache pays off even for a single request.

## Common mistakes

- **Measuring speed without synchronising the card.** The card runs asynchronously, so you measure dispatch time, not computation.
- **Measuring the first run.** It includes warm-up and kernel compilation. Run once before measuring.
- **Confusing latency and throughput.** Large batches raise the second and may worsen the first.
- **Forgetting the KV cache in memory planning.** It can exceed the weights at long contexts.
- **A cache without a context limit.** It runs past the position table and the model breaks.

## Exercises

**1.** A model with 40 layers and width 5120 without GQA, in bfloat16. How much cache per token, and for a 4096 context?

<details>
<summary>Solution</summary>

$40 \times 2 \times 5120 \times 2 = 819{,}200$ bytes per token, and $3.4$ gigabytes for a 4096 context.

</details>

**2.** How much does GQA save if every eight query heads share one key?

<details>
<summary>Solution</summary>

The cache shrinks eight times, because the number of key and value heads is an eighth of the query heads.

</details>

**3.** Why do batches raise throughput more than they raise step time?

<details>
<summary>Solution</summary>

Because the weights are read from memory once per step whatever the number of requests, and reading them is the slowest part of generation.

</details>

## Summary

- The KV cache stores the keys and values of earlier tokens, so the new token passes alone.
- The cache grows with length, batch and layers, and GQA shrinks it.
- Batches raise throughput, while latency rises a little.
- In our small model the cache did not help at batch one, and helped clearly with batches.

## References

1. Pope et al. (2022), [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)
2. Kwon et al. (2023), [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
3. Ainslie et al. (2023), [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
4. Yu et al. (2022), [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/19-optimization/06-serving-throughput.md) · [Previous: Pruning](../19-optimization/05-pruning.md) · [Next: CPU, GPU and TPU](../20-infrastructure/01-cpu-gpu-tpu.md)
<!-- /nav -->
