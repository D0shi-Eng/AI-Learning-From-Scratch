<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/04-kv-cache.md) · [Previous: The context window](../11-llms/03-context-window.md) · [Next: Mixture of experts](../11-llms/05-mixture-of-experts.md)
<!-- /nav -->

# KV cache

## What you will learn

- Why naive generation recomputes the whole text for every new token.
- How the key-value cache (KV cache) saves earlier work.
- The size of this memory in real models, and why GQA shrinks it.

## The problem

To generate token number 500, the model reads the 499 previous tokens. To generate token 501, it reads 500. Naive generation recomputes everything at every step, so the total work grows with the square of the answer's length. But the earlier tokens have not changed, and their keys and values in every layer are the same. Why compute them again?

## An everyday example

A writer composing a long letter who, before each new word, rereads the whole letter from the start to understand it afresh. The smarter way is to keep notes on everything written so far, read the notes, add the new word, then add its note too.

## The idea in a picture

```mermaid
flowchart TB
    N["New token"] --> Q["q, k, v for the new token only"]
    C[("Cache: k and v of all earlier tokens in every layer")] --> A["Attention of the new q over all k and v"]
    Q --> A
    Q -->|"append k and v"| C
    A --> O["Next token"]
```

## Explanation

**What repeats?** In every layer, each token produces a key and a value. With the causal mask, token 10's representation does not depend on what follows it, so its key and value do not change when we add new tokens. Only the new token needs computing: its query, key and value, then its attention over all the stored keys and values.

**The two phases.** First the "prefill" phase: the model passes over the whole prompt once in parallel and fills the cache. Then the "decode" phase: one token per step, reading the cache and appending to it. The first is limited by compute, the second by reading memory, which is why model servers measure time to first token separately from generation speed.

**The price: memory.** For each token, for each layer, we store a key and a value across all heads. The size: $2 \times \text{layers} \times \text{key heads} \times \text{head width} \times \text{length} \times \text{bytes}$. In a model the size of Llama 3 8B with a long context, the cache reaches gigabytes per conversation, and it is what limits the number of users on one GPU.

**GQA.** In grouped-query attention, several query heads share one key and value head. Llama 3 8B has 32 query heads and only 8 key heads, so the cache is four times smaller, with almost no loss in quality. We wrote `generate_cached` in module 19 and measured its effect on serving speed; here we understand why it gives exactly the same result.

## Work it out by hand

A 1000-token answer after a 100-token prompt. Without a cache, step $i$ processes $100 + i$ tokens: the total is $\sum_{i=0}^{999} (100 + i) = 100{,}000 + 499{,}500 = 599{,}500$ tokens. With the cache: 100 in prefill, then one token per step: $100 + 1000 = 1100$. About 545 times fewer tokens processed through the linear layers.

## Try it in code

```python
import torch
from labs.llm.model import GPT, Config
from labs.llm.serve import generate_cached

torch.manual_seed(0)
model = GPT(Config(vocab=200, context=128, width=64, layers=3, heads=4)).eval()
prompt = torch.randint(0, 200, (1, 20))
with torch.no_grad():
    plain = model.generate(prompt, 30, temperature=0)
cached = generate_cached(model, prompt, 30)
print("cached generation gives exactly the same tokens:", torch.equal(plain, cached))

prompt_length, answer = 100, 1000
without = sum(prompt_length + i for i in range(answer))
print(f"tokens processed for a {answer}-token answer: without cache {without:,}, with cache {prompt_length + answer:,}")

def cache_gib(layers, kv_heads, head_width, length, bytes_per_value=2):
    return 2 * layers * kv_heads * head_width * length * bytes_per_value / 2 ** 30

print(f"our 10M model, 256 tokens, fp32: {cache_gib(6, 5, 64, 256, 4) * 2 ** 10:.1f} MiB")
print(f"Llama-3-8B-like, 8192 tokens, bf16, 32 key heads (no GQA): {cache_gib(32, 32, 128, 8192):.1f} GiB")
print(f"Llama-3-8B-like, 8192 tokens, bf16, 8 key heads (GQA):     {cache_gib(32, 8, 128, 8192):.1f} GiB")
print(f"same with GQA at 128k tokens: {cache_gib(32, 8, 128, 131072):.1f} GiB, more than the 16 GB of weights")
```

```text
cached generation gives exactly the same tokens: True
tokens processed for a 1000-token answer: without cache 599,500, with cache 1,100
our 10M model, 256 tokens, fp32: 3.8 MiB
Llama-3-8B-like, 8192 tokens, bf16, 32 key heads (no GQA): 4.0 GiB
Llama-3-8B-like, 8192 tokens, bf16, 8 key heads (GQA):     1.0 GiB
same with GQA at 128k tokens: 16.0 GiB, more than the 16 GB of weights
```

The cache does not change the result: generation with and without it gives literally the same tokens. The count shows the saving: over half a million tokens versus 1100. The last calculation shows the price: in an 8-billion model, 8192 tokens need 4 GiB without GQA and 1 GiB with it, and at 128 thousand tokens the cache reaches 16 GiB, larger than the model's own weights. This is why servers such as vLLM manage this memory carefully.

## Common mistakes

- **Forgetting to advance the position with the cache.** The new token's position comes after everything in the cache, not zero.
- **Applying the causal mask to a single new token.** It sees everything before it, so there is no mask except in prefill.
- **Estimating GPU memory by weights alone.** Add the KV cache for each concurrent conversation.
- **Thinking the cache is an approximation.** The result is identical.
- **Keeping the cache after changing the start of the text.** Any early change invalidates everything after it.

## Exercises

**1.** What is the KV cache size for a model with 24 layers, 4 key heads of width 128, a 4096 context, in bf16?

<details>
<summary>Solution</summary>

$2 \times 24 \times 4 \times 128 \times 4096 \times 2 = 201{,}326{,}592$ bytes, or 192 MiB.

</details>

**2.** Why does a GPU fit more users with GQA?

<details>
<summary>Solution</summary>

Because each conversation's cache is smaller by the ratio of query heads to key heads, and the weights are shared by everyone.

</details>

**3.** What is the difference between time to first token and generation speed?

<details>
<summary>Solution</summary>

The first is the prefill time over the whole prompt, growing with prompt length. The second is tokens per second in the decode phase.

</details>

## Summary

- Naive generation recomputes the past for every token.
- The KV cache stores the past's keys and values, so only the new token is computed.
- The result is identical, and we verified it.
- The price is memory growing with length, and GQA shrinks it.

## References

1. Pope et al. (2022), [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)
2. Kwon et al. (2023), [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
3. Ainslie et al. (2023), [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/04-kv-cache.md) · [Previous: The context window](../11-llms/03-context-window.md) · [Next: Mixture of experts](../11-llms/05-mixture-of-experts.md)
<!-- /nav -->
