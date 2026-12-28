<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/10-choosing-a-model.md) · [Previous: Speculative decoding](../11-llms/09-speculative-decoding.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# How to choose a model

## What you will learn

- The questions for choosing a model: task, language, privacy, cost and hardware.
- How to calculate whether a model fits in your GPU's memory.
- Open models versus closed services, and licences.

## The problem

There are thousands of available models, and leaderboards that change every week. Beginners often pick "the strongest" according to the latest news, then discover it does not fit on their machine, costs too much, has weak Arabic, or has a licence that forbids commercial use. A good choice starts from the need, not the ranking.

## An everyday example

Buying a car: you do not choose the fastest in the world if you carry a family of five through city streets. You start from use, budget and available parking, then compare what fits, and take a test drive yourself.

## The idea in a picture

```mermaid
flowchart TB
    T["What is the task?"] --> P{"Is the data sensitive?"}
    P -->|"yes"| L["A local open model"]
    P -->|"no"| S["A service or an open model"]
    L --> M["Does it fit in memory?"]
    S --> E["Evaluate on your own examples"]
    M --> E
```

## Explanation

**Task first.** Classifying reviews or extracting data from fixed forms is often handled by a small model or an encoder such as BERT, much faster and cheaper. General writing and conversation need a medium model. Complex programming and long reasoning need the strongest models, sometimes reasoning models. And language: some models are weak in Arabic; test them on your texts.

**Open or closed.** Closed services (through an API) give the strongest models with no hardware, and you pay per token, but your data goes to another party. Open-weight models run on your machine or server, so the data stays with you and you control everything, but you run the operation yourself. And read the licence: some "open" models forbid certain uses or impose conditions on large companies.

**Memory.** To run a model locally, you need memory for the weights: parameter count times bytes per parameter (2 for bf16, 1 for 8-bit, about 0.55 for 4-bit including scales). Then KV cache memory depending on context and number of conversations, as we computed in the KV cache lesson, plus headroom for working buffers. Quantising to 4 bits, as in module 19, lets an 8B model fit on an 8 GB GPU.

**Evaluate yourself.** Public leaderboards measure general questions, and their data may have leaked into training. Collect 50 to 100 real examples from your task, and compare two or three candidates on them with the methods we learned in module 18, along with time and cost per answer.

## Work it out by hand

A 14B model at 4 bits: $14 \times 10^9 \times 0.55 = 7.7$ GB for weights. An 8192 context with 40 layers and 8 key heads of width 128 in bf16: $2 \times 40 \times 8 \times 128 \times 8192 \times 2 = 1.34$ GB. With 1 GB of headroom, the total is about 10 GB: it fits on a 16 GB GPU for one conversation. The same model in bf16 needs 28 GB for the weights alone: it does not fit.

## Try it in code

```python
BYTES = {"bf16": 2.0, "8-bit": 1.0, "4-bit": 0.55}

def memory_gb(params_billion, precision, layers, kv_heads, head_width=128, context=8192, users=1, headroom=1.0):
    weights = params_billion * 1e9 * BYTES[precision] / 1e9
    cache = 2 * layers * kv_heads * head_width * context * 2 * users / 1e9
    return weights, cache, weights + cache + headroom

models = [("3B", 3, 28, 8), ("8B", 8, 32, 8), ("14B", 14, 40, 8), ("32B", 32, 64, 8), ("70B", 70, 80, 8)]
gpu = 16
print(f"fits on a {gpu} GB GPU, 8192 context, one user:")
for name, size, layers, kv in models:
    row = []
    for precision in BYTES:
        w, c, total = memory_gb(size, precision, layers, kv)
        row.append(f"{precision} {total:5.1f} GB {'yes' if total <= gpu else 'no '}")
    print(f"  {name:4} " + " | ".join(row))

w, c, total = memory_gb(8, "4-bit", 32, 8, users=8)
print(f"8B at 4-bit serving 8 users at 8192 tokens: weights {w:.1f} + cache {c:.1f} = {total:.1f} GB")

price_per_million = {"input": 3.0, "output": 15.0}                # illustrative prices, not any specific service
requests, tokens_in, tokens_out = 10_000, 1_500, 400
cost = requests * (tokens_in * price_per_million["input"] + tokens_out * price_per_million["output"]) / 1e6
print(f"{requests:,} requests of {tokens_in} in / {tokens_out} out tokens at those prices: ${cost:,.0f}")
```

```text
fits on a 16 GB GPU, 8192 context, one user:
  3B   bf16   7.9 GB yes | 8-bit   4.9 GB yes | 4-bit   3.6 GB yes
  8B   bf16  18.1 GB no  | 8-bit  10.1 GB yes | 4-bit   6.5 GB yes
  14B  bf16  30.3 GB no  | 8-bit  16.3 GB no  | 4-bit  10.0 GB yes
  32B  bf16  67.1 GB no  | 8-bit  35.1 GB no  | 4-bit  20.7 GB no
  70B  bf16 143.7 GB no  | 8-bit  73.7 GB no  | 4-bit  42.2 GB no
8B at 4-bit serving 8 users at 8192 tokens: weights 4.4 + cache 8.6 = 14.0 GB
10,000 requests of 1500 in / 400 out tokens at those prices: $105
```

The table answers the first question for any local deployment: on a 16 GB GPU, an 8B model runs even at 8-bit, 14B only at 4-bit, and 32B and 70B at none of these precisions. Serving eight users raises KV memory to almost twice the quantised weights. The last calculation reminds you that with services you pay for every token in and out, and the prices here are only illustrative; check the current prices of any service before deciding.

## Common mistakes

- **Choosing by a public leaderboard alone.** Evaluate on your own examples.
- **Counting memory by weights alone.** Add the KV cache and headroom.
- **Sending sensitive data to an external service without review.** Read the privacy terms or use a local model.
- **Ignoring the licence.** "Open weights" does not always mean free commercial use.
- **The biggest model for every task.** A small tuned model can beat a large general one on a narrow task.

## Exercises

**1.** How much weight memory does a 7B model need at 8-bit?

<details>
<summary>Solution</summary>

About 7 GB, one byte per parameter.

</details>

**2.** Why might a hospital prefer a local open model even though it is weaker?

<details>
<summary>Solution</summary>

Because patient data is sensitive and may not leave, and a local model keeps it inside the hospital.

</details>

**3.** What is a reasonable minimum number of examples to compare two models on your task?

<details>
<summary>Solution</summary>

About 50 to 100, with a confidence interval as in module 18, because fewer gives differences that may be chance.

</details>

## Summary

- Start from the task, language and privacy, not the ranking.
- Memory = weights at the chosen precision + KV cache + headroom.
- Open keeps the data with you, closed gives strength without hardware, and read the licence.
- Evaluate the candidates on your own examples, with time and cost.

## References

1. Chiang et al. (2024), [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132)
2. Dettmers et al. (2022), [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)
3. Liang et al. (2022), [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/10-choosing-a-model.md) · [Previous: Speculative decoding](../11-llms/09-speculative-decoding.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
