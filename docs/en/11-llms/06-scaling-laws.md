<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/06-scaling-laws.md) · [Previous: Mixture of experts](../11-llms/05-mixture-of-experts.md) · [Next: Reasoning models](../11-llms/07-reasoning.md)
<!-- /nav -->

# Scaling laws

## What you will learn

- Scaling laws: how loss falls as the model, the data and the compute grow.
- The Chinchilla rule: how many tokens each parameter needs.
- Where our two small models sit on these curves.

## The problem

Training a large model costs millions of dollars, and not every size can be tried. Before spending, we want to answer a practical question: with a given compute budget, do we build a bigger model with less data, or a smaller one with more data? And what loss should we expect? Researchers found that loss follows a simple mathematical law that can be measured on small models and extended to large ones.

## An everyday example

A restaurant expanding: an extra cook raises output, but without enough ingredients they stand idle. Extra ingredients without cooks go to waste. The best use of a fixed budget is a balance between the two. And each doubling of the budget gives less improvement than the previous one, but an improvement that can be predicted.

## The idea in a picture

```mermaid
flowchart LR
    C["Compute budget C ≈ 6·N·D"] --> N["Parameters N"]
    C --> D["Tokens D"]
    N --> L["Loss L = E + A/N^α + B/D^β"]
    D --> L
```

## Explanation

**A power law.** Kaplan and colleagues at OpenAI found in 2020 that loss falls as a negative power of size: each doubling of parameters cuts loss by a roughly constant ratio, and likewise for data and compute. On logarithmic axes, the curve is a straight line spanning seven orders of magnitude. This is what made scaling a calculated bet rather than a gamble.

**Chinchilla (2022).** A DeepMind team trained over 400 models and found a two-part formula: $L(N, D) = E + A / N^{\alpha} + B / D^{\beta}$. $E$ is loss that never goes away even with an infinite model, because text itself is random. The other two terms are what is lost to the model's small size and the data's scarcity. The practical result: size and data should grow together, at about 20 tokens per parameter. GPT-3 had 175 billion parameters and saw only 300 billion tokens, meaning it was larger than its data deserved.

**After Chinchilla.** Chinchilla answers "the cheapest training for a given loss". But a model is trained once and used millions of times, and usage cost follows size. So it became common to train smaller models on far more data: Llama 3 8B saw 15 trillion tokens, about 1900 tokens per parameter. Training is more expensive, usage cheaper.

## Work it out by hand

Our model: $N = 10.1$ million and $D = 114.7$ million tokens. The compute is $6ND = 6 \times 10.1 \times 10^6 \times 114.7 \times 10^6 = 6.95 \times 10^{15}$ operations, the same figure we measured in module 20. Tokens per parameter: $114.7 / 10.1 = 11.4$, below the 20 Chinchilla recommends. Following it, we would have needed about 202 million tokens.

## Try it in code

```python
import numpy as np

E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28        # the published Chinchilla constants
loss = lambda N, D: E + A / N ** alpha + B / D ** beta

for N, D, name in ((70e9, 1.4e12, "Chinchilla 70B"), (175e9, 300e9, "GPT-3 175B"), (8e9, 15e12, "Llama-3-8B-like")):
    print(f"{name:16} N={N:.0e} D={D:.0e} tokens/param={D / N:6.0f} predicted loss {loss(N, D):.2f} compute {6 * N * D:.1e}")

def best_split(compute):
    sizes = np.logspace(6, 13, 2000)
    tokens = compute / (6 * sizes)
    i = np.argmin(loss(sizes, tokens))
    return sizes[i], tokens[i]

for compute in (1e18, 1e21, 1e24):
    N, D = best_split(compute)
    print(f"budget {compute:.0e}: best N {N:.1e}, D {D:.1e}, tokens per parameter {D / N:.0f}")

ours = {"1M": (0.977e6, 4.479), "10M": (10.1e6, 3.313)}             # the measured validation loss of our two models
(n1, l1), (n2, l2) = ours["1M"], ours["10M"]
print(f"our models: 10x the parameters cut loss by {l1 - l2:.2f} nats, a ratio of {l1 / l2:.2f}")
print(f"our 10M model: compute {6 * 10.1e6 * 114.7e6:.2e}, tokens per parameter {114.7e6 / 10.1e6:.1f}")
```

```text
Chinchilla 70B   N=7e+10 D=1e+12 tokens/param=    20 predicted loss 1.94 compute 5.9e+23
GPT-3 175B       N=2e+11 D=3e+11 tokens/param=     2 predicted loss 2.00 compute 3.2e+23
Llama-3-8B-like  N=8e+09 D=2e+13 tokens/param=  1875 predicted loss 1.95 compute 7.2e+23
budget 1e+18: best N 8.0e+07, D 2.1e+09, tokens per parameter 26
budget 1e+21: best N 1.8e+09, D 9.2e+10, tokens per parameter 50
budget 1e+24: best N 4.1e+10, D 4.0e+12, tokens per parameter 98
our models: 10x the parameters cut loss by 1.17 nats, a ratio of 1.35
our 10M model: compute 6.95e+15, tokens per parameter 11.4
```

The formula predicts that Llama 3 8B, despite being about nine times smaller than Chinchilla, reaches a loss close to it because it saw ten times more data. Searching for the best split gives about 26 tokens per parameter at the smallest budget, close to the rule of twenty, but the ratio grows with the budget in this formula until it nears a hundred. So the rule is a practical approximation, not a law of nature. Our two models: ten times the parameters cut loss by more than 1.1, although their contexts and data differ, so this is an observation, not a fair measurement of the scaling law.

## Common mistakes

- **Extending the law beyond the measured range with full confidence.** Curves can bend.
- **Comparing losses across different tokenizers.** The formula's constants belong to one setup.
- **Thinking lower loss means better ability on every task.** Some abilities appear suddenly and some do not improve.
- **Following 20 tokens per parameter when usage is heavy.** A smaller model trained longer is cheaper to use.
- **Forgetting that good data is limited.** Repeating data many times reduces the benefit.

## Exercises

**1.** How many tokens does a one-billion-parameter model need by the 20-tokens-per-parameter rule? And how much compute?

<details>
<summary>Solution</summary>

20 billion tokens, and the compute is $6 \times 10^9 \times 2 \times 10^{10} = 1.2 \times 10^{20}$ operations.

</details>

**2.** What does $E = 1.69$ mean in the formula?

<details>
<summary>Solution</summary>

The loss that remains even with an infinite model and data, because text cannot be fully predicted.

</details>

**3.** Why did Llama 3's makers train the 8B model on 15 trillion tokens though it is "beyond optimal"?

<details>
<summary>Solution</summary>

Because the Chinchilla optimum concerns training cost. They wanted the best small model that is cheap to use, so they paid for more training.

</details>

## Summary

- Loss falls as a power law with size, data and compute.
- Chinchilla: about 20 tokens per parameter for the cheapest training.
- Modern models are trained far beyond that because usage is the bigger cost.
- Our model has 11.4 tokens per parameter and $6.95 \times 10^{15}$ operations.

## References

1. Kaplan et al. (2020), [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
2. Hoffmann et al. (2022), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
3. Sardana et al. (2023), [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/06-scaling-laws.md) · [Previous: Mixture of experts](../11-llms/05-mixture-of-experts.md) · [Next: Reasoning models](../11-llms/07-reasoning.md)
<!-- /nav -->
