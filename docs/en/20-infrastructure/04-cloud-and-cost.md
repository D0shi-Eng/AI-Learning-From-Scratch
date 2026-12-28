<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/04-cloud-and-cost.md) · [Previous: Setting up CUDA](../20-infrastructure/03-cuda-setup.md) · [Next: Distributed training](../20-infrastructure/05-distributed-training.md)
<!-- /nav -->

# Cloud and cost

## What you will learn

- Estimating training compute with the $6ND$ rule.
- Turning compute into card hours and cost, with the actual utilisation ratio (MFU).
- When to rent from the cloud and when your machine is enough.

## The problem

Before renting cards for hundreds of dollars, you need an answer to a simple question: how long will training take? Guessing is dangerous: a run that stops halfway because the budget ran out is a total loss. Fortunately, transformer compute is very regular, so it can be estimated with reasonable accuracy from two numbers: the parameter count and the token count.

## An everyday example

A car trip: the distance is known, the top speed is on the dial, but you never drive at it the whole time: lights and traffic. An experienced driver estimates the time from their real average speed, not the top speed. Estimating training is the same: compute is the distance, the card's ceiling is the top speed, and MFU is the share you actually achieve.

## The idea in a picture

```mermaid
flowchart TB
    N["Parameters N"] --> F["Compute ≈ 6ND"]
    D["Tokens D"] --> F
    F --> H["Hours = compute ÷ (ceiling × MFU)"]
    H --> C["Cost = hours × price"]
```

## Explanation

**The $6ND$ rule.** Each parameter takes part in one multiply and one add, two operations, per token in the forward pass. The backward pass costs about twice the forward: gradients for the inputs and for the weights. The total is $2 + 4 = 6$ operations per parameter per token. The rule ignores attention itself, which is small as long as the context is short compared with the model width.

**MFU.** The ratio of useful compute achieved to the card's ceiling. Time is lost to data loading, memory-bound operations such as normalisation and activations, kernel launches, and communication between cards. Good training of large models achieves 35–55%. Small models like ours get less, because small operations do not fill the card.

**How many tokens?** The Chinchilla study found the best for a fixed compute budget is about 20 tokens per parameter. But modern models are trained on far more, hundreds of tokens per parameter, because a smaller model is cheaper to run afterwards. Our model saw about 11 tokens per parameter.

**Cloud or machine.** The cloud gives you cards you do not own, by the hour, and suits large short experiments. Your machine suits learning and many small experiments, with no meter running. Before any rental: test the code on your machine with a small model, and make sure it saves resumable checkpoints, because some cheap (spot) cards can be taken away at any moment. And never put cloud keys in code or in Git.

## Work it out by hand

Our model: $N = 10.1 \times 10^6$, trained for 14,000 steps with batch 32 and length 256, so $D = 14000 \times 32 \times 256 = 114.7 \times 10^6$ tokens. The compute is $6 \times 10.1 \times 10^6 \times 114.7 \times 10^6 = 6.95 \times 10^{15}$ operations. It took 538 seconds, so the achieved rate is $6.95 \times 10^{15} / 538 = 12.9$ trillion operations per second, out of the 50.8 ceiling we measured in lesson one: an MFU of about 25%.

## Try it in code

```python
def training_flops(params, tokens):
    return 6 * params * tokens

def card_hours(flops, peak_flops, mfu):
    return flops / (peak_flops * mfu) / 3600

# our model: numbers from the real training log
params, tokens, seconds = 10_101_760, 14_000 * 32 * 256, 538.3
flops = training_flops(params, tokens)
achieved = flops / seconds
print(f"our model: {flops:.2e} operations, achieved {achieved / 1e12:.1f} TFLOP/s, MFU {achieved / 50.8e12:.0%} of the measured ceiling")
print(f"tokens per parameter: {tokens / params:.1f}")

# a hypothetical one-billion model at twenty tokens per parameter
big = training_flops(1e9, 20e9)
for name, peak, mfu in (("our card", 50.8e12, 0.35), ("a data-centre card", 990e12, 0.40)):
    hours = card_hours(big, peak, mfu)
    print(f"1B model on {name} (bf16): {hours:,.0f} card hours ({hours / 24:,.1f} days)")

price_per_hour = 2.5                     # an illustrative price; check current prices
print(f"at ${price_per_hour}/hour on the data-centre card: about ${card_hours(big, 990e12, 0.40) * price_per_hour:,.0f}")
```

```text
our model: 6.95e+15 operations, achieved 12.9 TFLOP/s, MFU 25% of the measured ceiling
tokens per parameter: 11.4
1B model on our card (bf16): 1,875 card hours (78.1 days)
1B model on a data-centre card (bf16): 84 card hours (3.5 days)
at $2.5/hour on the data-centre card: about $210
```

The one-billion model needs about 78 days non-stop on our card, and about three and a half days on a data-centre card, costing about 210 dollars at the illustrative price. Prices vary a lot between providers and over time, so the calculation gives you the hours and you multiply by the current price.

## Common mistakes

- **Computing with the card's ceiling and no MFU.** The estimate comes out two to four times too optimistic.
- **Forgetting failed experiments.** The real budget is several times the final run.
- **A large run without a small trial first.** A code bug burns the hours.
- **Spot cards without resumable checkpoints.**
- **Cloud keys in code.** They get stolen within minutes from a public repo, and a huge bill arrives.

## Exercises

**1.** A 7-billion model on two trillion tokens. How much compute?

<details>
<summary>Solution</summary>

$6 \times 7 \times 10^9 \times 2 \times 10^{12} = 8.4 \times 10^{22}$ operations.

</details>

**2.** How many card hours for that compute on a card with a $990 \times 10^{12}$ ceiling and 40% MFU?

<details>
<summary>Solution</summary>

$8.4 \times 10^{22} / (990 \times 10^{12} \times 0.4) / 3600 \approx 58{,}900$ hours, about a month on 80 cards.

</details>

**3.** Why is our model's MFU only 25%?

<details>
<summary>Solution</summary>

Because its matrices are small (width 320) and do not fill the card, and a large part of the time goes to memory-bound operations, the logits and kernel launches.

</details>

## Summary

- Compute ≈ $6ND$.
- Hours = compute ÷ (ceiling × MFU), and good MFU is 35–55% for large models.
- Our model: $6.95 \times 10^{15}$ operations in 9 minutes, MFU about 25%.
- Try small, save resumable checkpoints, and no keys in code.

## References

1. Kaplan et al. (2020), [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
2. Hoffmann et al. (2022), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
3. Chowdhery et al. (2022), [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/20-infrastructure/04-cloud-and-cost.md) · [Previous: Setting up CUDA](../20-infrastructure/03-cuda-setup.md) · [Next: Distributed training](../20-infrastructure/05-distributed-training.md)
<!-- /nav -->
