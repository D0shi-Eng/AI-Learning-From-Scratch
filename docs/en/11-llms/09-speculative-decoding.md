<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/09-speculative-decoding.md) · [Previous: Hallucinations](../11-llms/08-hallucinations.md) · [Next: How to choose a model](../11-llms/10-choosing-a-model.md)
<!-- /nav -->

# Speculative decoding

## What you will learn

- Why generation stays slow even on a fast GPU.
- Speculative decoding: a small model proposes, the large one verifies in one go.
- Why it gives exactly the same result, and a real measurement with our two models.

## The problem

Each token needs a full pass through the large model, and a single pass is limited by reading the weights from memory, not by compute. Interestingly, checking five tokens at once costs about the same as generating one, because the weights are read once in both cases. If we had a good guess for the next five tokens, we could verify them in one pass.

## An everyday example

A busy manager reviewing letters written by an assistant. The assistant writes a quick draft, and the manager reads it all at once: accepts the correct sentences up to the first mistake, fixes that spot, and the assistant continues from there. The manager writes nothing from scratch, yet every letter comes out as if they wrote it themselves.

## The idea in a picture

```mermaid
flowchart TB
    D["Small model drafts k tokens"] --> V["Large model passes once over text + draft"]
    V --> C{"Where is the first disagreement?"}
    C --> A["Accept what precedes it, take the large model's token there"]
    A --> D
```

## Explanation

**The idea.** A small fast model (the draft) generates $k$ tokens the ordinary way. Then the large model passes once over the text plus the proposed tokens, giving its prediction for each of their positions at the same time. We compare: we accept the proposed tokens as long as they match the large model's choice, and at the first disagreement we take the large model's token and stop. In the worst case we gain one token from the large model as usual, in the best $k + 1$.

**Why the same result?** In greedy generation, every accepted token is exactly what the large model would have chosen, because we compared it with the large model's prediction at that position. So the final text is literally identical to generating with the large model alone. With sampling, a probabilistic acceptance rule guarantees the same distribution as well.

**When does it pay off?** The gain depends on the acceptance rate $\alpha$: how often the small model matches the large one. Predictable text, such as repetitive code, gives high acceptance. It also depends on the small model being much cheaper in practice. On a GPU with a large memory-bound model, the gain is usually two to three times. On a CPU with very small models, the gain is smaller because the fixed cost per call dominates.

## Work it out by hand

If each token's acceptance probability is independently $\alpha$, the expected number of tokens per large-model pass is $(1 - \alpha^{k+1}) / (1 - \alpha)$. With $\alpha = 0.8$ and $k = 4$: $(1 - 0.8^5) / 0.2 = (1 - 0.328) / 0.2 = 3.36$ tokens per pass instead of one. With $\alpha = 0.4$: $(1 - 0.4^5) / 0.6 = 1.66$.

## Try it in code

```python
import torch
from labs.llm.model import GPT, Config

@torch.no_grad()
def speculative(target, draft, tokens, steps, k):
    goal, passes, accepted, proposed = tokens.shape[1] + steps, 0, 0, 0
    while tokens.shape[1] < goal:
        guess = tokens
        for _ in range(k):                                        # the small model drafts k tokens
            guess = torch.cat([guess, draft(guess)[:, -1:].argmax(-1)], 1)
        choice = target(guess)[0, -(k + 1):].argmax(-1)           # one large-model pass over every position
        passes += 1
        drafted = guess[0, tokens.shape[1]:]
        n = 0
        while n < k and drafted[n] == choice[n]:
            n += 1
        accepted, proposed = accepted + n, proposed + k
        tokens = torch.cat([tokens, drafted[None, :n], choice[None, n:n + 1]], 1)
    return tokens[:, :goal], passes, accepted / proposed

torch.manual_seed(0)
target = GPT(Config(vocab=64, context=128, width=64, layers=3, heads=4)).eval()
draft = GPT(Config(vocab=64, context=128, width=16, layers=1, heads=2)).eval()
prompt = torch.randint(0, 64, (1, 8))
with torch.no_grad():
    plain = target.generate(prompt, 40, temperature=0)
out, passes, rate = speculative(target, draft, prompt, 40, 4)
print("identical to the large model alone:", torch.equal(out, plain))
print(f"untrained draft: acceptance {rate:.0%}, large-model passes {passes} for 40 tokens")
out, passes, rate = speculative(target, target, prompt, 40, 4)
print(f"perfect draft (the model itself): acceptance {rate:.0%}, passes {passes} for 40 tokens")

expected = lambda alpha, k: (1 - alpha ** (k + 1)) / (1 - alpha)
for alpha in (0.4, 0.6, 0.8, 0.9):
    print(f"acceptance {alpha}: expected tokens per pass with k=4: {expected(alpha, 4):.2f}")
```

```text
identical to the large model alone: True
untrained draft: acceptance 9%, large-model passes 30 for 40 tokens
perfect draft (the model itself): acceptance 100%, passes 8 for 40 tokens
acceptance 0.4: expected tokens per pass with k=4: 1.65
acceptance 0.6: expected tokens per pass with k=4: 2.31
acceptance 0.8: expected tokens per pass with k=4: 3.36
acceptance 0.9: expected tokens per pass with k=4: 4.10
```

The result is literally identical to the large model alone even with a random draft from which almost nothing is accepted: in that case drafting only costs time and does not harm correctness. With a perfect draft, one pass covers five tokens. Now the real case: our one-million-parameter model drafts and the ten-million model verifies, on the CPU:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained models on the author's machine -->
```python
import time
from pathlib import Path
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
large, _ = load("runs/10m/best.pt", "cpu")
small, _ = load("runs/1m/best.pt", "cpu")
prompt = torch.tensor([tokenizer.encode("The history of the city")])
start = time.perf_counter()
with torch.no_grad():
    plain = large.generate(prompt, 64, temperature=0)
alone = time.perf_counter() - start
for k in (2, 4, 6):
    start = time.perf_counter()
    out, passes, rate = speculative(large, small, prompt, 64, k)
    took = time.perf_counter() - start
    print(f"k={k}: identical {torch.equal(out, plain)}, acceptance {rate:.0%}, large passes {passes} instead of 64, speed-up {alone / took:.2f}x")
```

```text
k=2: identical True, acceptance 43%, large passes 35 instead of 64, speed-up 1.14x
k=4: identical True, acceptance 28%, large passes 31 instead of 64, speed-up 0.83x
k=6: identical True, acceptance 23%, large passes 28 instead of 64, speed-up 0.70x
```

The text is identical in every case. The one-million model matches the ten-million model on about 40% of proposed tokens at $k = 2$, cutting large-model passes from 64 to about half. But real time improved only slightly at $k = 2$, and became slower than the model alone at $k = 4$ and 6, because our two models are tiny on a CPU, so the fixed cost per call keeps the small one from really being ten times cheaper. With larger $k$, acceptance falls because errors accumulate in the draft, so drafted tokens are wasted. On real billion-parameter models on a GPU, the picture is much better.

## Common mistakes

- **A draft with a different tokenizer.** Token-by-token comparison requires the same vocabulary.
- **A draft that is not really cheaper.** The gain disappears, as we saw on the CPU.
- **Too large a $k$.** Acceptance falls and the draft wastes compute.
- **Thinking speculative decoding changes quality.** The output is identical to the large model.
- **Accepting draft tokens after the first disagreement.** Everything after it was built on a wrong token.

## Exercises

**1.** Compute the expected tokens per pass with $\alpha = 0.5$ and $k = 3$.

<details>
<summary>Solution</summary>

$(1 - 0.5^4) / 0.5 = 0.9375 / 0.5 = 1.875$.

</details>

**2.** The draft proposed 4 tokens, and the large model's predictions match the first and second and differ at the third. How many tokens do we add?

<details>
<summary>Solution</summary>

Three: the two accepted ones, and the large model's token at the third position.

</details>

**3.** Why does verifying 5 tokens cost about as much as generating one on a GPU?

<details>
<summary>Solution</summary>

Because generation is limited by reading the weights, and the weights are read once whether we process one token or five.

</details>

## Summary

- Generation is limited by reading weights, and verifying several tokens costs about one.
- The draft proposes, the large model accepts up to the first disagreement.
- The output is literally identical, and we verified it.
- We measured about 40% acceptance and half the passes, and a small time gain or a loss on the CPU.

## References

1. Leviathan, Kalman & Matias (2022), [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
2. Chen et al. (2023), [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
3. Cai et al. (2024), [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/09-speculative-decoding.md) · [Previous: Hallucinations](../11-llms/08-hallucinations.md) · [Next: How to choose a model](../11-llms/10-choosing-a-model.md)
<!-- /nav -->
