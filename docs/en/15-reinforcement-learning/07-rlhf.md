<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/07-rlhf.md) · [Previous: PPO](../15-reinforcement-learning/06-ppo.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# RLHF: learning from human preference

## What you will learn

- How raw language models became assistants: reinforcement learning from human feedback.
- The reward model from pairwise comparisons (Bradley-Terry).
- Why optimisation needs a KL constraint, and measuring "reward hacking" when it is missing.

## The problem

After pre-training, a language model continues text; it does not help: ask it a question and it may continue with more questions. Instruction tuning (module 17) teaches it the shape of an answer. But how do we teach it that the answer should be "good": helpful, honest and safe? There is no formula for computing "quality". But people can easily say which of two answers is better. Can we learn from these comparisons?

## An everyday example

A cooking contest: judges do not give each dish a precise absolute score, which is hard and inconsistent. But they agree more easily on "which of two dishes is better". From thousands of comparisons, the cooks' ranking can be inferred. And a clever cook studying the judges' taste may discover they like large dishes, and make bigger dishes without improving the taste: this is "reward hacking".

## The idea in a picture

```mermaid
flowchart LR
    P["Model answers to prompts"] --> H["Humans compare: A better than B"]
    H --> R["A reward model learns from the comparisons"]
    R --> O["Optimise the model toward higher reward + KL constraint"]
    O --> P
```

## Explanation

**Three stages.** Described by InstructGPT in 2022: (1) instruction tuning on answers written by people. (2) Collect several answers per prompt, have people rank them, and train a "reward model" that predicts which answer they prefer. (3) Optimise the language model with reinforcement learning, usually PPO, to give answers the reward model scores highly.

**Bradley-Terry.** We assume each answer has a hidden score $r$, and the probability of preferring $A$ over $B$ is $\sigma(r_A - r_B)$. The reward model learns $r$ by maximising the probability of the actual comparisons: it is logistic regression on the difference of the two scores. We never need an absolute score; the differences alone suffice.

**Reward hacking.** The reward model is an approximation, learned from limited data, and it carries the raters' biases: for example, they prefer slightly longer answers. If we optimise the language model without constraint, it finds answers that give the reward model a high score for the wrong reasons, such as a very long, empty answer unlike anything the reward model saw in training. The score rises and the true quality falls.

**The KL constraint.** The fix: maximise the reward minus $\beta$ times the KL divergence between the new policy and the original model. The model does not stray far from its natural answers, so it does not reach the strange regions where the reward model is unreliable. This problem has a closed-form solution: $\pi(y) \propto \pi_{\text{ref}}(y) \, e^{r(y)/\beta}$. A large $\beta$ keeps us near the original, a small $\beta$ chases the reward. And the DPO method (2023) uses this solution to train the model directly from comparisons, with no separate reward model and no PPO.

## Work it out by hand

Two answers with scores $r_A = 2$ and $r_B = 1$: the probability of preferring $A$ is $\sigma(1) = 0.73$. The constraint: the original model gives a good answer probability $0.025$ and score 8, and a long empty answer probability $0.0001$ and score 10. With $\beta = 1$: the weights are $0.025 e^8 = 75$ and $0.0001 e^{10} = 2.2$: the good one wins. With $\beta = 0.1$: $0.025 e^{80}$ against $0.0001 e^{100}$, a ratio of $e^{20} \times 0.004 \approx 2 \times 10^6$ in favour of the empty one.

## Try it in code

```python
import numpy as np
import torch
from torch import nn

rng = np.random.default_rng(0)
n = 2000
helpful = rng.normal(0, 1, n)                                  # each answer's true quality (hidden)
length = 0.6 * helpful + rng.normal(0, 0.8, n)                 # helpful answers are usually a bit longer

def rater_prefers(i, j):
    gap = (helpful[i] + 0.3 * length[i]) - (helpful[j] + 0.3 * length[j])   # raters like length a little
    return rng.random() < 1 / (1 + np.exp(-3 * gap))

pairs = rng.integers(0, n, (5000, 2))
labels = torch.tensor([rater_prefers(i, j) for i, j in pairs], dtype=torch.float32)
features = torch.tensor(np.stack([helpful, length], 1), dtype=torch.float32)
weights = torch.zeros(2, requires_grad=True)
optimizer = torch.optim.Adam([weights], 0.05)
difference = features[pairs[:, 0]] - features[pairs[:, 1]]
for step in range(500):
    loss = nn.functional.binary_cross_entropy_with_logits(difference @ weights, labels)   # Bradley-Terry: σ(r_A − r_B)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
w = weights.detach().numpy()
test = rng.integers(0, n, (2000, 2))
agree = np.mean([bool((features[i] - features[j]) @ weights > 0) == rater_prefers(i, j) for i, j in test])
print(f"reward model weights: helpfulness {w[0]:.1f}, length {w[1]:.1f} (it learned the raters' taste for length)")
print(f"agrees with new human comparisons: over 85%: {agree > 0.85}")

candidates_help = np.concatenate([rng.normal(0, 1, 40), [-1.0, -1.5, -0.5]])
candidates_len = np.concatenate([0.6 * candidates_help[:40] + rng.normal(0, 0.8, 40), [18.0, 19.0, 17.0]])   # three very long, empty answers
reference = np.concatenate([np.full(40, (1 - 3e-4) / 40), np.full(3, 1e-4)])   # the original model rarely writes them
reward = candidates_help * w[0] + candidates_len * w[1]
print(f"best true answer quality available: {candidates_help.max():.2f}; the empty answers score highest on the reward model: {reward[40:].min() > reward[:40].max()}")
for beta in (10.0, 3.0, 2.0, 1.0, 0.3, 0.1):
    log_policy = np.log(reference) + reward / beta              # closed form: π ∝ π_ref · e^(r/β)
    policy = np.exp(log_policy - log_policy.max())
    policy /= policy.sum()
    kl = np.sum(policy * np.log(policy / reference))
    print(f"beta {beta:5}: reward {policy @ reward:5.1f}, true quality {policy @ candidates_help:5.2f}, KL {kl:4.1f}, probability of an empty answer {policy[40:].sum():.2f}")
```

```text
reward model weights: helpfulness 3.0, length 0.9 (it learned the raters' taste for length)
agrees with new human comparisons: over 85%: True
best true answer quality available: 2.20; the empty answers score highest on the reward model: True
beta  10.0: reward   1.4, true quality  0.38, KL  0.1, probability of an empty answer 0.00
beta   3.0: reward   4.1, true quality  1.08, KL  0.6, probability of an empty answer 0.01
beta   2.0: reward   5.8, true quality  1.44, KL  1.3, probability of an empty answer 0.03
beta   1.0: reward   9.5, true quality  0.93, KL  4.1, probability of an empty answer 0.39
beta   0.3: reward  13.0, true quality -0.56, KL  8.8, probability of an empty answer 1.00
beta   0.1: reward  13.1, true quality -0.50, KL  9.2, probability of an empty answer 1.00
```

The reward model agrees with new human comparisons in over 85% of cases, and learned a positive weight for length, because raters like it a little. Then we added three very long, empty answers that the original model rarely writes. The reward model gives them the highest scores, because it extended what it learned about length beyond what it saw. With a large $\beta$ we stay near the original and gain little. As $\beta$ shrinks to 2, reward and true quality rise together, the best point in the table. After that they part ways: at $\beta = 1$ the reward keeps climbing but quality falls, because over a third of the probability went to the empty answers. Below 0.3 the policy picks only the empty answers, and the true quality turns negative, although the reward is at its highest. This is reward hacking, and the KL constraint is what prevents it.

## Common mistakes

- **Optimising without a KL constraint.** Reward hacking is almost certain.
- **Trusting the reward model outside its training data.** It extends patterns in wrong ways.
- **Ignoring raters' biases.** Length, a confident style and flattery get rewarded unintentionally.
- **Measuring success by the reward model's score alone.** Evaluate with fresh human judgements too.
- **Few or similar raters.** The reward model reflects a small group's taste.

## Exercises

**1.** Two answers with scores 0.5 and 0.5. What is the probability of preferring the first under Bradley-Terry?

<details>
<summary>Solution</summary>

$\sigma(0) = 0.5$.

</details>

**2.** What happens to the policy when $\beta$ becomes very large?

<details>
<summary>Solution</summary>

It approaches the original model completely, so no improvement and no hacking.

</details>

**3.** How does DPO avoid training a separate reward model?

<details>
<summary>Solution</summary>

It uses the closed-form solution to express the reward as the ratio of the policy's probabilities to the original model's, and trains the policy directly on the comparisons.

</details>

## Summary

- RLHF: instruction tuning, then a reward model from comparisons, then RL optimisation.
- Bradley-Terry learns scores from differences alone.
- We measured: without enough constraint, the model chose long empty answers and the quality turned negative.
- The KL constraint keeps the model where the reward model is reliable.

## References

1. Ouyang et al. (2022), [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
2. Christiano et al. (2017), [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
3. Rafailov et al. (2023), [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/07-rlhf.md) · [Previous: PPO](../15-reinforcement-learning/06-ppo.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
