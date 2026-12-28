<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/07-reasoning.md) · [Previous: Scaling laws](../11-llms/06-scaling-laws.md) · [Next: Hallucinations](../11-llms/08-hallucinations.md)
<!-- /nav -->

# Reasoning models

## What you will learn

- Why the model answers better when it "thinks aloud" before answering.
- Ways to spend compute at inference time: chain of thought, voting and a verifier.
- An exact calculation of when voting helps and when it hurts.

## The problem

The model computes each token with a fixed number of operations: one pass through the layers. "What is 7 × 8?" and "what is 347 × 829?" get the same compute for the first token of the answer, and the second needs many more steps. If the model is forced to answer immediately, it guesses. If it writes its steps first, every written token becomes extra compute space that it reads in the next step.

## An everyday example

Ask someone to multiply two three-digit numbers in their head and answer within a second: they will usually be wrong. Give them pen, paper and a minute: they will write long multiplication step by step and succeed. The paper did not make them smarter; it gave them a place to keep intermediate results.

## The idea in a picture

```mermaid
flowchart TB
    Q["Question"] --> T["Thinking tokens: intermediate steps"]
    T --> A["Answer"]
    Q --> V["Several attempts"]
    V --> M["Majority vote or a verifier"]
    M --> A
```

## Explanation

**Chain of thought.** In 2022 researchers noticed that adding "let's think step by step", or worked examples with steps, greatly raises large models' accuracy in maths and logic. The reason is what we said: every written token is extra compute, and a long problem turns into a chain of short steps, each one easy.

**Reasoning models.** Instead of asking for it in the prompt, we train the model to think on its own. Models such as o1 and DeepSeek-R1 are trained with reinforcement learning on problems whose answers can be checked, such as maths and programming: the reward is for the correct answer only, and the model discovers that long thinking, checking steps and backtracking from mistakes raise the reward. The result is models that write thousands of thinking tokens before answering.

**Voting and verifiers.** Another way to spend compute: generate several answers at temperature above zero and pick the most frequent (self-consistency). If each answer is correct with probability above one half, accuracy rises with the number of attempts. Or use a "verifier" that judges each answer, such as running code against tests, and take the first answer that passes.

**Cost and limits.** Thinking tokens cost time and money, and two thousand thinking tokens before a hundred-token answer mean an answer twenty times slower and more expensive. Not every problem needs it. And the written reasoning is not necessarily the path by which the model actually reached the answer, so do not treat it as a guaranteed explanation.

## Work it out by hand

A model correct with $p = 0.6$ on each independent attempt. With three attempts and a vote, the correct answer wins if at least two are right: $3 \times 0.6^2 \times 0.4 + 0.6^3 = 0.432 + 0.216 = 0.648$. With a perfect verifier one correct attempt suffices: $1 - 0.4^3 = 0.936$. If $p = 0.4$, voting with three gives $3 \times 0.16 \times 0.6 + 0.064 = 0.352$: worse than a single attempt.

## Try it in code

```python
from math import comb

def majority(p, k):
    """probability that the correct answer is a majority of k independent attempts (odd k, right versus wrong)"""
    return sum(comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(k // 2 + 1, k + 1))

verifier = lambda p, k: 1 - (1 - p) ** k

print(" k   vote p=0.6   vote p=0.4   verifier p=0.4")
for k in (1, 3, 5, 15, 45):
    print(f"{k:2}      {majority(0.6, k):.3f}        {majority(0.4, k):.3f}        {verifier(0.4, k):.3f}")

def multiply_steps(a, b):
    steps, total = [], 0
    for place, digit in enumerate(reversed(str(b))):
        partial = a * int(digit) * 10 ** place
        total += partial
        steps.append(f"{a} x {digit} x {10 ** place} = {partial}")
    return steps, total

steps, total = multiply_steps(347, 829)
print("written steps:", "; ".join(steps), f"; sum = {total}", "| correct:", total == 347 * 829)

answer_tokens, thinking_tokens, tokens_per_second = 100, 2000, 50
print(f"answer alone {answer_tokens / tokens_per_second:.0f} s, with thinking {(answer_tokens + thinking_tokens) / tokens_per_second:.0f} s, "
      f"{(answer_tokens + thinking_tokens) / answer_tokens:.0f}x the tokens")
```

```text
 k   vote p=0.6   vote p=0.4   verifier p=0.4
 1      0.600        0.400        0.400
 3      0.648        0.352        0.784
 5      0.683        0.317        0.922
15      0.787        0.213        1.000
45      0.914        0.086        1.000
written steps: 347 x 9 x 1 = 3123; 347 x 2 x 10 = 6940; 347 x 8 x 100 = 277600 ; sum = 287663 | correct: True
answer alone 2 s, with thinking 42 s, 21x the tokens
```

The table shows the rule: if the model is right more than half the time, voting pushes accuracy toward one as attempts grow; if it is right less than half the time, voting pushes toward zero, because the wrong answer becomes the majority. A verifier helps in both cases, but needs a reliable way to judge, which is more available in code and maths than in writing. And the long multiplication steps show how a hard problem turns into three easy steps.

## Common mistakes

- **Asking for an immediate answer to a multi-step problem.** Let the model write its steps.
- **Voting when single-attempt accuracy is low.** It amplifies the error.
- **Using a reasoning model for simple questions.** Slower and more expensive for no gain.
- **Trusting written reasoning as a faithful explanation.** It may not reflect the real computation.
- **Zero-temperature attempts for voting.** They are all identical, so voting achieves nothing.

## Exercises

**1.** A model is right with probability 0.7. What is the accuracy of voting with three attempts?

<details>
<summary>Solution</summary>

$3 \times 0.49 \times 0.3 + 0.343 = 0.441 + 0.343 = 0.784$.

</details>

**2.** How many attempts do you need with a perfect verifier to reach 99% if $p = 0.3$?

<details>
<summary>Solution</summary>

$1 - 0.7^k \geq 0.99$, so $0.7^k \leq 0.01$, giving $k \geq \ln 0.01 / \ln 0.7 = 12.9$, so 13 attempts.

</details>

**3.** Why are reasoning models trained especially on maths and programming?

<details>
<summary>Solution</summary>

Because answer correctness can be checked automatically, so the reward is reliable and needs no human judgement.

</details>

## Summary

- Each token is fixed compute, so writing before answering gives extra compute.
- Reasoning models learn this with reinforcement learning on checkable answers.
- Voting helps only if single-attempt accuracy is above one half; a verifier always helps.
- Thinking costs time and money, and is not a guaranteed explanation.

## References

1. Wei et al. (2022), [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)
2. Wang et al. (2022), [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)
3. DeepSeek-AI (2025), [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/07-reasoning.md) · [Previous: Scaling laws](../11-llms/06-scaling-laws.md) · [Next: Hallucinations](../11-llms/08-hallucinations.md)
<!-- /nav -->
