<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/05-llm-as-judge.md) · [Previous: Build your own eval](../18-evaluation/04-build-your-eval.md) · [Next: Is the difference real?](../18-evaluation/06-statistical-significance.md)
<!-- /nav -->

# LLM as judge

## What you will learn

- When we need one model to judge another model's answers.
- The biases of automatic judges: position, length and self-preference.
- How to check that a judge agrees with people: the kappa coefficient.

## The problem

In counting and classification tasks the answer has one correct value. But how do you measure the quality of a summary or a reply to a customer? There is no literal comparison, and people are slow and expensive. The common solution today: a large model reads the question and answer and judges. This works well in many cases, but automatic judges have systematic biases, and if you do not measure them you will measure their bias instead of the model's quality.

## An everyday example

A cooking-contest jury always tasted the dishes in the same order. The organisers found that the first dish won more than the others. The fix: serve the dishes in a different order to each judge and measure whether the verdict changes. Most important: compare the jury's verdicts with expert tasters' on a sample of dishes.

## The idea in a picture

```mermaid
flowchart TB
    Q["Question + answer A + answer B"] --> J1["Judge: A then B"]
    Q --> J2["Judge: B then A"]
    J1 & J2 --> C{"Same winner?"}
    C -->|"yes"| V["Stable verdict"]
    C -->|"no"| T["Tie"]
    V --> K["Compare with people: kappa"]
```

## Explanation

**Two forms of judging.** The first is a score for one answer, such as from 1 to 10. The second compares two answers: which is better? Comparison is usually more stable, because absolute scores shift with the wording of the prompt, and comparison needs no fixed scale.

**Position bias.** Most models lean towards preferring the first or the second answer by its position, regardless of content. The fix: ask twice in opposite orders. If the two verdicts agree, the verdict is stable; if they differ, we count a tie. The rate of disagreement is itself a measure of how much we trust the judge.

**Length bias and self-preference.** Automatic judges lean towards longer, more detailed answers, even when the shorter one is more correct. They lean towards answers from their own model or family. The fixes: explicit instructions to ignore length, comparing answers of similar length, and a judge from a different family than the models being measured.

**Validating the judge.** Before trusting an automatic judge, collect human verdicts on a hundred examples or more, and measure agreement. Raw agreement is misleading: if 80% of examples are "A is better", a judge that always says "A" agrees 80%. Cohen's kappa subtracts the agreement expected by chance: zero means agreement like chance, one means full agreement. Above 0.6 is usually considered good agreement.

**In this course.** Our ten-million-parameter model is too weak to be a judge. So in the code we build a stand-in judge from a written rule with a deliberate position bias, to see how the protocol detects and treats it. The protocol itself works unchanged with any large model.

## Work it out by hand

100 examples. People said "A" in 80 and "B" in 20. The automatic judge said "A" in 85, agreeing with people on 75 of the 80 and 10 of the 20: agreement $85\%$. Expected by chance: $0.80 \times 0.85 + 0.20 \times 0.15 = 0.71$. Kappa $= (0.85 - 0.71) / (1 - 0.71) = 0.48$. 85% agreement looks excellent, but kappa is moderate.

## Try it in code

```python
import random
from labs.llm.evaluate import cohen_kappa

random.seed(0)
# counting problems: two answers per question, and a person knows which is right
items = []
for _ in range(200):
    truth = random.randint(2, 9)
    wrong = truth + random.choice([-1, 1])
    a, b = (truth, wrong) if random.random() < 0.5 else (wrong, truth)
    items.append((truth, a, b))
human = ["A" if a == truth else "B" for truth, a, b in items]

def biased_judge(truth, first, second):
    """a stand-in judge: judges by content 60% of the time, says "first" otherwise"""
    if random.random() < 0.6:
        return "A" if first == truth else "B"
    return "A"

once = [biased_judge(t, a, b) for t, a, b in items]
swapped = [{"A": "B", "B": "A"}[biased_judge(t, b, a)] for t, a, b in items]
stable = [x if x == y else "tie" for x, y in zip(once, swapped)]
print(f"people say A {human.count('A') / 200:.0%}")
print(f"one order:   says A {once.count('A') / 200:.0%}, agreement {sum(x == h for x, h in zip(once, human)) / 200:.0%}, kappa {cohen_kappa(once, human):.2f}")
print(f"both orders: ties {stable.count('tie') / 200:.0%}, agreement on the rest {sum(x == h for x, h in zip(stable, human) if x != 'tie') / sum(x != 'tie' for x in stable):.0%}")
```

```text
people say A 52%
one order:   says A 70%, agreement 82%, kappa 0.64
both orders: ties 38%, agreement on the rest 100%
```

People say "A" in about half the examples, and the judge in one order says it in about 70%: that is position bias. Agreement above 80% looks good, and kappa is clearly lower. With both orders more than a third of examples became ties, and agreement on the rest is complete. This stand-in judge errs only by position, so the protocol isolated all of its error. With a real judge some error remains in the stable examples, and kappa measures it.

## Common mistakes

- **Trusting the automatic judge without comparing it with people.**
- **A single order.** Position bias enters the result.
- **Agreement without kappa.** The common class inflates agreement.
- **A judge from the same family as the model being measured.** It prefers its own style.
- **Vague judging instructions.** Write explicit criteria: correctness first, then clarity, and ignore length.

## Exercises

**1.** A judge always says "A", and people said "A" in 70%. What are the agreement and kappa?

<details>
<summary>Solution</summary>

Agreement is 70%. Expected by chance $0.7 \times 1 + 0.3 \times 0 = 0.7$, so kappa $= 0$: the judge adds nothing.

</details>

**2.** Judging in both orders gave 30% ties. What does that mean?

<details>
<summary>Solution</summary>

In a third of examples the judge changes its mind from the order alone, so its verdict there does not depend on content. Either the answers really are close, or the judge is weak and needs a stronger model or clearer instructions.

</details>

**3.** Why is comparing two answers more stable than a 1 to 10 score?

<details>
<summary>Solution</summary>

Because the judge needs no absolute scale that holds across examples. It only has to see the difference between two answers in front of it.

</details>

## Summary

- Automatic judges measure open tasks with no single answer.
- They have systematic biases: position, length and self-preference.
- Judge in both orders and count disagreement as a tie.
- Validate the judge with kappa against human verdicts.

## References

1. Zheng et al. (2023), [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
2. Wang et al. (2023), [Large Language Models are not Fair Evaluators](https://arxiv.org/abs/2305.17926)
3. Panickssery et al. (2024), [LLM Evaluators Recognize and Favor Their Own Generations](https://arxiv.org/abs/2404.13076)
4. Cohen (1960), [A Coefficient of Agreement for Nominal Scales](https://doi.org/10.1177/001316446002000104)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/05-llm-as-judge.md) · [Previous: Build your own eval](../18-evaluation/04-build-your-eval.md) · [Next: Is the difference real?](../18-evaluation/06-statistical-significance.md)
<!-- /nav -->
