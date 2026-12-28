<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/02-research-question.md) · [Previous: How to read a paper](../26-research/01-reading-papers.md) · [Next: Experiment design and ablation](../26-research/03-experiment-design.md)
<!-- /nav -->

# From idea to research question

## What you will learn

- The difference between a general idea and an answerable research question.
- Formulating the question: the variable you change, the metric, the comparison, and the result that would prove you wrong.
- Checking feasibility before starting: how many examples you need to see the difference, and how much compute training costs.

## The problem

You have an idea: "I want to make language models understand Arabic better". A nice idea, but not a research question. You do not know where to start, when to stop, or how to know you succeeded. Six months later, you will have tried twenty things without a clear result. Good research starts with a question narrow enough to be answered, and important enough to deserve the answer.

## An everyday example

A doctor wants to "cure heart disease". That is a life goal, not an experiment. The research question: "Does drug X lower systolic blood pressure by at least 5 mmHg within 8 weeks, compared with a placebo, in patients aged 40 to 60?". It has a variable (the drug), a metric (the pressure), a threshold (5 mm), a comparison (the placebo), a duration, and a population. And before the trial, they compute how many patients are needed to see a 5 mm difference if it exists.

## The idea in a picture

```mermaid
flowchart TB
    I["Idea: better Arabic"] --> N["Narrow: which part? tokenisation"]
    N --> Q["Question: does an Arabic tokeniser lower perplexity 5% at equal size?"]
    Q --> F{"Feasible: data? compute? sample size?"}
    F -->|"no"| N
    F -->|"yes"| E["An experiment with a falsifying result"]
```

## Explanation

**From idea to question.** Narrow it: which part of "understanding Arabic"? Perhaps splitting words into tokens (module 09). Then specify: what you change (a tokeniser trained on Arabic instead of a general one), what you hold fixed (model size, data, compute), the metric (perplexity on held-out Arabic text, and accuracy on a downstream task), and the comparison (the general tokeniser). And finally: what result says your hypothesis is wrong? "If perplexity does not drop by at least 2%, the tokeniser is not the bottleneck".

**Feasibility: sample size.** Before the experiment, ask: if the true effect is the size I expect, will my experiment see it? "Statistical power" is the probability the experiment detects an effect that really exists. We usually want it at least 80%. An experiment with 30% power usually sees nothing even if your idea is right, so it wastes your time and you wrongly conclude the idea failed. Power grows with the number of examples, the effect size, and less noise.

**Feasibility: compute.** Training a transformer costs roughly $6 \times N \times D$ floating-point operations, where $N$ is the number of parameters and $D$ the number of training tokens. A 100-million-parameter model on a billion tokens: $6 \times 10^8 \times 10^9 = 6 \times 10^{17}$. A card actually achieving about $3 \times 10^{13}$ operations a second needs $2 \times 10^4$ seconds, i.e. about 5.6 hours. This simple calculation tells you whether your experiment is possible on your machine before you start.

## Work it out by hand

You expect your method to raise accuracy from 80% to 82%. On 500 examples per method, each accuracy's standard error is about $\sqrt{0.8 \times 0.2 / 500} = 0.018$, and the difference's about $0.018 \times \sqrt{2} = 0.025$. The expected 0.02 gap is less than one deviation: very weak power. For the gap to become about 2.8 deviations (roughly 80% power), the error must shrink about 3.5 times, i.e. about 12 times more examples: nearly 6,000 per method.

## Try it in code

```python
import numpy as np

def power(n, base=0.80, improved=0.82, trials=4000, seed=0):
    """how often does the experiment detect an improvement that really exists?"""
    rng = np.random.default_rng(seed)
    a = rng.binomial(n, base, trials) / n
    b = rng.binomial(n, improved, trials) / n
    pooled = (a + b) / 2
    z = (b - a) / np.sqrt(2 * pooled * (1 - pooled) / n)
    return np.mean(z > 1.96)                                          # significant at the 5% level, two-sided

for n in (500, 2000, 6000, 10000):
    print(f"{n:6} examples per method: power {power(n):.0%}")

def training_hours(parameters, tokens, flops_per_second=3e13):
    return 6 * parameters * tokens / flops_per_second / 3600         # the 6ND rule of thumb

print()
for name, parameters, tokens in (("small (lab)", 10e6, 200e6), ("medium", 100e6, 1e9), ("large", 1e9, 20e9)):
    print(f"{name:12} {parameters / 1e6:6.0f}M parameters, {tokens / 1e9:5.1f}B tokens: about {training_hours(parameters, tokens):8.1f} GPU hours")

question = {
    "change": "Arabic-trained tokeniser instead of a general one",
    "hold fixed": "model size, training tokens, compute",
    "metric": "perplexity on held-out Arabic text",
    "comparison": "the general tokeniser, same 3 seeds",
    "falsified if": "perplexity drops less than 2%",
}
print("\nready to run:", all(question.values()), "| fields:", ", ".join(question))
```

```text
   500 examples per method: power 12%
  2000 examples per method: power 37%
  6000 examples per method: power 80%
 10000 examples per method: power 95%

small (lab)      10M parameters,   0.2B tokens: about      0.1 GPU hours
medium          100M parameters,   1.0B tokens: about      5.6 GPU hours
large          1000M parameters,  20.0B tokens: about   1111.1 GPU hours

ready to run: True | fields: change, hold fixed, metric, comparison, falsified if
```

The hand calculation matches the simulation: 500 examples per method detect the improvement from 80% to 82% in only about 12% of cases, so the experiment usually says "no difference" although there is one. Nearly 6,000 examples reach about 80%. And in compute: the small model trains in minutes, the medium in hours, and the large needs about a thousand hours, i.e. beyond one machine. And before any run, the question is written with all its fields, including the result that would prove it wrong.

## Common mistakes

- **A broad idea without a question.** You do not know when you succeed or fail.
- **Changing many things together.** You do not know which caused the result.
- **An underpowered experiment.** "No difference" does not mean the idea is wrong.
- **No falsifying result.** Every outcome is interpreted in the idea's favour.
- **Starting without computing the cost.** You discover weeks later the experiment is impossible on your machine.

## Exercises

**1.** How many floating-point operations to train a 50-million-parameter model on 500 million tokens?

<details>
<summary>Solution</summary>

$6 \times 5 \times 10^7 \times 5 \times 10^8 = 1.5 \times 10^{17}$.

</details>

**2.** Turn "I want faster models" into a research question.

<details>
<summary>Solution</summary>

Example: "Does 4-bit quantisation cut per-token generation time by 30% on a 16 GB card, with a perplexity increase under 3%, compared with 16-bit?".

</details>

**3.** Your experiment said "no difference" with 25% power. What do you conclude?

<details>
<summary>Solution</summary>

Almost nothing: the experiment would miss the effect 75% of the time even if it existed. Add examples or reduce noise.

</details>

## Summary

- A research question: a variable, a metric, a comparison, fixed factors, and a falsifying result.
- Compute power before the experiment; we measured: 500 examples are not enough to see two points.
- Compute the compute with the $6ND$ rule before starting.

## References

1. Kaplan et al. (2020), [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
2. Card et al. (2020), [With Little Power Comes Great Responsibility](https://arxiv.org/abs/2010.06595)
3. Platt (1964), [Strong Inference](https://doi.org/10.1126/science.146.3642.347)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/02-research-question.md) · [Previous: How to read a paper](../26-research/01-reading-papers.md) · [Next: Experiment design and ablation](../26-research/03-experiment-design.md)
<!-- /nav -->
