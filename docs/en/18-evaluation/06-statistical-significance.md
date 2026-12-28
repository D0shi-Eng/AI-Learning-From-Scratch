<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/06-statistical-significance.md) · [Previous: LLM as judge](../18-evaluation/05-llm-as-judge.md) · [Next: FP32, FP16 and INT4](../19-optimization/01-number-formats.md)
<!-- /nav -->

# Is the difference real?

## What you will learn

- The confidence interval: how much a number could change if we measured again with other examples.
- The paired comparison: two systems on the same examples.
- McNemar's test, and the difference between "no difference" and "we found no difference".

## The problem

Model A has 84% accuracy and model B 82% on 300 examples. Is A better? If we measured again on 300 other examples, the order might flip. A small gap can be chance in the choice of examples. We saw this repeatedly in this course: changing seeds moved accuracy by two or three points. This lesson gives you tools that say when a difference is real.

## An everyday example

A poll asked 300 people and 52% said "yes". Newspapers write "most say yes", but the margin of error for 300 people is about six points, so the truth could be 46% or 58%. The number without its margin is half the information.

## The idea in a picture

```mermaid
flowchart TB
    T["300 results: right or wrong"] --> R["Resample with replacement 2000 times"]
    R --> D["2000 accuracies"]
    D --> I["Percentiles 2.5 and 97.5 = 95% interval"]
```

## Explanation

**The bootstrap confidence interval.** We have 300 right-or-wrong results. We draw 300 results from them with replacement, so some repeat and some are missing, and compute the accuracy. We repeat this 2000 times, sort the accuracies, and take the values at 2.5% and 97.5%. That is a 95% confidence interval: roughly, if we repeated the whole experiment with new examples from the same distribution, the true accuracy would fall inside intervals made this way 95% of the time. The method needs no formulas and works for any metric.

**The paired comparison.** When comparing two systems on the same examples, we do not compare their intervals. Some examples are hard for both and some easy for both, which tells us nothing about the difference. We draw the same examples for both systems and compute the accuracy difference, getting an interval for the difference. If it excludes zero, the difference is real at 95% confidence.

**McNemar's test.** It looks only at the examples where the two systems differ: how often A was right and B wrong, and how often the reverse. If the systems were truly equal, those two counts would be like coin tosses. The test computes the probability of seeing a gap this large or larger by chance: the p-value. If it is below 0.05 we call the difference significant.

**"We found no difference" is not "no difference".** If the interval runs from $-4$ to $+4$ points, we do not know whether the difference is zero or three points. We need more examples to know. Seeds are another source of spread: the same system trained differently gives a different number, so comparing one run with one run mixes the two.

## Work it out by hand

Accuracy $p = 0.84$ on $n = 300$. The standard error is $\sqrt{p(1-p)/n} = \sqrt{0.84 \times 0.16 / 300} = 0.021$. A 95% interval is roughly $0.84 \pm 1.96 \times 0.021 = [0.80, 0.88]$. To halve the margin you need four times the examples, because the margin scales with $1/\sqrt{n}$.

## Try it in code

```python
import math, random
from labs.llm.evaluate import bootstrap, mcnemar, paired_bootstrap

random.seed(0)
a = [int(random.random() < 0.84) for _ in range(300)]
low, high = bootstrap(a)
p = sum(a) / len(a)
margin = 1.96 * math.sqrt(p * (1 - p) / len(a))
print(f"accuracy={p:.3f} bootstrap=[{low:.3f}, {high:.3f}] formula=[{p - margin:.3f}, {p + margin:.3f}]")

# a second system: same results except 12 only the first gets and 4 only it gets
b = list(a)
right, wrong = [i for i, x in enumerate(a) if x], [i for i, x in enumerate(a) if not x]
for i in right[:12]:
    b[i] = 0
for i in wrong[:4]:
    b[i] = 1
print("difference:", (sum(a) - sum(b)) / 300, "paired interval:", paired_bootstrap(a, b))
only_a, only_b, p_value = mcnemar(a, b)
print(f"only A right={only_a} only B right={only_b} p={p_value:.3f}")
```

```text
accuracy=0.823 bootstrap=[0.783, 0.867] formula=[0.780, 0.866]
difference: 0.02666666666666667 paired interval: (0.0, 0.05333333333333334)
only A right=12 only B right=4 p=0.077
```

The two methods give close intervals. The gap between the systems is 2.7 points. Its paired interval barely excludes zero or touches it, and McNemar's p-value is near 0.05: a borderline case we do not settle. Now the real comparison from module 17: full tuning and LoRA on the same examples.

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, torch
from pathlib import Path
from labs.llm.evaluate import bootstrap, mcnemar, paired_bootstrap
from labs.llm.finetune import add_lora, answer, task_data, tune
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
base, _ = load("runs/10m/best.pt", "cuda")
results = {}
for method in ("full", "lora"):
    torch.manual_seed(0)
    model = copy.deepcopy(base)
    params = list(model.parameters()) if method == "full" else add_lora(model)
    tune(model, params, train, tok, lr=1e-4 if method == "full" else 1e-3, device="cuda")
    model.eval()
    results[method] = [int(answer(model, tok, q, device="cuda") == a) for q, a in test]
    low, high = bootstrap(results[method])
    print(f"{method}: accuracy={sum(results[method]) / len(test):.3f} interval=[{low:.3f}, {high:.3f}]")
low, high = paired_bootstrap(results["full"], results["lora"])
only_full, only_lora, p = mcnemar(results["full"], results["lora"])
print(f"difference interval=[{low:.3f}, {high:.3f}] only full right={only_full} only LoRA right={only_lora} p={p:.2f}")
```

```text
full: accuracy=0.837 interval=[0.793, 0.877]
lora: accuracy=0.837 interval=[0.797, 0.877]
difference interval=[-0.040, 0.040] only full right=20 only LoRA right=20 p=1.00
```

The accuracy is exactly equal, but the two methods differed on dozens of examples: each got right examples the other got wrong, in equal numbers. The true difference could be anywhere between the interval's ends. We cannot say the methods are equal, only that this test does not tell them apart.

## Common mistakes

- **A number without a confidence interval.**
- **Comparing two intervals instead of a paired comparison.** The test loses power.
- **"No difference" from a wide interval.** Say "we found no difference at this number of examples".
- **Running twenty comparisons and announcing the significant one.** By chance one in twenty comes out significant.
- **One run per system.** Seed spread enters the difference.

## Exercises

**1.** 90% accuracy on 100 examples. What is the rough interval, and how many examples do you need for a two-point margin?

<details>
<summary>Solution</summary>

The standard error is $\sqrt{0.9 \times 0.1 / 100} = 0.03$, and the interval $0.90 \pm 0.059$. For a 0.02 margin: $n = 1.96^2 \times 0.09 / 0.02^2 \approx 864$ examples.

</details>

**2.** Two systems differed on 10 examples: A was right on 8 and B on 2. Is the difference significant?

<details>
<summary>Solution</summary>

The probability of 2 or fewer in 10 coin tosses is $56/1024$, and the two-sided value $0.11$. Not significant at 0.05, even though A won four times as often.

</details>

**3.** Why are many examples not enough if you have one run per system?

<details>
<summary>Solution</summary>

Because examples only resolve the spread of the test. The spread of training itself, the seeds, only shows by repeating training.

</details>

## Summary

- Every number has a confidence interval, and the bootstrap computes it for any metric.
- Compare two systems on the same examples: a paired interval and McNemar's test.
- "We found no difference" is not "no difference".
- Full tuning and LoRA: equal accuracy and disagreement on dozens of examples, so this test does not decide between them.

## References

1. Efron & Tibshirani (1994), [An Introduction to the Bootstrap](https://doi.org/10.1201/9780429246593)
2. Dror et al. (2018), [The Hitchhiker's Guide to Testing Statistical Significance in NLP](https://aclanthology.org/P18-1128/)
3. Dietterich (1998), [Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms](https://doi.org/10.1162/089976698300017197)
4. Madaan et al. (2024), [Quantifying Variance in Evaluation Benchmarks](https://arxiv.org/abs/2406.10229)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/06-statistical-significance.md) · [Previous: LLM as judge](../18-evaluation/05-llm-as-judge.md) · [Next: FP32, FP16 and INT4](../19-optimization/01-number-formats.md)
<!-- /nav -->
