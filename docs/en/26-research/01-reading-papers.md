<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/01-reading-papers.md) · [Previous: JEPA](../25-robotics-and-world-models/05-jepa.md) · [Next: From idea to research question](../26-research/02-research-question.md)
<!-- /nav -->

# How to read a paper

## What you will learn

- The three-pass reading method: why you do not read a paper from start to end.
- The questions that reveal a paper's strength: what is the claim, what is the evidence, what is the comparison.
- Checking a numerical claim yourself: is a 1% gain on this test set bigger than luck?

## The problem

Thousands of AI papers are published every month. Each says its method is "better than the state of the art". You cannot read them all, nor believe them all. A paper says: "our method raised accuracy from 91.2% to 92.0%". Is this a discovery, or noise? And did they compare fairly? Good reading is a skill: knowing quickly whether a paper deserves your time, then assessing its claim with a critical eye.

## An everyday example

A detective reading a case file: they do not start with every page from the first. They read the summary first to know whether the case concerns them. Then they read the main evidence and ask: does it really prove the charge? What is missing? Is there another explanation? And only if the case matters do they reconstruct the events themselves step by step.

## The idea in a picture

```mermaid
flowchart TB
    P1["Pass 1 (10 min): title, abstract, figures, conclusion"] --> D{"Worth it?"}
    D -->|"no"| S["Stop"]
    D -->|"yes"| P2["Pass 2 (1 h): method, experiments, comparisons"]
    P2 --> P3["Pass 3 (hours): rebuild or implement it"]
```

## Explanation

**The three passes.** The first, ten minutes: the title, abstract, introduction, section headings, figures and tables, and conclusion. You come out with an answer: what is the problem? What is the main claim? Does it concern me? The second, about an hour: read the method and experiments carefully, and look at each figure: what is on the axes? Are there error bars? Skip mathematical proofs for now. The third, for very important papers: rebuild the argument yourself, or implement the method, and you discover the hidden assumptions.

**The critic's questions.** What exactly is the claim, and do the experiments really test it? What is the baseline, and was it tuned with the same care as the new method? How many random seeds, and are there confidence intervals? Was the test set used for selection (module 23)? Is there an ablation study showing which part of the method caused the gain? And are the code and data published? A paper that answers all of these well is rare and precious.

**Check the numbers yourself.** Many claims can be checked with a simple calculation. Accuracy on 1,000 examples has a standard error of about $\sqrt{p(1-p)/n}$. At 92%: $\sqrt{0.92 \times 0.08 / 1000} \approx 0.0086$, i.e. about 0.9 points. A 0.8-point difference between two methods is smaller than the noise, unless the paper proves otherwise with a paired comparison on the same examples. These calculations take a minute, and protect you from believing noise.

## Work it out by hand

A paper: the baseline 91.2%, and the new method 92.0%, on 1,000 test examples. The difference is 8 examples. If the two methods mostly err on different examples, the standard error of the difference is about $\sqrt{2} \times 0.0086 \approx 0.012$, i.e. 1.2 points. The 0.8 difference is less than one standard deviation: no evidence of improvement. But if the new method fixes 10 examples and breaks only 2, the rest being identical, the paired comparison may make it significant. So we ask: did they publish the per-example predictions?

## Try it in code

```python
import numpy as np

def standard_error(p, n):
    return np.sqrt(p * (1 - p) / n)

print(f"by hand: standard error at 92% on 1000 examples = {standard_error(0.92, 1000):.4f}")

def paired_test(fixed, broken, trials=20000, seed=0):
    """only changed examples matter: with no real difference, each change is a fix or a break with probability one half"""
    rng = np.random.default_rng(seed)
    changed = fixed + broken
    null_gain = 2 * rng.binomial(changed, 0.5, trials) - changed
    return np.mean(np.abs(null_gain) >= abs(fixed - broken))     # the probability of a gap this big by luck alone

def unpaired_test(acc_a, acc_b, n=1000, trials=20000, seed=0):
    rng = np.random.default_rng(seed)
    pooled = (acc_a + acc_b) / 2
    gaps = (rng.binomial(n, pooled, trials) - rng.binomial(n, pooled, trials)) / n
    return np.mean(np.abs(gaps) >= abs(acc_b - acc_a))

print(f"paper claim 91.2% -> 92.0% on 1000 examples, treated as independent: p = {unpaired_test(0.912, 0.920):.2f}")
for fixed, broken in ((10, 2), (40, 32), (8, 0)):
    print(f"paired: new method fixes {fixed:2}, breaks {broken:2} (net +{fixed - broken}): p = {paired_test(fixed, broken):.3f}")

checklist = {
    "baseline tuned as carefully as the new method": False,
    "several random seeds with error bars": False,
    "test set never used for choices": True,
    "ablation of each component": True,
    "code and data published": True,
}
print(f"\ncritic's checklist: {sum(checklist.values())}/{len(checklist)} satisfied; missing: {[k for k, v in checklist.items() if not v]}")
```

```text
by hand: standard error at 92% on 1000 examples = 0.0086
paper claim 91.2% -> 92.0% on 1000 examples, treated as independent: p = 0.49
paired: new method fixes 10, breaks  2 (net +8): p = 0.039
paired: new method fixes 40, breaks 32 (net +8): p = 0.410
paired: new method fixes  8, breaks  0 (net +8): p = 0.009

critic's checklist: 3/5 satisfied; missing: ['baseline tuned as carefully as the new method', 'several random seeds with error bars']
```

The hand calculation matches: a standard error of about 0.9 points. Treating the two methods as independent gives a large probability that a 0.8-point gap appears by luck alone: no evidence. But the paired comparison changes the story: the same net gain (+8) is convincing if it comes from 10 fixes and 2 breaks, and unconvincing if it comes from 40 fixes and 32 breaks, because the two methods then differ a lot without a clear direction. And the strongest case: 8 fixes with no breaks at all. The single number in the table is not enough to judge; you need how the change was distributed over the examples.

## Common mistakes

- **Reading every paper from start to end.** The first pass is enough for most.
- **Believing the abstract.** The abstract is marketing; the evidence is in the experiments.
- **Ignoring the baseline.** A weak baseline makes any method look excellent.
- **A small difference without a confidence interval.** It may be noise.
- **Getting stuck on proofs in the first pass.** Skip them, and return if the paper deserves it.

## Exercises

**1.** Accuracy of 80% on 400 examples. What is the standard error?

<details>
<summary>Solution</summary>

$\sqrt{0.8 \times 0.2 / 400} = \sqrt{0.0004} = 0.02$, i.e. two points.

</details>

**2.** A paper compares its method after tuning 50 settings against a baseline with its default settings. What is the problem?

<details>
<summary>Solution</summary>

An unfair comparison: part of the gain may come from the tuning, not the method; the baseline must be tuned with the same effort.

</details>

**3.** What do you look for in the first pass to decide whether to continue?

<details>
<summary>Solution</summary>

The problem, the main claim, the kind of evidence (figures and tables), whether it relates to your work, and whether the code is published.

</details>

## Summary

- Three passes: a quick look, then reading the method and experiments, then rebuilding.
- Ask about the baseline, the seeds, the ablation, and the code.
- We measured: a 0.8-point gap on 1,000 examples proves nothing alone; the paired comparison decides.

## References

1. Keshav (2007), [How to Read a Paper](https://doi.org/10.1145/1273445.1273458)
2. Lipton & Steinhardt (2018), [Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341)
3. Dietterich (1998), [Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms](https://doi.org/10.1162/089976698300017197)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/01-reading-papers.md) · [Previous: JEPA](../25-robotics-and-world-models/05-jepa.md) · [Next: From idea to research question](../26-research/02-research-question.md)
<!-- /nav -->
