<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/03-experiment-design.md) · [Previous: From idea to research question](../26-research/02-research-question.md) · [Next: Reproducibility](../26-research/04-reproducibility.md)
<!-- /nav -->

# Experiment design and ablation

## What you will learn

- Designing a fair experiment: change one variable, hold the rest fixed, and repeat over several splits or seeds.
- The ablation study: remove each part of your method on its own, to learn what really contributes.
- Why a single split's result lies, and how ablation reveals a harmful part, measured.

## The problem

You designed a "new method" for classifying handwritten digits, with three parts: standardising feature scales, augmenting the data by shifting images one pixel in each direction, and stronger regularisation. Each part sounds like a good idea, and papers praise each of them. You ran it once, and it gave 89%. Is it good? Which part helps? And was the simple baseline, with none of this, really worse?

## An everyday example

A chef develops a cake recipe: added an extra egg, changed the type of flour, and lowered the temperature. The cake is better. But why? Perhaps the egg alone is the reason, and the new flour hurts a little and costs more. To know, they bake cakes removing each change on its own. And they do not judge from one cake: the oven varies from day to day, so they bake each version several times.

## The idea in a picture

```mermaid
flowchart TB
    F["Full method: scale + shift + regularise"] --> A1["No scaling"]
    F --> A2["No shifting"]
    F --> A3["No strong regularisation"]
    B["Baseline: none of these"]
    A1 --> T["Each version on 10 splits: mean and deviation"]
    A2 --> T
    A3 --> T
    B --> T
    F --> T
```

## Explanation

**One change at a time.** To know the effect of something, compare two versions that differ only in it. If you change two things together, you do not know which is the cause. The ablation study applies this to your method: the full version, then one version per removed part, plus the baseline. A part whose removal does not hurt does not deserve its place, and a part whose removal helps is harmful. Good papers always publish the ablation table.

**Repetition.** The result of one data split (or one seed) contains luck. Another split may give a different ranking of the versions. So we repeat over several splits or seeds, and report the mean and deviation. And the paired comparison (both versions on the same splits) is stronger, because the split's difficulty cancels out of the difference. A common, serious mistake: trying many seeds and publishing only the best ("the seed lottery").

**Parts do not work alone.** The effect depends on context. Augmenting data by shifting is excellent for convolutional networks (module 06), because they see patterns wherever they are in the image. But a linear model gives every pixel a fixed weight in its place, so a shifted image looks like a different digit to it, and augmenting with it confuses it. "A good idea in papers" is not evidence; measurement on your model and your data is the evidence.

## Work it out by hand

Two versions on 4 splits: A = [0.90, 0.92, 0.88, 0.94], and B = [0.91, 0.93, 0.89, 0.93]. The means are 0.910 and 0.915. The differences B − A = [+0.01, +0.01, +0.01, −0.01]: B is better on 3 of 4. But A's deviation is about 0.022 and B's about 0.017, much larger than the 0.005 difference in means. Had you looked at the fourth split alone, you would say A is better. And the paired differences are far less spread than the results themselves, because each split's difficulty cancels.

## Try it in code

```python
import warnings
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
digits = load_digits()

def shift(images, dr, dc):
    padded = np.pad(images.reshape(-1, 8, 8), ((0, 0), (1, 1), (1, 1)))
    return padded[:, 1 - dr:9 - dr, 1 - dc:9 - dc].reshape(-1, 64)   # a one-pixel shift without wrap-around

def run(scale, augment, strong, split):
    x_train, x_test, y_train, y_test = train_test_split(digits.data, digits.target, train_size=300,
                                                        random_state=split, stratify=digits.target)
    if augment:
        x_train = np.vstack([x_train] + [shift(x_train, dr, dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))])
        y_train = np.tile(y_train, 5)
    if scale:
        scaler = StandardScaler().fit(x_train)
        x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    model = LogisticRegression(alpha=20.0 if strong else 1.0, max_iter=3000).fit(x_train, y_train)
    return model.score(x_test, y_test)

versions = {"full method": (1, 1, 1), "  without scaling": (0, 1, 1), "  without shifting": (1, 0, 1),
            "  without strong regularisation": (1, 1, 0), "baseline (none)": (0, 0, 0)}
splits = range(10)                                                    # every version on the same ten splits
results = {name: np.array([run(*parts, split) for split in splits]) for name, parts in versions.items()}
for name, scores in results.items():
    print(f"{name:32} mean {scores.mean():.2f} ± {scores.std():.2f}")

gap = results["  without shifting"] - results["full method"]
print(f"\nremoving the shift helps on {np.sum(gap > 0)} of 10 splits, by {gap.mean():.2f} on average")
print("full method beats the baseline:", results["full method"].mean() > results["baseline (none)"].mean())
best_single = max(splits, key=lambda s: results["full method"][s] - results["baseline (none)"][s])
print(f"seed lottery: on its luckiest split the full method still trails the baseline by "
      f"{results['baseline (none)'][best_single] - results['full method'][best_single]:.2f}")
```

```text
full method                      mean 0.90 ± 0.01
  without scaling                mean 0.86 ± 0.01
  without shifting               mean 0.93 ± 0.01
  without strong regularisation  mean 0.87 ± 0.01
baseline (none)                  mean 0.94 ± 0.01

removing the shift helps on 10 of 10 splits, by 0.03 on average
full method beats the baseline: False
seed lottery: on its luckiest split the full method still trails the baseline by 0.02
```

The full method, with its three "good" parts, is worse than the simple baseline. And the ablation study revealed why: removing the shift raises accuracy a lot, on all ten splits. Shifting, excellent for convolutional networks, confuses the linear model. And notice the deviation between splits is about a full point, so comparing two close versions from one split means nothing. And even if we played the "seed lottery" and picked the method's best split, it would not beat the baseline: the effect here is bigger than luck, and in the wrong direction. This is an honest negative result, and it deserves publishing as much as positive results.

## Common mistakes

- **Changing many things together.** You do not know which is the cause.
- **A single run.** Luck decides the ranking.
- **Publishing the best seed.** The "seed lottery" inflates the result.
- **No simple baseline.** It may be better than your method.
- **Trusting that a part works because it succeeded in another context.** Measure it in yours.

## Exercises

**1.** A method with 4 parts. How many versions in a full ablation study (each part alone, plus the full and the baseline)?

<details>
<summary>Solution</summary>

4 removed versions + the full + the baseline = 6.

</details>

**2.** Why do we run all versions on the same splits?

<details>
<summary>Solution</summary>

So the comparison is paired: each split's difficulty affects all versions equally, so it cancels out of the difference.

</details>

**3.** Removing a part did not change accuracy. What do you do with it?

<details>
<summary>Solution</summary>

Remove it from the method, unless it has another measured benefit (speed, robustness); every part without effect is complexity for nothing.

</details>

## Summary

- Change one variable, repeat over splits or seeds, and report the deviation.
- The ablation study: remove each part on its own, and compare with the baseline.
- We measured: the full method lost to the baseline, and ablation revealed that shifting is the cause on every split.

## References

1. Melis, Dyer & Blunsom (2017), [On the State of the Art of Evaluation in Neural Language Models](https://arxiv.org/abs/1707.05589)
2. Bouthillier et al. (2021), [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098)
3. Picard (2021), [Torch.manual_seed(3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision](https://arxiv.org/abs/2109.08203)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/03-experiment-design.md) · [Previous: From idea to research question](../26-research/02-research-question.md) · [Next: Reproducibility](../26-research/04-reproducibility.md)
<!-- /nav -->
