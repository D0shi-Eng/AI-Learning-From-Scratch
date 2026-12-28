<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/05-monitoring-and-drift.md) · [Previous: Experiment tracking](../23-mlops/04-experiment-tracking.md) · [Next: CI for models](../23-mlops/06-ci-for-models.md)
<!-- /nav -->

# Monitoring and drift

## What you will learn

- Why a model gets worse after deployment although nobody changed it.
- Data drift and concept drift, and how to measure them with the population stability index (PSI) and the KS test.
- Building a monitor that alerts when the world changes, before the true labels arrive.

## The problem

A model detecting fraud in bank transactions, 95% accurate on deployment day. Six months later it misses many cases, and nobody noticed until customers complained. The model did not change; the world did: fraudsters changed their methods, and customers buy online more. And the harder problem: we only learn the correct label (fraud or not) weeks later. How do we catch the problem early?

## An everyday example

A doctor measures a patient's blood pressure every month. They do not wait for a stroke to learn something changed: a gradual rise in readings is an early warning, so they intervene before the crisis. Model monitoring is like this: we measure the input distribution continuously, and intervene when it drifts from what the model was trained on, before the errors show.

## The idea in a picture

```mermaid
flowchart TB
    T["Training distribution (reference)"] --> C{"Compare each week: PSI"}
    P["This week's production inputs"] --> C
    C -->|"PSI < 0.1"| OK["Stable"]
    C -->|"0.1 – 0.2"| W["Watch"]
    C -->|"PSI > 0.2"| A["Alert: investigate and retrain"]
```

## Explanation

**The two kinds of drift.** "Data drift": the input distribution changes, such as the average transaction amount growing larger. The model sees inputs unlike those it trained on. "Concept drift": the relationship between inputs and the label changes, such as a pattern that used to be innocent becoming a sign of fraud. The first we detect from the inputs alone, immediately. The second needs the labels, so it shows only late.

**The population stability index (PSI).** We split the feature's training values into ten bins of equal count. Then we compute the share of this week's data in each bin. If nothing changed, each bin stays near 10%. The index is $\text{PSI} = \sum (p_i - q_i) \ln(p_i / q_i)$, where $q_i$ is the training share and $p_i$ the week's share. A common industry rule: under 0.1 stable, 0.1 to 0.2 worth watching, over 0.2 a big change. It is a rule of thumb, not a law, so tune it on your data.

**The KS test.** Another statistical method: it measures the largest difference between the two cumulative distributions, and gives a p-value. But beware: with thousands of samples, any tiny difference becomes "statistically significant", even if it never affects the model. So we look at the size of the change (PSI or the KS statistic itself), not at the p-value alone.

**What do we do on an alert?** An alert is not an automatic order to retrain. We check first: is it a real change, or a data pipeline bug (a column now in centimetres instead of metres)? Pipeline bugs are a very common cause of "sudden" drift. If it is real, we collect recent data, label it, retrain, and compare with the current model before replacing it.

## Work it out by hand

Three bins with training shares $[0.5, 0.3, 0.2]$ and this week's shares $[0.3, 0.3, 0.4]$. First bin: $(0.3 - 0.5) \ln(0.3/0.5) = (-0.2)(-0.511) = 0.102$. Second: 0. Third: $(0.4 - 0.2) \ln(2) = 0.2 \times 0.693 = 0.139$. The total is 0.241: above 0.2, a big change.

## Try it in code

```python
import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

def psi(reference, current, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1]
    q = np.bincount(np.searchsorted(edges, reference), minlength=bins) / len(reference)
    p = np.bincount(np.searchsorted(edges, current), minlength=bins) / len(current)
    q, p = np.clip(q, 1e-4, None), np.clip(p, 1e-4, None)            # avoid the log of zero
    return float(np.sum((p - q) * np.log(p / q)))

q, p = np.array([0.5, 0.3, 0.2]), np.array([0.3, 0.3, 0.4])
print(f"by hand: PSI = {np.sum((p - q) * np.log(p / q)):.3f}")

rng = np.random.default_rng(0)

def transactions(n, week):
    amount = rng.lognormal(3 + 0.04 * week, 0.6, n)                  # amounts grow gradually each week
    night = rng.random(n) < 0.2
    risk = 0.03 * amount + 2.0 * night - 4 + (0.08 * week) * night   # and fraudsters move to the night: concept drift
    fraud = rng.random(n) < 1 / (1 + np.exp(-risk))
    return np.column_stack([np.log(amount), night]), fraud

x_train, y_train = transactions(20000, week=0)
model = LogisticRegression(max_iter=1000).fit(x_train, y_train)
for week in (0, 4, 8, 12, 16, 20):
    x, y = transactions(5000, week)
    drift = psi(x_train[:, 0], x[:, 0])
    statistic, p_value = ks_2samp(x_train[:, 0], x[:, 0])
    status = "stable" if drift < 0.1 else "watch" if drift < 0.2 else "ALERT"
    print(f"week {week:2}: PSI {drift:.3f} ({status:6}) KS stat {statistic:.3f} p<0.001 {p_value < 0.001}  "
          f"| accuracy known weeks later {model.score(x, y):.3f}")
```

```text
by hand: PSI = 0.241
week  0: PSI 0.003 (stable) KS stat 0.016 p<0.001 False  | accuracy known weeks later 0.928
week  4: PSI 0.063 (stable) KS stat 0.100 p<0.001 True  | accuracy known weeks later 0.901
week  8: PSI 0.252 (ALERT ) KS stat 0.205 p<0.001 True  | accuracy known weeks later 0.874
week 12: PSI 0.566 (ALERT ) KS stat 0.296 p<0.001 True  | accuracy known weeks later 0.850
week 16: PSI 1.048 (ALERT ) KS stat 0.399 p<0.001 True  | accuracy known weeks later 0.816
week 20: PSI 1.562 (ALERT ) KS stat 0.486 p<0.001 True  | accuracy known weeks later 0.794
```

The hand calculation matches. In the simulation: amounts grow slightly each week, and fraudsters move to the night. PSI rises gradually: stable at first, then "watch", then "alert". Accuracy falls over time, but we only know it weeks later when the labels arrive. PSI, however, is computed from the inputs alone, on the day they arrive: an early warning. And notice the KS p-value: it becomes "significant" very early, even for a small change that does not deserve an alarm. This is why we judge by the size of the change, not the p-value.

## Common mistakes

- **Waiting for labels to detect the problem.** They may arrive weeks later; monitor the inputs immediately.
- **Judging by the p-value alone with large samples.** Every trivial difference becomes "significant".
- **Retraining automatically on every alert.** The cause may be a data pipeline bug.
- **Monitoring only overall metrics.** A small group of users may collapse while the average looks fine.
- **Copied thresholds without tuning.** 0.2 is a rule of thumb; tune it on your data.

## Exercises

**1.** Two bins with training shares $[0.5, 0.5]$ and week shares $[0.5, 0.5]$. What is the PSI?

<details>
<summary>Solution</summary>

0: no change.

</details>

**2.** The PSI of the height column jumped from 0.02 to 3.5 in one day. What is the first thing you check?

<details>
<summary>Solution</summary>

The data pipeline: a change of units, data source, or a conversion bug; a jump this size in one day is rarely a real change in the world.

</details>

**3.** What is the difference between data drift and concept drift in terms of detection speed?

<details>
<summary>Solution</summary>

Data drift is detected from the inputs immediately, while concept drift needs the labels and so comes late.

</details>

## Summary

- The model degrades because the world changes: data drift and concept drift.
- PSI measures the change in the input distribution, from the inputs alone.
- We measured: PSI warned before the labels arrived, and the p-value became "significant" very early.
- Check the data pipeline before retraining.

## References

1. Gama et al. (2014), [A Survey on Concept Drift Adaptation](https://doi.org/10.1145/2523813)
2. Rabanser, Günnemann & Lipton (2019), [Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift](https://arxiv.org/abs/1810.11953)
3. Sculley et al. (2015), [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/05-monitoring-and-drift.md) · [Previous: Experiment tracking](../23-mlops/04-experiment-tracking.md) · [Next: CI for models](../23-mlops/06-ci-for-models.md)
<!-- /nav -->
