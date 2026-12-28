<!-- nav -->
[Contents](README.md) · [العربية](../../ar/24-safety/01-bias-and-fairness.md) · [Previous: CI for models](../23-mlops/06-ci-for-models.md) · [Next: Privacy](../24-safety/02-privacy.md)
<!-- /nav -->

# Bias and fairness

## What you will learn

- How a model learns bias from data that looks neutral, even after removing the sensitive feature.
- Three definitions of fairness: equal acceptance, equal opportunity and calibration, and why they cannot all hold together.
- Measuring gaps between groups, and trying one remedy honestly: what it gains and what it loses.

## The problem

A company builds a model that screens job applications, trained on the hiring decisions of the past ten years. They removed the gender column so the model would be "neutral". But the model started accepting men more. How, with the column removed? Because past decisions were biased, and other features (the club's name, hobbies, gaps in the CV) reveal gender indirectly. The model faithfully learned what is in the data, injustice included.

## An everyday example

A teacher grades exams knowing the students' names, and unintentionally gives higher marks to those they like. So they decide to hide the names. But they still recognise each student's handwriting. Hiding the name was not enough, because another piece of information carries the same name. This is how "proxy features" work in models.

## The idea in a picture

```mermaid
flowchart LR
    H["Biased past decisions"] --> D["Training data"]
    G["Group (removed)"] -.-> P["Proxy feature: correlated with group"]
    P --> D
    D --> M["Model"]
    M --> O["Gap between groups"]
```

## Explanation

**Where bias comes from.** From biased labels (unjust human decisions in the past). From under-representation (a group is scarce in the data, so the model learns it worse). And from proxy features (the postcode reveals race, the name reveals origin). Removing the sensitive feature does not solve the problem; it hides it, and stops you from measuring it. So we keep the group available for measurement, even if the model does not use it.

**Definitions of fairness.** "Equal acceptance" (demographic parity): the acceptance rate is equal across groups. "Equal opportunity": among those truly qualified, the acceptance rate is equal, i.e. the same true positive rate. "Calibration": when the model says 70%, the true probability is 70% in every group. All are reasonable. But mathematically: if the share of qualified people differs between the two groups, calibration and equal error rates cannot both hold, except with a perfect model. This is not a technical problem; it is a value choice that people must make and announce.

**The remedy.** Three places: before training (reweighting the data or collecting more data for the scarce group), during it (a fairness constraint in the loss function), and after it (a different threshold per group so true positive rates become equal). Every remedy has a price, often a small drop in overall accuracy. What matters is that the price is measured and announced, not hidden.

## Work it out by hand

Group A: 100 applicants, 60 of them qualified, and the model accepted 54 of those. Group B: 100 applicants, 60 of them qualified, and the model accepted 36 of those. The true positive rate: A = 54/60 = 0.90, and B = 36/60 = 0.60. The equal opportunity gap = 0.30: a qualified applicant from B has a 30-point lower chance, with the same qualifications.

## Try it in code

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 20000
group = rng.random(n) < 0.3                                          # group B: 30% of applicants
skill = rng.normal(0, 1, n)                                          # true skill: same distribution in both groups
qualified = skill + rng.normal(0, 0.5, n) > 0
proxy = group + rng.normal(0, 0.4, n)                                # a proxy feature revealing the group
test_score = skill + rng.normal(0, 0.7, n)
past_decision = (skill - 0.8 * group + rng.normal(0, 0.5, n)) > 0    # past decisions were unjust to group B

x = np.column_stack([test_score, proxy])                             # no group column: "neutral"
train, test = np.arange(n) < 14000, np.arange(n) >= 14000
model = LogisticRegression().fit(x[train], past_decision[train])
score = model.predict_proba(x[test])[:, 1]

def report(name, accept):
    g, q = group[test], qualified[test]
    rates = {label: (accept[mask].mean(), accept[mask & q].mean()) for label, mask in (("A", ~g), ("B", g))}
    accuracy = (accept == q).mean()
    print(f"{name:26} acceptance A {rates['A'][0]:.2f} B {rates['B'][0]:.2f} | qualified accepted A {rates['A'][1]:.2f} "
          f"B {rates['B'][1]:.2f} (gap {round(rates['A'][1] - rates['B'][1], 2) + 0.0:+.2f}) | accuracy vs truly qualified {accuracy:.3f}")
    return rates

print(f"truly qualified: A {qualified[~group].mean():.2f}, B {qualified[group].mean():.2f}")
print(f"proxy weight in the model: {model.coef_[0][1]:+.2f} (negative = penalises group B)")
report("one threshold 0.5", score > 0.5)

target = (score[~group[test] & qualified[test]] > 0.5).mean()        # the qualified acceptance rate in A
threshold_b = np.quantile(score[group[test] & qualified[test]], 1 - target)   # a B threshold giving the same rate
accept = np.where(group[test], score > threshold_b, score > 0.5)
report(f"threshold B = {threshold_b:.2f}", accept)
```

```text
truly qualified: A 0.50, B 0.49
proxy weight in the model: -1.00 (negative = penalises group B)
one threshold 0.5          acceptance A 0.45 B 0.27 | qualified accepted A 0.70 B 0.45 (gap +0.24) | accuracy vs truly qualified 0.729
threshold B = 0.28         acceptance A 0.45 B 0.46 | qualified accepted A 0.70 B 0.70 (gap +0.00) | accuracy vs truly qualified 0.745
```

True skill is distributed equally, so the share of qualified people is about the same in both groups. But the model, with no group column, gave the proxy feature a negative weight: it learned past injustice through it. The result: a qualified applicant from group B is accepted with a much lower chance. Then we tried a lower threshold for group B: the qualified got equal chances, and accuracy against true qualification rose too, because the model had been learning unjust labels in the first place. But beware: this remedy uses the group explicitly in the decision, which is legally forbidden in some countries and fields. There is no purely technical solution.

## Common mistakes

- **Removing the sensitive feature and considering the problem solved.** Proxy features carry it.
- **Not measuring performance per group.** The average hides the gap.
- **Choosing a fairness definition without announcing it.** Definitions conflict, and the choice is about values.
- **Trusting historical labels as truth.** They may carry past injustice.
- **A technical remedy without legal review.** Some remedies are legally forbidden.

## Exercises

**1.** A group has 80 qualified people, and the model accepted 60 of them. What is the true positive rate?

<details>
<summary>Solution</summary>

$60 / 80 = 0.75$.

</details>

**2.** Name a possible proxy feature in a loan model.

<details>
<summary>Solution</summary>

The postcode or neighbourhood, which may correlate with race or origin; also the name or preferred language.

</details>

**3.** Why do we keep the group column available although the model does not use it?

<details>
<summary>Solution</summary>

To measure the gaps between groups; without it we cannot know whether the model is biased.

</details>

## Summary

- Bias comes from labels, representation and proxy features.
- We measured: removing the group column did not stop the model from being unjust to it through a proxy feature.
- Fairness definitions conflict, and choosing between them is about values and must be announced.
- Every remedy has a price and legal limits; measure it and announce it.

## References

1. Hardt, Price & Srebro (2016), [Equality of Opportunity in Supervised Learning](https://arxiv.org/abs/1610.02413)
2. Kleinberg, Mullainathan & Raghavan (2016), [Inherent Trade-Offs in the Fair Determination of Risk Scores](https://arxiv.org/abs/1609.05807)
3. Barocas, Hardt & Narayanan (2023), [Fairness and Machine Learning: Limitations and Opportunities](https://fairmlbook.org/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/24-safety/01-bias-and-fairness.md) · [Previous: CI for models](../23-mlops/06-ci-for-models.md) · [Next: Privacy](../24-safety/02-privacy.md)
<!-- /nav -->
