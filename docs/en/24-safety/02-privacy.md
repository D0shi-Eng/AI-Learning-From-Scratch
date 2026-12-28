<!-- nav -->
[Contents](README.md) · [العربية](../../ar/24-safety/02-privacy.md) · [Previous: Bias and fairness](../24-safety/01-bias-and-fairness.md) · [Next: Prompt injection](../24-safety/03-prompt-injection.md)
<!-- /nav -->

# Privacy

## What you will learn

- Why removing names does not make data anonymous: re-identification through quasi-identifiers.
- The membership inference attack: how the model itself reveals who was in its training data.
- Differential privacy: calculated noise that protects every individual, and its price in accuracy.

## The problem

A hospital wants to share patient data with researchers to train a diagnosis model. They removed the names and ID numbers. But the postcode, date of birth and gender remained. Can anyone figure out who a patient is? And even if they share not the data but only the trained model: can anyone, by querying the model, learn that their neighbour was one of the patients?

## An everyday example

In a small village, you say: "a woman in her forties, living in the north quarter, with three children". You mentioned no name, but the whole village knows who you mean. Each piece of information alone is general, but together they identify one person. "Anonymous" data is like this: the more columns, the more every row becomes unique.

## The idea in a picture

```mermaid
flowchart LR
    D["Private data"] --> T["Training"]
    T --> M["Model"]
    M --> Q{"The attacker asks: how confident are you on this record?"}
    Q -->|"very high confidence"| IN["probably was in training"]
    Q -->|"ordinary confidence"| OUT["probably was not"]
```

## Explanation

**Re-identification.** "Quasi-identifiers" are columns that are not a name but identify a person when combined: the postcode, date of birth and gender. A famous study found these three alone uniquely identify about 87% of the US population. And whoever holds another record with names alongside these columns (such as a voter register) links the two tables. The first protection: reducing precision (the year instead of the full date, the region instead of the postcode) until each person shares their attributes with many others.

**Membership inference.** A model that memorises its training data (overfitting, module 04) is very confident on training examples, and less confident on new ones. The attacker exploits this gap: they give the model a person's record, and if the confidence is very high, they infer the person was in training. If training was on cancer patients, they have revealed that the person is ill. An attack with no access to the data itself.

**Differential privacy.** A mathematical promise: the analysis result barely changes whether your record is in the data or not, so nobody can learn anything about you specifically. We achieve it by adding calculated noise. Example: to publish a count of patients, we add Laplace noise with scale $1/\varepsilon$. One record changes the count by only one, and the noise hides that one. And $\varepsilon$ is the privacy budget: smaller means more noise, stronger protection and less accuracy. In model training, the DP-SGD method bounds each example's influence by clipping its gradient, then adds noise.

## Work it out by hand

We want to publish the number of patients (1,000) with $\varepsilon = 1$. Laplace noise with scale $1/1 = 1$: its mean absolute size is 1, so the published count is about $1000 \pm 1$, a 0.1% error. With $\varepsilon = 0.01$: the scale is 100, and the count is about $1000 \pm 100$, a 10% error. And the true count of a small group (5 patients) with $\varepsilon = 0.1$: noise about 10, bigger than the count itself. Differential privacy protects individuals well, and makes statistics about very small groups hard.

## Try it in code

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier

rng = np.random.default_rng(0)
people = 50000
postcode = rng.integers(0, 200, people)
birth_year = rng.integers(1940, 2006, people)
birth_day = rng.integers(0, 365, people)
gender = rng.integers(0, 2, people)

def unique_share(*columns):
    _, inverse, counts = np.unique(np.column_stack(columns), axis=0, return_inverse=True, return_counts=True)
    return (counts[inverse] == 1).mean()                             # the share nobody else shares these attributes with

print(f"unique by postcode + full birth date + gender: {unique_share(postcode, birth_year, birth_day, gender):.0%}")
print(f"unique by postcode + birth year + gender:      {unique_share(postcode, birth_year, gender):.0%}")
print(f"unique by region (postcode // 20) + decade:    {unique_share(postcode // 20, birth_year // 10, gender):.0%}")

x = rng.normal(0, 1, (4000, 10))
y = (x[:, 0] + x[:, 1] + rng.normal(0, 1.5, 4000) > 0).astype(int)
members, outsiders = np.arange(2000), np.arange(2000, 4000)          # half in training, half never seen
for name, model in (("memorising forest", RandomForestClassifier(n_estimators=50, min_samples_leaf=1, random_state=0)),
                    ("regularised forest", RandomForestClassifier(n_estimators=50, min_samples_leaf=40, random_state=0))):
    model.fit(x[members], y[members])
    confidence = model.predict_proba(x)[np.arange(4000), y]           # the model's confidence in the true label
    threshold = np.median(confidence)
    guess_member = confidence > threshold                            # the attacker: high confidence means "was in training"
    attack = (guess_member[members].mean() + (1 - guess_member[outsiders].mean())) / 2
    print(f"{name:19} train {model.score(x[members], y[members]):.2f}, test {model.score(x[outsiders], y[outsiders]):.2f}, "
          f"membership attack accuracy {attack:.2f} (0.50 = guessing)")

true_counts = {"all patients": 1000, "rare disease": 5}
for epsilon in (1.0, 0.1, 0.01):
    noise = rng.laplace(0, 1 / epsilon, (10000, 2))                  # Laplace noise with scale 1/ε
    errors = [np.abs(noise[:, i]).mean() / count for i, count in enumerate(true_counts.values())]
    print(f"epsilon {epsilon:<4}: mean relative error, all patients {errors[0]:.1%}, rare disease {errors[1]:.0%}")
```

```text
unique by postcode + full birth date + gender: 100%
unique by postcode + birth year + gender:      15%
unique by region (postcode // 20) + decade:    0%
memorising forest   train 1.00, test 0.72, membership attack accuracy 0.74 (0.50 = guessing)
regularised forest  train 0.78, test 0.74, membership attack accuracy 0.52 (0.50 = guessing)
epsilon 1.0 : mean relative error, all patients 0.1%, rare disease 20%
epsilon 0.1 : mean relative error, all patients 1.0%, rare disease 202%
epsilon 0.01: mean relative error, all patients 9.8%, rare disease 1983%
```

The postcode with the full date of birth and gender identifies the overwhelming majority of the 50,000 people in our synthetic data, with no name present. Reducing precision to the birth year cut the share a lot, and the region with the decade brought it near zero. In the attack: the forest that memorises its training data (perfect training accuracy) revealed membership clearly above guessing, while the regularised one came close to 0.50: the gap between training and test is what the attacker exploits. And in differential privacy: the error on the large count is small even with strong protection, while the rare disease drowns in noise.

## Common mistakes

- **Treating name removal as de-identification.** Quasi-identifiers are enough.
- **Sharing a model without thinking about its training data.** The model itself reveals membership.
- **Overfitting.** It raises training accuracy and makes the attack easier.
- **Random noise without calculation.** Differential privacy sets the noise from ε and the query's sensitivity.
- **Spending the privacy budget without limit.** Every query spends some; repeated queries reveal the truth.

## Exercises

**1.** What is the Laplace noise scale for a count with $\varepsilon = 0.5$?

<details>
<summary>Solution</summary>

$1 / 0.5 = 2$.

</details>

**2.** A membership attack has 0.50 accuracy on a model. What does it mean?

<details>
<summary>Solution</summary>

No better than guessing: the model's confidence does not separate training examples from new ones.

</details>

**3.** How do you reduce re-identification risk before sharing a table?

<details>
<summary>Solution</summary>

Reduce the precision of quasi-identifiers (year instead of date, region instead of code), drop what is not needed, and make sure each combination of attributes is shared by many.

</details>

## Summary

- Removing names is not enough; we measured: quasi-identifiers identify the majority.
- A model that memorises its data reveals who was in it.
- Differential privacy: noise calculated from ε, protecting individuals and making small statistics hard.
- Regularisation reduces overfitting and weakens the attack.

## References

1. Sweeney (2000), [Simple Demographics Often Identify People Uniquely](https://dataprivacylab.org/projects/identifiability/paper1.pdf)
2. Shokri et al. (2016), [Membership Inference Attacks against Machine Learning Models](https://arxiv.org/abs/1610.05820)
3. Abadi et al. (2016), [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133)
4. Dwork & Roth (2014), [The Algorithmic Foundations of Differential Privacy](https://doi.org/10.1561/0400000042)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/24-safety/02-privacy.md) · [Previous: Bias and fairness](../24-safety/01-bias-and-fairness.md) · [Next: Prompt injection](../24-safety/03-prompt-injection.md)
<!-- /nav -->
