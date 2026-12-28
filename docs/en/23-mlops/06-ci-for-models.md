<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/06-ci-for-models.md) · [Previous: Monitoring and drift](../23-mlops/05-monitoring-and-drift.md) · [Next: Bias and fairness](../24-safety/01-bias-and-fairness.md)
<!-- /nav -->

# CI for models

## What you will learn

- Why models need automatic tests like any code, and what is different about them.
- A quality gate: comparison with the current model, a check of every data slice, and behaviour tests.
- How the gate stops a worse model from reaching users, even when its average looks good.

## The problem

Your colleague retrained the model on new data, and overall accuracy rose from 90% to 91%. So it was deployed. A week later, users in one region complained: the model now errs with them a lot. The average improved, but a small slice collapsed, and nobody checked it. In ordinary software, every change goes through automatic tests before merging (CI). Models need the same, but the test "does the output equal 4?" is not enough: the model is probabilistic, and the question is "is it good enough, for everyone?".

## An everyday example

A car inspection before licensing: it is not enough that the car drives. They check the brakes, lights, tyres and exhaust, each against a minimum. A car with an excellent engine and failed brakes fails. And if the new car is worse than the old one in braking, being faster does not make up for it.

## The idea in a picture

```mermaid
flowchart LR
    P["Pull request: new model"] --> G1{"Better than current?"}
    G1 -->|"no"| X["Reject"]
    G1 -->|"yes"| G2{"No slice regressed?"}
    G2 -->|"no"| X
    G2 -->|"yes"| G3{"Behaviour tests?"}
    G3 -->|"fail"| X
    G3 -->|"pass"| OK["Merge and deploy"]
```

## Explanation

**Comparing with the current model.** A fixed minimum (such as "accuracy above 85%") is not enough: a model at 86% passes, although the current one is at 92%. The stronger rule: the new model is merged only if it is not worse than the current one, on a fixed test set that does not change between comparisons. We allow a small margin, because measuring on a limited sample is noisy (lesson 07 in module 22).

**Slices.** We split the test set into important slices: by region, language, device type or class. And we check each slice alone. The average hides things: a slice with 5% of the data may collapse from 90% to 50% while the average improves. And small slices are often groups that are already marginalised, so their collapse is real harm (module 24).

**Behaviour tests.** Inspired by ordinary tests: "golden" examples any model must get right, such as very clear cases. An invariance test: a change that should not alter the answer, such as adding tiny noise, does not alter it. A directional test: increasing a feature should push the prediction in a known direction, and must not reverse it. These tests catch models that look good in the numbers but learned something wrong.

**What does not go into CI.** Do not train a large model on every pull request; it is slow and costly. Train in a separate job, save the model, and let CI check it. And do not measure speed in CI on shared, variable machines, because the numbers fluctuate. The test set is stored with its fingerprint (lesson 04), so we know all comparisons are on the same data.

## Work it out by hand

The test has 1,000 examples: 950 from region A and 50 from region B. The current model: 90% in A and 90% in B. The new one: 93% in A and 50% in B. The new model's overall accuracy: $(0.93 \times 950 + 0.50 \times 50) / 1000 = (883.5 + 25) / 1000 = 0.9085$. Higher than 90%! The average says "merge", and the slice check says "reject": region B fell by 40 points.

## Try it in code

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)

def make_data(n, share_b=0.05):
    region_b = rng.random(n) < share_b
    x = rng.normal(0, 1, (n, 3))
    x[:, 2] = region_b                                               # the region feature
    score = 2 * x[:, 0] - x[:, 1] + np.where(region_b, -1.5 * x[:, 0] + 2.5 * x[:, 1], 0)   # region B behaves differently
    return x, (score + rng.normal(0, 0.5, n) > 0).astype(int), region_b

features = lambda x: np.column_stack([x, x[:, :2] * x[:, 2:]])   # interaction features with the region
x_train, y_train, b_train = make_data(4000, share_b=0.2)
x_test, y_test, b_test = make_data(5000, share_b=0.02)                  # the test set is fixed for every comparison
current = LogisticRegression().fit(features(x_train), y_train)
candidate = LogisticRegression().fit(features(x_train[~b_train]), y_train[~b_train])   # retrained on data that lost region B

def gate(model, reference, margin=0.01):
    """the quality gate: every check must pass"""
    results = {}
    accuracy = lambda m, mask=slice(None): (m.predict(features(x_test[mask])) == y_test[mask]).mean()
    results["overall not worse than current"] = accuracy(model) >= accuracy(reference) - margin
    for name, mask in (("region A", ~b_test), ("region B", b_test)):
        results[f"{name} not worse than current"] = accuracy(model, mask) >= accuracy(reference, mask) - 3 * margin
    golden = np.array([[3, -3, 0], [-3, 3, 0]])
    results["golden examples right"] = list(model.predict(features(golden))) == [1, 0]
    noisy = x_test.copy()
    noisy[:, :2] += rng.normal(0, 0.01, (len(x_test), 2))
    results["tiny noise changes under 2% of answers"] = (model.predict(features(noisy)) != model.predict(features(x_test))).mean() < 0.02
    up = x_test[~b_test].copy()
    up[:, 0] += 1
    results["more of feature 0 never lowers the score in region A"] = bool(np.all(
        model.decision_function(features(up)) >= model.decision_function(features(x_test[~b_test])) - 1e-9))
    return results

for name, model in (("current", current), ("candidate", candidate)):
    overall = (model.predict(features(x_test)) == y_test).mean()
    a = (model.predict(features(x_test[~b_test])) == y_test[~b_test]).mean()
    b = (model.predict(features(x_test[b_test])) == y_test[b_test]).mean()
    print(f"{name:9}: overall {overall:.3f}, region A {a:.3f}, region B {b:.3f} ({b_test.sum()} examples)")

report = gate(candidate, current)
for check, passed in report.items():
    print(f"  {'PASS' if passed else 'FAIL'}  {check}")
print("candidate merged:", all(report.values()))
print("current model passes its own gate:", all(gate(current, current).values()))
```

```text
current  : overall 0.934, region A 0.935, region B 0.890 (91 examples)
candidate: overall 0.927, region A 0.935, region B 0.538 (91 examples)
  PASS  overall not worse than current
  PASS  region A not worse than current
  FAIL  region B not worse than current
  PASS  golden examples right
  PASS  tiny noise changes under 2% of answers
  PASS  more of feature 0 never lowers the score in region A
candidate merged: False
current model passes its own gate: True
```

The new candidate was trained on data that lost region B. Its overall accuracy is less than a point below the current model's, so the overall check passes. But the slice check reveals region B's collapse, and the gate rejects the merge. The behaviour tests (golden examples, invariance and direction) passed for the candidate, which is expected: it learned region A well, and the problem is in a slice it never saw. And the current model passes its own gate, which is a check of the gate itself: a gate the good model fails is a broken gate.

## Common mistakes

- **A fixed minimum instead of comparing with the current model.** A worse model passes because it is above the minimum.
- **Checking only the average.** A small slice collapses unnoticed.
- **A test set that changes between comparisons.** The difference may come from the data.
- **Training a large model inside CI.** Slow and costly; check a saved model.
- **An untested gate.** Make sure the good model passes and the bad one fails.

## Exercises

**1.** A test has 900 examples from A and 100 from B. A model is 95% accurate in A and 40% in B. What is the overall accuracy?

<details>
<summary>Solution</summary>

$(0.95 \times 900 + 0.40 \times 100) / 1000 = (855 + 40) / 1000 = 0.895$.

</details>

**2.** Propose an invariance test for a model that classifies the sentiment of texts.

<details>
<summary>Solution</summary>

Changing a person's name in the sentence ("Ahmed" to "Sara") should not change the predicted sentiment.

</details>

**3.** Why do we allow a small margin when comparing with the current model?

<details>
<summary>Solution</summary>

Because measuring on a limited sample is noisy; without a margin, an equal model may be rejected by luck.

</details>

## Summary

- The gate compares with the current model on a fixed test set.
- Check every slice alone; we measured: a close average and a collapsed slice.
- Behaviour tests: golden examples, invariance, and direction.
- Test the gate itself: the good passes, the bad fails.

## References

1. Breck et al. (2017), [The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)
2. Ribeiro et al. (2020), [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://arxiv.org/abs/2005.04118)
3. Sculley et al. (2015), [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/23-mlops/06-ci-for-models.md) · [Previous: Monitoring and drift](../23-mlops/05-monitoring-and-drift.md) · [Next: Bias and fairness](../24-safety/01-bias-and-fairness.md)
<!-- /nav -->
