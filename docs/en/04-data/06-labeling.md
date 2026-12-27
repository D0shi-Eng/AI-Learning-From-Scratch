<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/06-labeling.md) · [Previous: Feature engineering](../04-data/05-feature-engineering.md) · [Next: Building a reproducible data pipeline](../04-data/07-pipelines.md)
<!-- /nav -->

# Labelling and label quality

## What you will learn

- Writing labelling instructions that two people understand the same way.
- Measuring agreement between labellers with Cohen's kappa.
- Knowing what wrong labels do to training and to testing.

## The problem

You asked two friends to sort 1,000 comments into "positive" and "negative". They disagreed on 200. Who is wrong? Perhaps nobody: "The place is lovely but the service is slow" could be either. If people do not agree on the answer, the model cannot learn it, and you will not even know what "85% accuracy" means.

## An everyday example

Two referees in a match. If the rule says "rough play is forbidden", they will disagree often. If it says "it is a foul when a player touches the opponent's foot before the ball", they will agree in most cases. The referees did not change. The clarity of the rule did. Label quality starts with the instructions and not with the people.

## The idea in a picture

```mermaid
flowchart TD
    G["Write instructions with hard examples"] --> P["Two people label 100 examples separately"]
    P --> K{"Is agreement good?"}
    K -->|"no"| D["Discuss differences, revise instructions"]
    D --> G
    K -->|"yes"| A["Label the rest with spot checks"]
```

## Explanation

**Good instructions** contain four things: a one-sentence definition of each class, two clear examples of each, **borderline** examples with the decision and its reason, and what a labeller should do when unsure. An "unclear" option is better than forcing a guess.

**Measuring agreement.** The share of agreement alone misleads. If 90% of comments are positive, two people who always answer "positive" agree every time without reading anything. **Cohen's kappa** subtracts the agreement expected by chance:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

$p_o$ is the observed agreement and $p_e$ the agreement expected by chance. A value of 1 is perfect, and 0 is no better than chance. Many people treat above 0.8 as strong and 0.6 to 0.8 as acceptable. These are common conventions, not laws.

**What wrong labels do.** In **training**, models tolerate some random error, because the correct majority outweighs it. **Systematic** error they learn faithfully, such as a labeller who marks every comment with an exclamation mark as angry. In **testing** errors are worse: if 5% of the test answers are wrong, you cannot tell a 95% model from a 97% one. So spend your effort on cleaning the test set first. Researchers found errors in famous test sets, estimated at 3.3% or more on average [2].

**How do you save effort?** There are three common ways. **Active learning**: train on a little, then request labels only for examples the model is unsure about. **Labelling with a language model**, then having people review a random sample. **Simple rules** that label the easy cases and leave the hard ones to people. In every case, keep the test set labelled and reviewed by humans.

**The people behind the data.** Many people work in labelling, and some review harmful content for low pay. Treat them fairly, give them enough time, and state in the data card how the labels were made.

## Try it in code

```python
import numpy as np
from sklearn.metrics import cohen_kappa_score

rng = np.random.default_rng(0)
truth = rng.random(1000) < 0.9                       # 90% positive
lazy_a, lazy_b = np.ones(1000, bool), rng.random(1000) < 0.98
careful_a = truth ^ (rng.random(1000) < 0.03)        # wrong 3% of the time
careful_b = truth ^ (rng.random(1000) < 0.03)

for name, a, b in [("lazy", lazy_a, lazy_b), ("careful", careful_a, careful_b)]:
    print(f"{name:8} agreement={(a == b).mean():.2f} kappa={cohen_kappa_score(a, b):.2f}")
```

```text
lazy     agreement=0.98 kappa=0.00
careful  agreement=0.95 kappa=0.75
```

The lazy pair agreed more than the careful pair, and kappa exposed them at once. Now we compare random and systematic errors in training, at the same rate:

```python
from sklearn.linear_model import LogisticRegression

X = rng.normal(size=(6000, 5))
y = X[:, 0] + X[:, 1] > 0
train, test = slice(0, 4000), slice(4000, None)

random_flip = y ^ (rng.random(6000) < 0.15)
one_sided = y & ~((X[:, 2] > 0) & (rng.random(6000) < 0.60))     # wrong only for one kind of case
for name, labels in [("clean", y), ("random", random_flip), ("systematic", one_sided)]:
    model = LogisticRegression().fit(X[train], labels[train])
    print(f"{name:10} wrong labels={(labels != y)[train].mean():.2f} accuracy={model.score(X[test], y[test]):.3f}")
```

```text
clean      wrong labels=0.00 accuracy=0.999
random     wrong labels=0.15 accuracy=0.992
systematic wrong labels=0.16 accuracy=0.782
```

The share of wrong labels is similar and the harm is completely different. Random error almost vanished, while systematic error became part of the model.

## Common mistakes

- **Settling for the share of agreement** when classes are unbalanced.
- **Labelling everything before trying 100 examples.** You will discover unclear instructions too late.
- **Letting the second labeller see the first one's answer.** They will lean towards agreeing.
- **Deleting examples people disagreed on.** They are the hard cases the model will meet in reality.

## Exercises

**1.** Two labellers agree on 80 of 100 examples. Each says "yes" half of the time. Compute kappa.

<details>
<summary>Solution</summary>

$p_e = 0.5\times0.5 + 0.5\times0.5 = 0.5$, so $\kappa = (0.8-0.5)/(1-0.5) = 0.6$.

</details>

**2.** Write a clear definition of "complaint" for customer messages, with a borderline example.

<details>
<summary>Solution</summary>

For example: "A message in which the customer states a problem they experienced with the product or service." Borderline: "When will my order arrive?" is a question and not a complaint, unless they say the date has passed.

</details>

**3.** Your model has 96% accuracy and about 4% of the test labels are wrong. What do you do before trying to improve it?

<details>
<summary>Solution</summary>

Review the examples the model got "wrong", since in many the model may be right and the label wrong. Correct the test and measure again. Also review a sample of what it got "right", so you do not favour the model.

</details>

## Summary

- Quality starts with clear instructions and borderline examples.
- Use kappa and not the share of agreement alone.
- Systematic error is far more dangerous than random error.
- Clean the test set before anything else.

## References

1. scikit-learn, [Cohen's kappa](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html)
2. Northcutt et al. (2021), [Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks](https://arxiv.org/abs/2103.14749)
3. Settles (2009), [Active Learning Literature Survey](https://burrsettles.com/pub/settles.activelearning.pdf)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/06-labeling.md) · [Previous: Feature engineering](../04-data/05-feature-engineering.md) · [Next: Building a reproducible data pipeline](../04-data/07-pipelines.md)
<!-- /nav -->
