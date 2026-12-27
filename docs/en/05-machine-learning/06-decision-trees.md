<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/06-decision-trees.md) · [Previous: KNN and Naive Bayes](../05-machine-learning/05-knn-and-naive-bayes.md) · [Next: Random forests and boosting](../05-machine-learning/07-random-forest-and-boosting.md)
<!-- /nav -->

# Decision trees

## What you will learn

- How a model learns yes-or-no questions from data alone.
- Measuring a question's quality with the Gini index, worked out by hand.
- Why a deep tree memorises, and how to prune it.

## The problem

A bank rejects a loan and the customer asks why. "Because the model said so" is not acceptable, and in some countries it may be against the law. We need a model whose decision we can read step by step, which handles features on any scale without standardizing, and captures relations a straight line cannot.

## An everyday example

The game of twenty questions: think of an animal and I ask. A good question splits the possibilities in half: "Does it live in water?" A bad one barely changes anything: "Is it a great white shark?" A decision tree plays this game with your data, choosing at each step the question that separates the classes better than any other.

## The idea in a picture

```mermaid
flowchart TD
    A{"Income above 8000?"} -->|"yes"| B{"Current debts?"}
    A -->|"no"| C["Reject"]
    B -->|"no"| D["Approve"]
    B -->|"yes"| E["Human review"]
```

## Explanation

**Building it.** We start with all the data in one node. We try every feature and every possible threshold, choose the question that gives the two purest groups, and repeat inside each group. We stop when a group is pure or a limit we set is reached.

**Purity by the Gini index** is the probability that two items drawn at random from the group (with replacement) belong to different classes:

$$G = 1 - \sum_k p_k^2$$

A group all of one class scores 0, and a half-and-half group scores 0.5. We rate a question by the average Gini of the two groups it produces, weighted by their sizes. The smaller, the better the question. Some trees use entropy instead, usually with similar results.

**Why is it greedy?** The tree picks the best question now without thinking ahead. Searching for the best possible tree is far too expensive, and the greedy solution is fast and usually good.

**The big problem: memorising.** Left to grow without limit, it makes a leaf for every example and reaches zero training error. The remedies:

| Setting | Meaning |
|---|---|
| `max_depth` | the largest number of consecutive questions |
| `min_samples_leaf` | the fewest examples allowed in a leaf |
| `ccp_alpha` | prunes branches not worth their complexity |

**Strengths:** it reads like rules, needs no standardizing, and captures interactions such as "high income helps, except with debts". **Weaknesses:** it is unstable, since changing a few examples may change the whole tree. Its boundaries are staircases, and it cannot predict a number outside the training range.

That instability becomes an advantage in the next lesson, when we combine hundreds of different trees.

## Work it out by hand

Ten students: 5 passed and 5 failed, so Gini before the question is 0.5. The question "studied more than 3 hours?" splits them:

- Yes: 4 passed and 1 failed. $G = 1 - (0.8^2 + 0.2^2) = 0.32$.
- No: 1 passed and 4 failed. $G = 0.32$.
- The weighted average is 0.32, an improvement of $0.5 - 0.32 = 0.18$.

## Try it in code

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text

def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    return 1 - ((counts / len(labels)) ** 2).sum()

def best_split(x, y):
    options = []
    for cut in np.unique(x)[:-1]:
        left, right = y[x <= cut], y[x > cut]
        options.append(((len(left) * gini(left) + len(right) * gini(right)) / len(y), cut))
    return min(options)

hours = np.array([1, 1, 2, 2, 3, 4, 4, 5, 6, 7])
passed = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
score, cut = best_split(hours, passed)
print(f"before={gini(passed):.2f} best cut: hours <= {cut} gini={score:.3f}")

data = load_breast_cancer()
for depth in (1, 3, 5, None):
    r = cross_validate(DecisionTreeClassifier(max_depth=depth, random_state=0), data.data, data.target, cv=10, return_train_score=True)
    print(f"depth={str(depth):4} train={r['train_score'].mean():.3f} validation={r['test_score'].mean():.3f}")

small = DecisionTreeClassifier(max_depth=2, random_state=0).fit(data.data, data.target)
print(export_text(small, feature_names=list(data.feature_names), class_names=list(data.target_names)))
```

```text
before=0.50 best cut: hours <= 2 gini=0.167
depth=1    train=0.924 validation=0.893
depth=3    train=0.970 validation=0.910
depth=5    train=0.992 validation=0.928
depth=None train=1.000 validation=0.917
|--- worst radius <= 16.80
|   |--- worst concave points <= 0.14
|   |   |--- class: benign
|   |--- worst concave points >  0.14
|   |   |--- class: malignant
|--- worst radius >  16.80
|   |--- worst texture <= 19.91
|   |   |--- class: benign
|   |--- worst texture >  19.91
|   |   |--- class: malignant
```

The search chose the cut at 2 rather than 3, because it gave purer groups. The unlimited tree reached 100% on training without improving on validation. Then look at the printed tree: a complete decision that a doctor can read and dispute.

## Common mistakes

- **Leaving the tree without a depth limit.**
- **Reading the order of questions as causes.** The first question is only the most separating one in this sample.
- **Building a whole explanation on one tree.** Change the seed or remove 5% of the data and see whether it stays the same.
- **Using it to predict a future trend.** It cannot go beyond the largest value it has seen.

## Exercises

**1.** Compute the Gini index of a group with 6 cats, 3 dogs and 1 bird.

<details>
<summary>Solution</summary>

$1 - (0.36 + 0.09 + 0.01) = 0.54$.

</details>

**2.** At most how many leaves does a tree of depth 5 have? What does that mean with 60 examples?

<details>
<summary>Solution</summary>

$2^5 = 32$ leaves, fewer than two examples each on average. Memorising is almost certain, so reduce the depth or raise `min_samples_leaf`.

</details>

**3.** Why does multiplying a column by 1,000 not change the tree's result?

<details>
<summary>Solution</summary>

Because a question compares with a threshold, and the order of the values has not changed. The threshold is multiplied by 1,000 too, and the groups stay the same.

</details>

## Summary

- A tree is a chain of questions chosen by searching for the purest split.
- Gini is zero for a pure group.
- An unlimited tree memorises, so restrict depth or leaf size.
- Its strength is readability, and its weakness is instability.

## References

1. scikit-learn, [Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
2. R2D3, [A visual introduction to machine learning](https://r2d3.us/visual-intro-to-machine-learning-part-1/)
3. James et al., [An Introduction to Statistical Learning](https://www.statlearning.com/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/06-decision-trees.md) · [Previous: KNN and Naive Bayes](../05-machine-learning/05-knn-and-naive-bayes.md) · [Next: Random forests and boosting](../05-machine-learning/07-random-forest-and-boosting.md)
<!-- /nav -->
