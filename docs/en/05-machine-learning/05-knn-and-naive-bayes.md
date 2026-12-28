<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/05-knn-and-naive-bayes.md) · [Previous: Overfitting and regularisation](../05-machine-learning/04-overfitting.md) · [Next: Decision trees](../05-machine-learning/06-decision-trees.md)
<!-- /nav -->

# KNN and Naive Bayes

## What you will learn

- Two completely different models: one remembers everything, and one only counts.
- Writing each in under ten lines or so.
- When a simple model beats a complex one.

## The problem

Not every project needs a neural network. Sometimes you have only 200 examples, or want a first result within an hour, or need a respectable baseline for comparison. These two models train in fractions of a second, are easy to explain to anyone, and often come close to much more complex models.

## An everyday example

You moved to a new district and want to know a fair rent for your flat. You ask five neighbours whose flats resemble yours and take the average. That is **KNN**: tell me who your neighbours are and I will tell you who you are. A detective gathering clues says "wet coat, umbrella, muddy shoes", and each clue raises the probability of rain. That is **Naive Bayes**: it adds up evidence piece by piece.

## The idea in a picture

```mermaid
flowchart TB
    N["New example"] --> K["KNN"]
    N --> B["Naive Bayes"]
    K --> K1["Measure distance to all examples"]
    K1 --> K2["The nearest k vote"]
    B --> B1["Probability of each clue per class"]
    B1 --> B2["Add logarithms, pick the largest"]
```

## Explanation

**KNN (k nearest neighbours).** There is no training: we simply store the data. To predict, we measure the distance from the new example to every stored one, take the nearest $k$, and let them vote. For numbers we average instead of voting.

Choosing $k$ is the same overfitting balance from the last lesson. With $k=1$ the model is swayed by every mislabelled example. With $k$ equal to the whole dataset it always answers with the majority. Choose it on validation data, and an odd number avoids ties between two classes.

It has three weaknesses. Prediction is slow with large data. It needs standardizing, because distance depends on units. And it suffers from the **curse of dimensionality**: with hundreds of features, all points become almost equally far away, and the word "nearest" loses its meaning.

The same idea lives today in semantic search and RAG systems: we look for the nearest vectors, with clever indexes that avoid measuring every distance.

**Naive Bayes.** It uses Bayes' rule: the probability of a class given these words is proportional to the class's probability times the probability of each word within it:

$$P(\text{class} \mid w_1, \dots, w_n) \propto P(\text{class}) \prod_i P(w_i \mid \text{class})$$

The word **naive** comes from assuming that words are independent, which is plainly false: "good" brings "morning". Yet the model classifies well, because it only needs the right class to score highest, not accurate probabilities. So do not trust the confidence numbers it gives.

We need two tricks you saw in the mathematics module. We add **logarithms** instead of multiplying probabilities. And we add 1 to every count (**smoothing**), so that one unseen word does not cancel all the other evidence.

## Try it in code

```python
import numpy as np
from collections import Counter
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def knn_predict(X_train, y_train, X, k):
    distance = ((X[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
    return np.array([Counter(row.tolist()).most_common(1)[0][0] for row in y_train[nearest]])

X, y = load_digits(return_X_y=True)                         # 8×8 images of digits
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=400, random_state=0, stratify=y)
for k in (1, 5, 101, 1001):
    print(f"k={k:4} accuracy={(knn_predict(X_train, y_train, X_test, k) == y_test).mean():.3f}")
```

```text
k=   1 accuracy=0.983
k=   5 accuracy=0.980
k= 101 accuracy=0.915
k=1001 accuracy=0.520
```

Without any training the model recognised most handwritten digits. Now a message classifier that counts:

```python
import math

messages = [
    ("win a free prize now", "spam"), ("free money click now", "spam"), ("claim your free prize", "spam"),
    ("meeting moved to monday", "ok"), ("lunch on monday", "ok"), ("please send the report now", "ok"),
    ("your report looks good", "ok"),
]
words = {c: Counter(w for text, label in messages if label == c for w in text.split()) for c in ("spam", "ok")}
vocabulary = set().union(*words.values())

def score(text, c):
    total = math.log(sum(label == c for _, label in messages) / len(messages))
    size = sum(words[c].values()) + len(vocabulary)
    return total + sum(math.log((words[c][w] + 1) / size) for w in text.split() if w in vocabulary)

for text in ("free prize", "send the monday report", "free lunch on monday", "hello"):
    s = {c: score(text, c) for c in words}
    print(f"{text:24} -> {max(s, key=s.get):5}", {c: round(v, 1) for c, v in s.items()})
```

```text
free prize               -> spam  {'spam': -5.4, 'ok': -7.8}
send the monday report   -> ok    {'spam': -15.0, 'ok': -11.4}
free lunch on monday     -> ok    {'spam': -13.6, 'ok': -12.5}
hello                    -> ok    {'spam': -0.8, 'ok': -0.6}
```

The third message contains `free` and was still classified as fine, because the other evidence is stronger. The last contains no known word, so the model chose the more common class.

## Common mistakes

- **Using KNN without standardizing** features in different units.
- **Forgetting smoothing.** One new word makes the probability zero.
- **Trusting Naive Bayes probabilities.** They lean towards the extremes of 0 and 1.
- **Looking down on simple models.** Always start with them, since they may be enough.

## Exercises

**1.** The five nearest neighbours of an example are, in order: cat, dog, cat, cat, dog. What is the prediction with k=1 and k=5?

<details>
<summary>Solution</summary>

Cat in both cases: the nearest is a cat, and 3 of the 5 are cats.

</details>

**2.** How many distances does KNN compute to classify 1,000 new examples against a million stored ones, and why does it matter?

<details>
<summary>Solution</summary>

A billion distances. A model that "needs no training" pays the price at every use, which is why approximate indexes such as HNSW exist.

</details>

**3.** Remove the `+ 1` from the code and try `free lunch on monday`. What happens?

<details>
<summary>Solution</summary>

You get a `ValueError`, because `log(0)` is undefined: `lunch` never appeared in spam, and `free` never appeared in fine messages. Both classes become impossible.

</details>

## Summary

- KNN stores the data and lets the nearest vote.
- Choosing k balances overfitting against oversimplifying.
- Naive Bayes adds the logarithms of the evidence, assuming independence.
- Both make excellent, fast baselines.

## References

1. scikit-learn, [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
2. scikit-learn, [Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)
3. Malkov, Yashunin (2016), [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/05-knn-and-naive-bayes.md) · [Previous: Overfitting and regularisation](../05-machine-learning/04-overfitting.md) · [Next: Decision trees](../05-machine-learning/06-decision-trees.md)
<!-- /nav -->
