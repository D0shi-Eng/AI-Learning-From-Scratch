<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/03-metrics.md) · [Previous: Logistic regression and classification](../05-machine-learning/02-logistic-regression.md) · [Next: Overfitting and regularisation](../05-machine-learning/04-overfitting.md)
<!-- /nav -->

# Metrics: beyond accuracy

## What you will learn

- Why accuracy fools you, and what to use instead.
- The confusion matrix, precision, recall and F1.
- Choosing a metric by the cost of mistakes and not by habit.

## The problem

A team built a fraud detector with 99.9% accuracy and celebrated. Then they found that it answers "genuine" to every transaction and has never caught a fraudster. The reason: only one transaction in a thousand is fraud. The accuracy is arithmetically right and useless. The wrong metric makes you improve the wrong thing.

## An everyday example

A fisher casts a net. The first question: how much of the fish in the lake did they catch? That is **recall**. The second: how much of what is in the net is really fish, and how much is old boots? That is **precision**. A huge net catches all the fish and all the rubbish: high recall, low precision. A careful rod catches one certain fish: the opposite.

## The idea in a picture

```mermaid
flowchart LR
    A["All cases"] --> P["Truly positive"]
    A --> N["Truly negative"]
    P --> TP["Said yes: hit TP"]
    P --> FN["Said no: miss FN"]
    N --> FP["Said yes: false alarm FP"]
    N --> TN["Said no: correct rejection TN"]
```

## Explanation

**The confusion matrix** counts the four cases in the picture. Every classification metric is computed from it, so always start there before any summary number.

| Metric | Formula | Question it answers |
|---|---|---|
| Accuracy | $\frac{TP+TN}{\text{all}}$ | how often is it right overall? |
| Precision | $\frac{TP}{TP+FP}$ | if it says yes, can I believe it? |
| Recall | $\frac{TP}{TP+FN}$ | how many of the real cases did it find? |
| F1 | $\frac{2 \cdot P \cdot R}{P + R}$ | are both good at once? |

Take care with everyday language: "accuracy" and "precision" sound alike, but they answer different questions.

**Why the harmonic mean in F1?** Because it leans towards the smaller value. A model with precision 1.0 and recall 0.02 has an ordinary average of 0.51, which looks acceptable. Its F1 is 0.04, which is the honest description.

**The trade-off.** Raising the threshold makes the model more cautious, so precision usually rises and recall falls. The **precision-recall** curve shows every possible threshold, and the area under it (average precision) summarises the ranking in one number. **ROC-AUC** is the probability that the model scores a random positive case above a random negative one. With rare events it can look far too good, and the first curve is more honest there.

**More than two classes.** Compute the metric for each class separately. The simple average (macro) gives every class equal weight, exposing weakness in rare ones. The weighted average follows the large classes and may hide it.

**Continuous numbers.** Use mean absolute error if you want a number that is easy to explain, and root mean squared error (RMSE) if large errors are much worse than small ones.

## Work it out by hand

1,000 patients, of whom 50 are ill. The model found 40 of them and wrongly flagged 20 healthy people:

- TP = 40, FN = 10, FP = 20, TN = 930.
- Accuracy: $970/1000 = 0.97$. A model that always says "healthy" has 0.95!
- Precision: $40/60 \approx 0.67$. Recall: $40/50 = 0.80$.
- F1: $2 \times 0.667 \times 0.8 / 1.467 \approx 0.73$.

## Try it in code

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

def scores(truth, said):
    tp = int((said & truth).sum()); fp = int((said & ~truth).sum()); fn = int((~said & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1

hand = np.repeat([True, True, False, False], [40, 10, 20, 930])
print("by hand:", [round(v, 3) for v in scores(hand, np.repeat([True, False, True, False], [40, 10, 20, 930]))])

X, y = make_classification(20_000, 10, n_informative=4, weights=[0.98], class_sep=2.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y == 1, test_size=0.5, stratify=y, random_state=0)
p = LogisticRegression().fit(X_train, y_train).predict_proba(X_test)[:, 1]

for name, said in [("always no", np.zeros(len(p), bool)), ("cut 0.5", p > 0.5), ("cut 0.1", p > 0.1)]:
    precision, recall, f1 = scores(y_test, said)
    assert abs(f1 - f1_score(y_test, said)) < 1e-9
    print(f"{name:10} accuracy={(said == y_test).mean():.3f} precision={precision:.2f} recall={recall:.2f} f1={f1:.2f}")
print(f"ROC-AUC={roc_auc_score(y_test, p):.2f} average precision={average_precision_score(y_test, p):.2f}")
```

```text
by hand: [0.667, 0.8, 0.727]
always no  accuracy=0.976 precision=0.00 recall=0.00 f1=0.00
cut 0.5    accuracy=0.983 precision=0.97 recall=0.32 f1=0.48
cut 0.1    accuracy=0.972 precision=0.42 recall=0.49 f1=0.45
ROC-AUC=0.78 average precision=0.49
```

The model that always says "no" has high accuracy and an F1 of zero. Lowering the threshold from 0.5 to 0.1 reduced accuracy a little but found more cases, at the price of a sharp drop in precision. Notice the gap between ROC-AUC and average precision for the same model: the first is optimistic because negative cases are so many.

## Common mistakes

- **Reporting accuracy alone** with unbalanced classes.
- **Comparing the F1 of two models at untuned thresholds.** Tune each model's threshold on validation first.
- **Choosing the metric after seeing results.** Fix it before the experiment, or you will pick whatever makes you look good.
- **Forgetting that precision depends on how rare the event is.** The same model gives a lower value when cases become rarer.

## Exercises

**1.** Which metric matters more: for detecting leaks in a gas station? For recommending a video?

<details>
<summary>Solution</summary>

For gas, recall, because missing a leak is a disaster. For video, precision among the first suggestions, because the user sees only five and is not hurt by what was not shown.

</details>

**2.** Compute the F1 of a model with precision 0.9 and recall 0.3.

<details>
<summary>Solution</summary>

$2 \times 0.27 / 1.2 = 0.45$. It is closer to the smaller value than the ordinary average of 0.6.

</details>

**3.** The hand-worked example moves to a town with only 5 ill people per 1,000. With the same detection and false alarm rates, what does precision become?

<details>
<summary>Solution</summary>

Hits are $5 \times 0.8 = 4$. The false alarm rate is $20/950 \approx 0.021$, giving $995 \times 0.021 \approx 21$ alarms. The result is $4/25 = 0.16$. The model did not change, the world did.

</details>

## Summary

- Start with the confusion matrix and compare with a naive model.
- Precision asks whether "yes" can be trusted, and recall asks how much was found.
- F1 exposes weakness in either.
- Choose the metric by the cost of mistakes, before the experiment.

## References

1. scikit-learn, [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
2. Google, [Machine Learning Crash Course: Classification](https://developers.google.com/machine-learning/crash-course/classification)
3. Saito, Rehmsmeier (2015), [The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets](https://doi.org/10.1371/journal.pone.0118432)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/03-metrics.md) · [Previous: Logistic regression and classification](../05-machine-learning/02-logistic-regression.md) · [Next: Overfitting and regularisation](../05-machine-learning/04-overfitting.md)
<!-- /nav -->
