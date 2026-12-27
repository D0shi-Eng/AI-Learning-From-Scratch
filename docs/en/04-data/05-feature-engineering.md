<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/05-feature-engineering.md) · [Previous: Splits and data leakage](../04-data/04-splits-and-leakage.md) · [Next: Labelling and label quality](../04-data/06-labeling.md)
<!-- /nav -->

# Feature engineering

## What you will learn

- Turning categories, dates and text into numbers a model understands.
- Bringing features to one scale, and when you need to.
- Seeing one good feature beat a more complex model.

## The problem

You have a date `2026-03-14`, a city "Jeddah", an area and a phone number. A model understands only numbers, and not every number is useful: a phone number is a number but not a quantity, and a full date never repeats, so nothing can be learned from it. Extract "is it a weekend?" from it, however, and you may explain half of the sales. Turning information into a form that is easy to learn from is **feature engineering**.

## An everyday example

You ask a doctor about someone's weight: 90 kilograms. Is it too much? They cannot say without the height. Give them the body mass index, weight divided by height squared, and they answer at once. You added no new information. You combined two facts into a form that fits the question. That is a good feature.

## The idea in a picture

```mermaid
flowchart LR
    D["Date"] --> D2["weekday, month, holiday"]
    C["City"] --> C2["0 and 1 columns"]
    N["Area and price"] --> N2["price per metre, one scale"]
    T["Text"] --> T2["word counts or a vector"]
    D2 --> M["Model"]
    C2 --> M
    N2 --> M
    T2 --> M
```

## Explanation

**Categories.** If you number the cities (Riyadh 1, Jeddah 2, Dammam 3), a linear model will think Dammam is three times Riyadh and that Jeddah lies between them. The solution is **one-hot encoding**: a column per city, with 1 for the right one and 0 elsewhere. Categories with a real order, such as "small, medium, large", can be numbered.

With thousands of categories, such as product numbers, one-hot encoding creates thousands of columns. Then you use an **embedding**: a short vector per category that the model learns, the same idea you saw with words.

**Scales.** The "age" column runs from 0 to 100, and "salary" is in tens of thousands. Earlier you saw **standardization**: subtract the mean and divide by the deviation. There is also **scaling** to the range 0 to 1. Who needs it?

| Model | Needs one scale? |
|---|---|
| Neural networks, gradient-based regression | yes, otherwise training is slow or diverges |
| KNN, SVM, K-Means | yes, because they measure distances |
| Trees and forests | no, because they compare each column with a threshold |

**Date and time.** Extract the weekday, month and hour. Be careful: 23:00 is close to 0:00, but the numbers are far apart. The solution is to represent the hour as a point on a circle, using sine and cosine together.

**Skewed numbers.** Salaries and view counts contain a few huge values. The logarithm $\log(1+x)$ compresses them, so the gap between one thousand and ten thousand becomes like the gap between ten thousand and a hundred thousand.

**Has deep learning made all this obsolete?** For images, sound and text, largely yes: the network learns its own features from raw data. For tables, which are most of the data in companies, good features are still among the main reasons for success.

## Try it in code

```python
import numpy as np
import pandas as pd

orders = pd.DataFrame({
    "when": pd.to_datetime(["2026-03-13 23:00", "2026-03-14 00:00", "2026-03-16 12:00"]),
    "city": ["Riyadh", "Jeddah", "Riyadh"],
})
features = pd.get_dummies(orders["city"], dtype=int)
features["weekday"] = orders["when"].dt.day_name()
angle = 2 * np.pi * orders["when"].dt.hour / 24
features["hour_sin"], features["hour_cos"] = np.sin(angle).round(2), np.cos(angle).round(2)
print(features.to_string())

spot = features[["hour_sin", "hour_cos"]].to_numpy()
print("23h to 0h:", round(float(np.linalg.norm(spot[0] - spot[1])), 2), " 0h to 12h:", round(float(np.linalg.norm(spot[1] - spot[2])), 2))
```

```text
   Jeddah  Riyadh   weekday  hour_sin  hour_cos
0       0       1    Friday     -0.26      0.97
1       1       0  Saturday      0.00      1.00
2       0       1    Monday      0.00     -1.00
23h to 0h: 0.26  0h to 12h: 2.0
```

The hour 23 is now close to 0. Next, the power of a single feature. We want to know whether a point is inside a circle. We give a simple linear model the two coordinates, then add one feature, $x^2 + y^2$:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)
points = rng.uniform(-1, 1, size=(600, 2))
inside = (points ** 2).sum(axis=1) < 0.6

raw = cross_val_score(LogisticRegression(), points, inside).mean()
better = np.column_stack([points, (points ** 2).sum(axis=1)])
smart = cross_val_score(LogisticRegression(), better, inside).mean()
print(f"always the majority={max(inside.mean(), 1 - inside.mean()):.2f} coordinates={raw:.2f} with radius={smart:.2f}")
```

```text
always the majority=0.52 coordinates=0.41 with radius=0.99
```

Without the feature the model did no better than guessing the majority, because a straight line cannot separate the inside of a circle from the outside. One suitable number turned a hard problem into an easy one.

## Common mistakes

- **Numbering categories that have no order** and feeding them to a linear model.
- **Computing the standardization from all data.** Learn it from training and apply it to the rest, inside a pipeline.
- **A feature that is unavailable at the time of use.** We repeat this warning because it is the best-known cause of failure.
- **Adding hundreds of features for no reason.** Every useless feature adds noise and a chance for a false pattern.

## Exercises

**1.** Suggest three features from a purchase date for predicting a shop's sales.

<details>
<summary>Solution</summary>

The weekday, the number of days until payday, and whether the day falls in a holiday season. Each has a real reason that links it to buying.

</details>

**2.** Why do we need both sine and cosine, and not just one?

<details>
<summary>Solution</summary>

Because sine has the same value at two different hours, such as 3 and 9. With both, each hour has its own point on the circle.

</details>

**3.** A "car type" column has 3,000 values, most seen once or twice. What do you do?

<details>
<summary>Solution</summary>

Merge the rare values into "other", or use a more general feature such as maker and year, or use an embedding if there is plenty of data.

</details>

## Summary

- A good feature puts information in a form that fits the question.
- Unordered categories need one-hot encoding or an embedding.
- Models based on distance or gradients need one scale.
- Networks learn features of images and text, while tables still need your knowledge.

## References

1. scikit-learn, [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)
2. Google, [Machine Learning Crash Course: Numerical data](https://developers.google.com/machine-learning/crash-course/numerical-data)
3. Grinsztajn et al. (2022), [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/05-feature-engineering.md) · [Previous: Splits and data leakage](../04-data/04-splits-and-leakage.md) · [Next: Labelling and label quality](../04-data/06-labeling.md)
<!-- /nav -->
