<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/01-where-data-comes-from.md) · [Previous: Entropy, cross-entropy and KL](../03-mathematics/11-entropy-and-kl.md) · [Next: Data licences and privacy](../04-data/02-licenses-and-privacy.md)
<!-- /nav -->

# Where does data come from?

## What you will learn

- The five sources of data and what sets each apart.
- How bias enters through collection, before training even begins.
- Writing a data card that describes honestly what you have.

## The problem

Beginners ask "which model should I use?" The first question should be "where do I get the data, and does it resemble the reality in which the model will work?" An excellent model on the wrong data makes excellent mistakes. You may collect a million examples and then discover that they all come from one city, or only from summer.

## An everyday example

You want to know what people think of a restaurant, so you ask those sitting in it at lunchtime. You will mostly hear praise, because those who disliked the food did not come back. Nobody lied and your arithmetic was right, yet the result misleads: the way you chose people removed the negative opinions before you began. This is called **survivorship bias**.

## The idea in a picture

```mermaid
flowchart TB
    W["Reality"] -->|"who was not asked?"| C["Collection"]
    C -->|"what was dropped?"| F["Cleaning"]
    F -->|"who chose the labels?"| L["Labelling"]
    L --> D["Dataset"]
    D --> M["Model"]
```

## Explanation

**The five sources:**

| Source | Strength | Risk |
|---|---|---|
| Ready public datasets | fast, and allow comparison | may not resemble your problem |
| Your own records | match reality exactly | need permission and protection |
| Web collection | large scale | licences, privacy, uneven quality |
| Sensors | objective and continuous | faults and noise |
| Synthetic data | cheap, covers rare cases | repeats its generator's mistakes |

**Places to start.** The scikit-learn library includes small sets that need no download. Hugging Face, Kaggle and UCI host tens of thousands of datasets. Many governments publish open data about cities and the economy. Read a dataset's page before you download it: who collected it, when, and under which licence?

**Bias is not only an ethical word. It is a measurement error.** It means your data differs from reality in a systematic way. More data does not cure it: a million answers from the same restaurant are worse than a hundred random ones from the city, because they make you more confident in a wrong number.

**Reality changes (drift).** Last year's data describes last year. Prices move, new words appear, and fraudsters invent new tricks. Record when each set was collected and expect to renew it.

**A datasheet.** Before training, write half a page answering five questions: why was it collected, from where and when, who is missing from it, how was it labelled, and what must it not be used for? If you cannot answer one of them, you have found the first risk in your project.

## Try it in code

We create a city of 100 thousand people whose truth we know, then collect from it in two ways and compare:

```python
import numpy as np

rng = np.random.default_rng(0)
likes_food = rng.random(100_000) < 0.40                       # the truth: 40% like the restaurant
visits_again = rng.random(100_000) < np.where(likes_food, 0.50, 0.05)
print(f"truth: {likes_food.mean():.3f}")

diners = likes_food[visits_again]
for n in (100, 1000, 10_000):
    biased = rng.choice(diners, n).mean()
    fair = rng.choice(likes_food, n).mean()
    print(f"n={n:6} asked inside={biased:.3f} random people={fair:.3f}")
```

```text
truth: 0.399
n=   100 asked inside=0.860 random people=0.380
n=  1000 asked inside=0.887 random people=0.389
n= 10000 asked inside=0.874 random people=0.402
```

As the random sample grows it approaches the truth, while the biased one settles confidently on a wrong number. Now we open a real dataset and write its first card:

```python
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer(as_frame=True)
table = data.frame
print("rows, columns:", table.shape)
print("missing:", int(table.isna().sum().sum()), "duplicates:", int(table.duplicated().sum()))
print("classes:", {str(data.target_names[k]): int(v) for k, v in table["target"].value_counts().items()})
print("age or country recorded:", any(w in c for c in table.columns for w in ("age", "country")))
```

```text
rows, columns: (569, 31)
missing: 0 duplicates: 0
classes: {'benign': 357, 'malignant': 212}
age or country recorded: False
```

The data is clean, but the last line reveals what it does not say: we know neither the patients' ages nor their countries. We therefore cannot check that a model works equally well for every group. This gap belongs in the card and must not be hidden.

## Common mistakes

- **Starting with the model before the data.** First spend an hour reading 100 examples with your own eyes.
- **Believing that size cures bias.** Size only reduces noise.
- **Collecting only from people within reach**, such as your colleagues.
- **Forgetting to record the source and date.** A month later you will not know which version you used.

## Exercises

**1.** You want a model that recognises Arabic speech, and you collected recordings of news broadcasts. Who is missing?

<details>
<summary>Solution</summary>

Dialects, children, older people, spontaneous broken speech, and noisy places. The model will do well with newsreaders and fail on the phone.

</details>

**2.** In the simulation, why did the biased number settle near 0.87? Work it out.

<details>
<summary>Solution</summary>

Returning people who like it are $0.4 \times 0.5 = 0.20$, and the others $0.6 \times 0.05 = 0.03$. The share is $0.20/0.23 \approx 0.87$. This is Bayes' rule again.

</details>

**3.** You want to extend a small dataset with data generated by a language model. Name one benefit, one risk, and a way to check.

<details>
<summary>Solution</summary>

The benefit is covering rare cases quickly. The risk is less varied language and inheriting the model's mistakes. To check, test only on real data and compare results with and without the addition.

</details>

## Summary

- Ask how well the data resembles reality before choosing a model.
- Bias is a systematic error that size does not cure.
- Reality changes, so record the date and renew the data.
- Write a data card and say in it who is missing.

## References

1. Gebru et al. (2018), [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
2. scikit-learn, [Toy datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html)
3. UCI, [Machine Learning Repository](https://archive.ics.uci.edu/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/01-where-data-comes-from.md) · [Previous: Entropy, cross-entropy and KL](../03-mathematics/11-entropy-and-kl.md) · [Next: Data licences and privacy](../04-data/02-licenses-and-privacy.md)
<!-- /nav -->
