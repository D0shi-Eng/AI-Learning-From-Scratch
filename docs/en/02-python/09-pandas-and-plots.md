<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/09-pandas-and-plots.md) · [Previous: NumPy: computing with arrays](../02-python/08-numpy.md) · [Next: Functions and graphs: the language of models](../03-mathematics/01-functions-and-graphs.md)
<!-- /nav -->

# Pandas and plots

## What you will learn

- Opening a table of data and understanding it in five lines.
- Filtering, grouping and computing averages.
- Drawing a training curve and reading it: is the model learning or memorising?

## The problem

You have a table with thousands of rows and columns of different types: names, dates and prices, with some missing. NumPy alone does not fit, because its items have one type and its columns have no names. And after training you have hundreds of loss values. The eye cannot make sense of a long list, but it understands a picture at once.

## An everyday example

Pandas is like an Excel sheet you control with commands instead of clicks. In Excel you click ten times to filter and total. If you are asked to repeat it tomorrow on a new file, you redo every click and may get one wrong. Commands are written down. Run them again and you get exactly the same steps, and someone else can check them.

## The idea in a picture

```mermaid
flowchart TB
    F["CSV file"] --> D["DataFrame"]
    D --> L["Look<br/>head, info, describe"]
    L --> C["Clean<br/>dropna, fillna"]
    C --> G["Summarise<br/>groupby"]
    G --> P["Plot<br/>matplotlib"]
```

## Explanation

**A DataFrame** is a table of named columns, each with one type. We create a small file and then open it as you would open any real one:

```python
from pathlib import Path
import pandas as pd

Path("homes.csv").write_text("""city,area,rooms,price
Riyadh,120,3,600
Jeddah,90,2,400
Riyadh,200,5,1100
Jeddah,150,4,
Dammam,110,3,420
Riyadh,80,2,390
""", encoding="utf-8")

homes = pd.read_csv("homes.csv")
print(homes.shape)
print(homes.isna().sum().to_dict())
print(homes["price"].describe()[["count", "mean", "min", "max"]].to_dict())
```

```text
(6, 4)
{'city': 0, 'area': 0, 'rooms': 0, 'price': 1}
{'count': 5.0, 'mean': 582.0, 'min': 390.0, 'max': 1100.0}
```

Always start with these questions: how many rows and columns? Where are the missing values? Is the range sensible? We found one missing price. Notice that `count` is 5 and not 6, because Pandas ignores missing values when computing.

| Task | Command |
|---|---|
| First five rows | `homes.head()` |
| One column | `homes["area"]` |
| Rows meeting a condition | `homes[homes["area"] > 100]` |
| Drop incomplete rows | `homes.dropna()` |
| Sorting | `homes.sort_values("price")` |
| A new column | `homes["ratio"] = homes["price"] / homes["area"]` |

**Grouping** splits the table by a column, computes for each group, and then puts the results together:

```python
clean = homes.dropna().assign(per_metre=lambda t: t["price"] / t["area"])
print(clean.groupby("city")["per_metre"].agg(["count", "mean"]).round(2))
```

```text
        count  mean
city
Dammam      1  3.82
Jeddah      1  4.44
Riyadh      3  5.12
```

Look at `count` before trusting a mean. The averages for Jeddah and Dammam each rest on a single home, so you cannot conclude anything from them. This habit protects you from many wrong conclusions.

**Merging two tables.** Information is often spread out: one table for homes and another for district names. `homes.merge(districts, on="city")` connects the rows that share a value in that column. Always compare the number of rows before and after merging. If it grew, one of the tables has duplicates.

**Plotting.** Choose the shape by the question: a line for change over time, bars to compare categories, points for the relation between two numbers, and a histogram for the distribution of one number.

## Try it in code

We draw the most important plot in this course: training loss against validation loss. The numbers here are made up for illustration:

```python
import matplotlib
matplotlib.use("Agg")                    # saves to a file without opening a window
import matplotlib.pyplot as plt

log = pd.DataFrame({
    "epoch": range(1, 11),
    "train": [2.3, 1.7, 1.3, 1.0, 0.8, 0.6, 0.45, 0.33, 0.25, 0.19],
    "valid": [2.3, 1.8, 1.45, 1.2, 1.08, 1.02, 1.04, 1.11, 1.2, 1.32],
})
best = log.loc[log["valid"].idxmin()]

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(log["epoch"], log["train"], label="train")
ax.plot(log["epoch"], log["valid"], label="validation")
ax.axvline(best["epoch"], linestyle="--", color="gray", label="best")
ax.set(xlabel="epoch", ylabel="loss", title="Learning or memorising?")
ax.legend()
fig.savefig("curve.png", dpi=120)

print("best epoch:", int(best["epoch"]), "validation loss:", best["valid"])
```

```text
best epoch: 6 validation loss: 1.02
```

Open `curve.png`. Both curves fall together until epoch six, which is **learning**. After that training keeps falling while validation rises, which is **overfitting**: the model gets better on what it has seen and worse on what it has not. The version to keep is the one from epoch six, not the last.

## Common mistakes

- **A plot with no axis names.** A week later you will not remember what you drew.
- **A bar chart whose axis does not start at zero.** It makes a small difference look huge.
- **Dropping incomplete rows without asking.** Perhaps the missing prices belonged to the most expensive homes, which makes the average misleading.
- **Changing a filtered part of a table.** Write the change as `homes.loc[condition, "price"] = 0` to be sure it reaches the original table.
- **Settling for the mean.** Plot the distribution too, since equal numbers can hide completely different shapes.

## Exercises

**1.** Write a command that gives the homes in Riyadh with an area above 100.

<details>
<summary>Solution</summary>

`homes[(homes["city"] == "Riyadh") & (homes["area"] > 100)]`. Use `&` instead of `and`, and put each condition in parentheses. The result is two homes.

</details>

**2.** You have two curves that are high, close together, and barely falling. Is this overfitting?

<details>
<summary>Solution</summary>

No, this is underfitting: the model is weak even on its training data. Try a larger model, longer training or a different learning rate.

</details>

**3.** The mean salary at a company is 20 thousand and the median is 7 thousand. What do you conclude?

<details>
<summary>Solution</summary>

A few very high salaries pull the mean up, while half of the employees earn 7 thousand or less. Here the median describes a typical employee more truthfully.

</details>

## Summary

- Start every table with its shape, missing values and range.
- `groupby` summarises each group, and check the count before the mean.
- The curves part when memorising begins, so keep the model with the lowest validation loss.
- Name the axes in every plot.

## References

1. pandas, [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html)
2. Matplotlib, [Quick start guide](https://matplotlib.org/stable/users/explain/quick_start.html)
3. Google, [Machine Learning Crash Course: Overfitting](https://developers.google.com/machine-learning/crash-course/overfitting/overfitting)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/09-pandas-and-plots.md) · [Previous: NumPy: computing with arrays](../02-python/08-numpy.md) · [Next: Functions and graphs: the language of models](../03-mathematics/01-functions-and-graphs.md)
<!-- /nav -->
