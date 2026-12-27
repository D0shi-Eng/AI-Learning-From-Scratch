<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/03-cleaning.md) · [Previous: Data licences and privacy](../04-data/02-licenses-and-privacy.md) · [Next: Splits and data leakage](../04-data/04-splits-and-leakage.md)
<!-- /nav -->

# Cleaning data

## What you will learn

- Handling missing, duplicate and extreme values.
- Normalising text before training.
- Knowing when cleaning itself does the harm.

## The problem

Your table has a city written as "Riyadh", "riyadh " and "RIYADH", an age of 999, a row repeated four times, and empty cells. The model does not know these are mistakes and will learn them as facts: three different cities and a person a thousand years old. But careless deletion is dangerous too, because you may delete the most important cases along with the errors.

## An everyday example

You are cleaning rice before cooking. You remove the pebbles because they are not food, which is an easy decision. Then you find a dark grain: is it spoiled or a different variety? If you throw away everything unusual, you get a uniform dish and may have lost something important. The rule: delete what you know is wrong, and investigate what is merely strange.

## The idea in a picture

```mermaid
flowchart TD
    R["A suspicious value"] --> Q{"Is it impossible?"}
    Q -->|"yes, age 999"| M["Treat it as missing"]
    Q -->|"no, a high salary"| K["Keep it and check its source"]
    M --> D{"How much is missing?"}
    D -->|"little"| F["Fill with the median and add a flag"]
    D -->|"a lot"| O["Find the reason first"]
```

## Explanation

**Missing values.** Before filling them, ask why they are missing. If by chance, filling is fairly safe. If there is a reason, such as high earners refusing to state their income, then the gap itself is information. So add a column that says "was missing", then fill with the median. The median beats the mean because outliers do not affect it.

**Duplicates.** Repeats give some examples extra weight. Worse, one copy may land in training and another in the test, producing a false result. Remove exact matches and look for near matches too, which are common in text: the same news story published on ten sites with a different headline.

**Outliers.** A common rule: compute the quartiles $Q_1$ and $Q_3$ and the range between them, $IQR$, then flag everything outside $[Q_1 - 1.5\,IQR,\ Q_3 + 1.5\,IQR]$. The word "flag" is deliberate: the rule points to what deserves a look and does not order deletion. In fraud detection the outliers are exactly what you want.

**Normalising text.** Characters that look alike to the eye may differ to the computer. In Arabic there are several forms of alef, optional vowel marks and stretched letters. In every language there are extra spaces and capital letters. Normalising shrinks the vocabulary but removes information: lowercasing turns "US" into "us", and removing Arabic vowel marks merges different words. Do only what the task needs.

**Three rules for cleaning:**

1. Never modify the original file. Write the result to a new one.
2. Make cleaning a program you can run again, not clicks in Excel.
3. Print the number of rows before and after every step.

## Try it in code

```python
import pandas as pd

raw = pd.DataFrame({
    "city":   ["Riyadh", "riyadh ", "Jeddah", "JEDDAH", "Riyadh", "Riyadh", "Dammam", "Jeddah"],
    "age":    [31, 45, 999, 28, None, 31, 52, 37],
    "salary": [9000, 12000, 8000, 7000, 11000, 9000, 95000, 10000],
})

def clean(table):
    t = table.copy()
    t["city"] = t["city"].str.strip().str.title()
    t.loc[~t["age"].between(0, 120), "age"] = None        # covers 999 and values already missing
    print("impossible or missing ages:", int(t["age"].isna().sum()))
    t = t.drop_duplicates()
    print("rows:", len(table), "->", len(t))
    t["age_missing"] = t["age"].isna()
    t["age"] = t["age"].fillna(t["age"].median())
    q1, q3 = t["salary"].quantile([0.25, 0.75])
    t["salary_flag"] = ~t["salary"].between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    return t.reset_index(drop=True)

tidy = clean(raw)
print(tidy.to_string())
print("original untouched:", raw["age"].max() == 999)
```

```text
impossible or missing ages: 2
rows: 8 -> 7
     city   age  salary  age_missing  salary_flag
0  Riyadh  31.0    9000        False        False
1  Riyadh  45.0   12000        False        False
2  Jeddah  37.0    8000         True        False
3  Jeddah  28.0    7000        False        False
4  Riyadh  37.0   11000         True        False
5  Dammam  52.0   95000        False         True
6  Jeddah  37.0   10000        False        False
original untouched: True
```

Three cities instead of five, one impossible and one missing age filled with a flag, and one salary marked for inspection but not deleted. Now we normalise Arabic text, with three small tests:

```python
import re
import unicodedata

def normalise(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[\u064b-\u0652\u0640]", "", text)       # vowel marks and stretching
    text = re.sub("[أإآ]", "ا", text)
    text = "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)
    return " ".join(text.split())

assert normalise("أحـــمد") == normalise("احمد")
assert normalise("٣  كتب") == "3 كتب"
assert normalise("عَلِمَ") == normalise("عَلَم")            # the price: two words became one
print("ok")
```

```text
ok
```

## Common mistakes

- **Deleting every row with a missing value.** You may lose half your data, and what you delete may be an entire group of people.
- **Computing the median from all data before splitting.** This is leakage, which the next lesson explains.
- **Filling missing values with zero.** Zero has a meaning: a salary of zero differs from an unknown salary.
- **Cleaning only the training data.** What you apply in training must also be applied in use.

## Exercises

**1.** Salaries: 5, 6, 7, 8, 9 and 40 (thousands). Compute the mean and median. Which would you use to fill gaps?

<details>
<summary>Solution</summary>

The mean is $75/6 = 12.5$ and the median 7.5. Use the median, because five of the six people earn less than the mean.

</details>

**2.** You find that 40% of the "income" column is missing, mostly for people over sixty. What do you do?

<details>
<summary>Solution</summary>

Do not simply fill it. The gap depends on age, so the question may not suit retired people. Add a flag, compare the model with and without the column, and check results for this group separately.

</details>

**3.** Would you lowercase text in a search system? And in a system that teaches children to write?

<details>
<summary>Solution</summary>

In search, yes, because people type both ways and want the same results. In teaching writing, no, because capital letters are part of the lesson.

</details>

## Summary

- Delete the impossible, flag the strange, and ask why values are missing.
- Fill with the median and add a column recording that the value was missing.
- Duplicates spoil both training and testing.
- Cleaning is a program you can rerun, and the original stays untouched.

## References

1. pandas, [Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html)
2. Lee et al. (2021), [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)
3. Unicode, [Unicode Normalization Forms](https://unicode.org/reports/tr15/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/04-data/03-cleaning.md) · [Previous: Data licences and privacy](../04-data/02-licenses-and-privacy.md) · [Next: Splits and data leakage](../04-data/04-splits-and-leakage.md)
<!-- /nav -->
