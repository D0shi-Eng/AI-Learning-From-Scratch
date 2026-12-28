<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/05-functions.md) · [Previous: Lists and dictionaries](../02-python/04-lists-and-dicts.md) · [Next: Files and error handling](../02-python/06-files-and-errors.md)
<!-- /nav -->

# Functions

## What you will learn

- Writing a function with inputs and a result.
- Why you split a program into small functions and test each one separately.
- Computing the mean squared error, the first loss function you will use.

## The problem

You wrote five lines that compute the loss. You then needed them in training, validation and testing, so you copied them three times. A week later you found a mistake and fixed it in two places but forgot the third. The result: your test loss is computed differently, and you are comparing two numbers that cannot be compared.

## An everyday example

A coffee machine is a function: you put in coffee and water, press the button, and get a drink. You do not need to know what is inside to use it, and the same inputs give the same result. If it breaks, you repair it once and not once per cup.

## The idea in a picture

```mermaid
flowchart TB
    A["Predictions"] --> F["mse()"]
    B["Correct answers"] --> F
    F --> R["One number: the loss"]
    R --> T["Training"]
    R --> V["Validation"]
    R --> X["Test"]
```

## Explanation

A function starts with `def`, then its name, then its **parameters** in parentheses. It gives back its result with `return`:

```python
def predict(x, weight, bias=0.0):
    return x * weight + bias

print(predict(3, 2))
print(predict(3, 2, bias=1))
```

```text
6.0
7
```

The parameter `bias=0.0` has a default value, so you can leave it out. When calling, you can state the name as in `bias=1`, which is clearer when there are many parameters.

**The difference between `return` and `print`.** The first hands the result to the rest of the program. The second only shows it on the screen. A function that prints and returns nothing gives `None`, and you cannot calculate with it.

**Scope.** Variables you create inside a function stay inside it and disappear when it ends. This is useful: you can use the name `total` in ten functions without any clash. For the same reason, pass everything the function needs as parameters, and do not rely on variables outside it.

**When should you write a function?** When you repeat code, or when you can name what it does. If you find yourself writing a comment such as "here we compute the accuracy", that is the name of a function waiting to be written: `accuracy()`. A good function does one thing, which makes it easy to test.

**Document what the name does not show.** The line after `def` in triple quotes is called a docstring, and it appears when you type `help(mse)`. State what the function needs and what it returns, and do not repeat the code in words. What helps is whatever a user could get wrong: is the input a share from 0 to 1 or from 0 to 100? Does it accept an empty list?

**Functions are values too.** You can pass one function to another. You will use this often, for example by passing the loss function to the training loop, so you can swap it without changing the loop.

## Work it out by hand

**Mean squared error** measures how far the predictions are from the truth: subtract, square, then take the average. If the predictions are 3, 5 and 8 and the answers are 2, 5 and 10:

$$\text{MSE} = \frac{(3-2)^2 + (5-5)^2 + (8-10)^2}{3} = \frac{1 + 0 + 4}{3} \approx 1.667$$

Squaring makes every error positive so they do not cancel out, and it punishes large errors more: an error of 2 cost 4 times as much as an error of 1.

## Try it in code

```python
def mse(predictions, targets):
    """Mean squared error. Needs two non-empty lists of equal length."""
    if len(predictions) != len(targets) or not targets:
        raise ValueError("lists must have the same non-zero length")
    return sum((p - t) ** 2 for p, t in zip(predictions, targets)) / len(targets)

def mae(predictions, targets):
    """Mean absolute error."""
    return sum(abs(p - t) for p, t in zip(predictions, targets)) / len(targets)

def report(loss, predictions, targets):
    print(f"{loss.__name__}: {loss(predictions, targets):.3f}")

assert mse([1, 2], [1, 2]) == 0          # a perfect prediction
assert mse([3], [1]) == 4                # an error of 2

for loss in (mse, mae):
    report(loss, [3, 5, 8], [2, 5, 10])
```

```text
mse: 1.667
mae: 1.000
```

The output matches our hand calculation. The two lines starting with `assert` are small tests: if the condition is false, the program stops. Test every calculating function on a case whose answer you already know, because calculation mistakes in training show no message. They only give you a weak model.

## Common mistakes

- **Forgetting `return`.** The function returns `None`, and the error appears on a line far from the cause.
- **Writing the function's name without parentheses.** `mse` is the function itself, and `mse(a, b)` is its result.
- **A list as a default value**, such as `def add(x, items=[])`. The list is created once and values build up in it between calls. Use `items=None`.
- **A function that does everything.** If you need the word "and" to describe it, split it.

## Exercises

**1.** Write a function `accuracy(predictions, labels)` that returns the share of correct answers.

<details>
<summary>Solution</summary>

`return sum(p == y for p, y in zip(predictions, labels)) / len(labels)`. Python counts `True` as one and `False` as zero, so the sum is the number of correct answers.

</details>

**2.** Compute the MSE and MAE by hand for predictions 0 and 10 with answers 0 and 0. Which is more affected by the large error?

<details>
<summary>Solution</summary>

The MSE is $(0+100)/2=50$ and the MAE is $(0+10)/2=5$. The first is more affected because of the squaring, which is why outliers in the data influence models trained with it.

</details>

**3.** Why does `mse` refuse lists of different lengths instead of carrying on?

<details>
<summary>Solution</summary>

Because `zip` stops silently at the end of the shorter list, giving a number that looks reasonable and is wrong. A clear error now is better than a misleading result later.

</details>

## Summary

- A function names one job, takes inputs and returns a result.
- `return` hands over the value, and `print` only shows it.
- Test every function on a case whose answer you know.
- MSE squares the errors and then averages them.

## References

1. Python Docs, [Defining Functions](https://docs.python.org/3/tutorial/controlflow.html#defining-functions)
2. scikit-learn, [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/05-functions.md) · [Previous: Lists and dictionaries](../02-python/04-lists-and-dicts.md) · [Next: Files and error handling](../02-python/06-files-and-errors.md)
<!-- /nav -->
