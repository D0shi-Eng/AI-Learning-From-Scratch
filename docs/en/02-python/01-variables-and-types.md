<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/01-variables-and-types.md) · [Previous: Myths and limits of AI](../01-ai-fundamentals/07-myths-and-limits.md) · [Next: Conditions and decisions](../02-python/02-conditions.md)
<!-- /nav -->

# Variables and data types

## What you will learn

- How a program stores a piece of information and gives it a name.
- The four types you will use every day: `int`, `float`, `str` and `bool`.
- Why `0.1 + 0.2` is not exactly `0.3`, and why that matters in training.

## The problem

Training any model means storing numbers and changing them: a weight, a loss, a count of epochs. Before you can change a number you need a place to keep it and a name to call it by. And if you store the number as text, adding gives a strange result, such as 5 plus 5 becoming 55.

## An everyday example

Your kitchen has jars with labels: "sugar" and "salt". The label is the name, and what is inside is the value. You can empty a jar and refill it while the label stays the same. The kind of content matters too: you can pour milk, but you cannot pour eggs.

## The idea in a picture

```mermaid
flowchart LR
    N1["weight"] --> V1["0.5<br/>float"]
    N2["epochs"] --> V2["30<br/>int"]
    N3["name"] --> V3["'Sara'<br/>str"]
    N4["trained"] --> V4["True<br/>bool"]
```

## Explanation

In programming `=` does not mean equality as it does in mathematics. It means "store what is on the right under the name on the left". So the line `x = x + 1` makes perfect sense: calculate the current value plus one, then store it under the same name. Comparison has a different sign, `==`.

| Type | What it stores | Example from training |
|---|---|---|
| `int` | A whole number | `epochs = 30` |
| `float` | A decimal number | `learning_rate = 0.01` |
| `str` | Text between quotation marks | `language = "ar"` |
| `bool` | True or false | `is_training = True` |

**Converting between types.** Whatever arrives from a file or the keyboard arrives as text. Convert it before calculating with `int("30")` or `float("0.01")`. To go the other way use `str(30)`.

**Naming rules.** A name consists of letters, digits and underscores, and does not start with a digit. Capital letters differ from small ones, so `Loss` and `loss` are two different variables. Choose a name that explains itself: `learning_rate` is clearer than `lr2`.

**Decimal numbers are approximate.** Computers store numbers in binary, and 0.1 has no finite binary form, just as one third has no finite decimal form. The difference is tiny, but training performs millions of operations and it can build up. So do not compare two decimals with `==`. Ask whether the difference between them is small.

**How do you find a value's type?** Use the `type` function. It is the first thing to reach for when a `TypeError` appears. Print the type before the line that failed, and you will find the cause in most cases.

**The value `None`.** It means "there is no value yet". Use it to reserve a name before you know its value, such as `best_loss = None` before the first measurement. It is not zero: zero is the result of a measurement, and `None` means no measurement happened. Confusing them makes an experiment that never ran look as if it reached a perfect loss.

**Very large and very small numbers.** Python sometimes writes 0.0003 as `3e-4`, meaning 3 times 10 to the power of minus 4. You will find this form in most training settings, because the learning rate is usually small. For large whole numbers you can separate the digits with underscores to make them easier to read: `10_000_000` is ten million.

**Formatted text.** Put the letter `f` before a string and Python evaluates what is inside the braces. The form `:.4f` means four digits after the decimal point, and you will see it in every training log.

## Try it in code

```python
weight = 0.5
gradient = -2.0
learning_rate = 0.1

weight = weight - learning_rate * gradient      # this is a real training step
print("new weight:", weight)
print(type(weight).__name__, type(30).__name__, type("30").__name__, type(weight > 0).__name__)
```

```text
new weight: 0.7
float int str bool
```

The line that updates `weight` is the heart of all training, and you will see it in different forms in every module. Now the three traps:

```python
print("5" + "5", 5 + 5, int("5") + 5)

total = 0.1 + 0.2
print(total == 0.3, total)
print(abs(total - 0.3) < 1e-9)

loss = 0.92907
print(f"loss={loss:.4f}")
```

```text
55 10 10
False 0.30000000000000004
True
loss=0.9291
```

## Common mistakes

- **Using `=` instead of `==` to compare.** The first stores and the second asks.
- **Adding text to a number.** You get a `TypeError`. Convert one of them or use formatted text.
- **Naming a variable `sum`, `list` or `print`.** Those are built-in functions, and you lose access to them.
- **Using a comma as a decimal point.** Python reads the dot `.` for decimals and the comma `,` to separate values.

## Exercises

**1.** What is the value of `x` after these lines: `x = 4`, then `x = x * 2`, then `x = x - 3`?

<details>
<summary>Solution</summary>

5. The value becomes 8 after the second line and 5 after the third. Each line uses the current value and then replaces it.

</details>

**2.** You read the text `"0.01"` from a file and want to double the number. Write the line.

<details>
<summary>Solution</summary>

`rate = float("0.01") * 2`, which gives 0.02. If you wrote `"0.01" * 2` you would get the text `0.010.01`, because multiplying text repeats it.

</details>

**3.** A weight is 1.0, its gradient is 4.0 and the learning rate is 0.05. What is it after one step?

<details>
<summary>Solution</summary>

$1.0 - 0.05 \times 4.0 = 0.8$. The gradient is positive, so the weight goes down.

</details>

## Summary

- A variable is a name that points to a value, and `=` stores rather than compares.
- The basic types are `int`, `float`, `str` and `bool`, and you convert between them explicitly.
- Decimal numbers are approximate, so compare them with a small margin.
- Updating a weight is one line: the old value minus the learning rate times the gradient.

## References

1. Python Docs, [An Informal Introduction to Python](https://docs.python.org/3/tutorial/introduction.html)
2. Python Docs, [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3/tutorial/floatingpoint.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/01-variables-and-types.md) · [Previous: Myths and limits of AI](../01-ai-fundamentals/07-myths-and-limits.md) · [Next: Conditions and decisions](../02-python/02-conditions.md)
<!-- /nav -->
