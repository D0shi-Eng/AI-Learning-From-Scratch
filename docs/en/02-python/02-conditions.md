<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/02-conditions.md) · [Previous: Variables and data types](../02-python/01-variables-and-types.md) · [Next: Loops and repetition](../02-python/03-loops.md)
<!-- /nav -->

# Conditions and decisions

## What you will learn

- How a program chooses between two or more paths.
- Joining conditions with `and`, `or` and `not`.
- Writing the early stopping rule used by real training programs.

## The problem

A program that always follows the same steps cannot react. During training you need decisions: if the result improved, save the model. If the loss became invalid, stop. If nothing has improved for a while, do not waste electricity. Each of these is a conditional statement.

## An everyday example

A guard at a gate has instructions: if you have a permit, enter. Otherwise, if you are a visitor, sign your name. Otherwise, go back. The guard checks the conditions **in order** and stops at the first one that is true. A different order would change the outcome for some people.

## The idea in a picture

```mermaid
flowchart TB
    A{"Is the loss invalid?"} -->|"yes"| S["Stop training"]
    A -->|"no"| B{"Did it improve?"}
    B -->|"yes"| C["Save the model"]
    B -->|"no"| D["Increase the waiting counter"]
```

## Explanation

The general form in Python:

```python
loss = 0.4
if loss > 1:
    print("high")
elif loss > 0.5:
    print("medium")
else:
    print("low")
```

```text
low
```

Three points matter. **The colon** at the end of the line is required. **Indentation** is not decoration: it decides what belongs to the condition, and the convention is four spaces. **Order** matters because Python runs the first branch that is true and skips the rest.

| Operator | Meaning | Example |
|---|---|---|
| `==` | equal to | `mode == "train"` |
| `!=` | not equal to | `label != 0` |
| `<` , `<=` | less than, at most | `loss < best` |
| `in` | is contained in | `"ai" in text` |

**Joining conditions.** `and` is true if both sides are true, `or` is true if either side is, and `not` flips the result. Python stops early when joining: if the first side of `and` is false, it does not check the second. We use this for protection, as in `if count > 0 and total / count > 5`, which never divides by zero.

**Empty values count as false.** Python treats zero, empty text, an empty list and `None` as `False`. So `if not lines:` means "if the list is empty".

**Test the boundaries.** Most mistakes in conditions happen at the dividing value itself. If a pass starts at 50, try 49, 50 and 51 before you trust the condition.

**The short condition.** When you choose between only two values, you can write the condition on one line: `device = "cuda" if has_gpu else "cpu"`. You will find this line at the start of most training programs. It means: use the graphics card if there is one, otherwise use the processor. Avoid this form for more than two choices, because it becomes hard to read.

**The value `nan`.** Short for Not a Number, it appears when a calculation breaks down. It has a strange property: it equals nothing, not even itself, and every ordering comparison with it is false. The condition `loss > 100` therefore does not catch it, and you must check with `math.isnan`.

## Try it in code

We have the validation loss after each epoch. We stop training if two epochs pass without improvement. This rule is called **early stopping**:

```python
import math

def watch(losses, patience=2):
    best, waiting = math.inf, 0
    for epoch, loss in enumerate(losses, 1):
        if math.isnan(loss):
            print(epoch, "invalid loss, stop")
            break
        elif loss < best:
            best, waiting = loss, 0
            print(epoch, loss, "saved")
        else:
            waiting += 1
            print(epoch, loss, "waiting", waiting)
            if waiting == patience:
                print("early stop, best was", best)
                break

watch([1.9, 1.2, 0.9, 1.0, 1.1, 0.5])
print("---")
watch([1.9, math.nan, 0.9])
```

```text
1 1.9 saved
2 1.2 saved
3 0.9 saved
4 1.0 waiting 1
5 1.1 waiting 2
early stop, best was 0.9
---
1 1.9 saved
2 invalid loss, stop
```

Notice that the sixth epoch would have given 0.5, but we stopped before it. Early stopping is a trade-off: it saves time and may miss a late improvement. A larger `patience` lowers that risk and raises the cost.

## Common mistakes

- **Forgetting the colon** at the end of the condition, which gives `SyntaxError: expected ':'`.
- **Mixing spaces with tabs.** Set your editor to turn a tab into four spaces.
- **Writing `if x == 1 or 2`.** This is always true, because 2 is not an empty value. The right form is `if x in (1, 2)`.
- **Putting the general condition before the specific one.** If you start with `score > 50`, you never reach `score > 90` after it.

## Exercises

**1.** Write a condition that prints "excellent" from 90 up, "pass" from 50 to below 90, and "fail" otherwise.

<details>
<summary>Solution</summary>

Start from the top: `if s >= 90`, then `elif s >= 50`, then `else`. You do not need "below 90" in the second, because reaching it means the first was false.

</details>

**2.** How many epochs does `watch` run on the first list if you set `patience=3`, and what is the best loss?

<details>
<summary>Solution</summary>

Six epochs. The counter reaches 2 after the fifth, then the sixth gives 0.5 and is saved. The best loss is 0.5.

</details>

**3.** What is the result of `math.nan == math.nan`, and why does this matter in training code?

<details>
<summary>Solution</summary>

`False`. A direct comparison does not detect a broken loss, so training could go on for hours with ruined weights. Use `math.isnan`.

</details>

## Summary

- `if`, `elif` and `else` run the first branch whose condition is true.
- Indentation is part of the program's meaning.
- Empty values count as false, and `nan` does not equal itself.
- Early stopping is two conditions and a counter.

## References

1. Python Docs, [More Control Flow Tools](https://docs.python.org/3/tutorial/controlflow.html)
2. Python Docs, [math.isnan](https://docs.python.org/3/library/math.html#math.isnan)
3. Goodfellow, Bengio, Courville, [Deep Learning, chapter 7](https://www.deeplearningbook.org/contents/regularization.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/02-conditions.md) · [Previous: Variables and data types](../02-python/01-variables-and-types.md) · [Next: Loops and repetition](../02-python/03-loops.md)
<!-- /nav -->
