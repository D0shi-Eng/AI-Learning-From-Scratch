<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/03-loops.md) · [Previous: Conditions and decisions](../02-python/02-conditions.md) · [Next: Lists and dictionaries](../02-python/04-lists-and-dicts.md)
<!-- /nav -->

# Loops and repetition

## What you will learn

- Repeating work with `for` and `while`, and when to use each.
- What epoch, batch and step mean, by counting and not only by definition.
- Writing the skeleton of a training loop.

## The problem

Even a small model needs thousands of changes to its weights. You cannot write a thousand lines or carry them out by hand. You need to tell the computer: repeat these steps for each example, then go over all the examples again, thirty times.

## An everyday example

You are memorising a hundred vocabulary cards. You do not look at all of them at once. You take ten, test yourself, and take ten more. After ten groups you have gone through all the cards once. Then you shuffle them and go through them again the next day. A group is a **batch**, and a full pass is an **epoch**.

## The idea in a picture

```mermaid
flowchart TD
    E["For each epoch"] --> S["Shuffle the data"]
    S --> B["For each batch"]
    B --> U["Step: predict and update weights"]
    U -->|"another batch"| B
    U -->|"data finished"| V["Measure on validation"]
    V -->|"new epoch"| E
```

## Explanation

**A `for` loop** goes through the items of a collection one after another. Use it when you know what you will go through. **A `while` loop** continues as long as its condition is true. Use it when you do not know the number of repetitions in advance, such as "continue until the loss is below 0.1".

Three tools will always be with you:

| Tool | What it gives |
|---|---|
| `range(5)` | The numbers 0, 1, 2, 3, 4, without 5 |
| `enumerate(items)` | The position together with the item |
| `zip(a, b)` | One item from each list at a time |

Python counts from zero, and the end of a `range` is excluded. This looks odd at first, but it means `range(len(items))` gives exactly the positions of all the items, no more and no fewer.

**Control inside a loop.** `break` leaves the loop for good, and `continue` skips to the next item.

**How many steps does training take?** With 1,000 examples and a batch size of 32, the number of batches per epoch is $\lceil 1000 / 32 \rceil = 32$, because the last batch is smaller. Over 10 epochs you carry out 320 steps, meaning 320 updates to the weights. When a paper says a model was trained for 100 thousand steps, this is what it means.

**Building a list on one line.** You often need a new list calculated from an old one. Instead of four lines you write `[x * 2 for x in items]`, which reads as "double each item in the list". You can add a condition at the end: `[x for x in items if x > 0]` keeps only the positive numbers. Use this form for short operations, and go back to an ordinary loop when the line gets long.

**Why shuffle the data?** If all the cat images came first and then all the dogs, the model would lean towards cats and then forget them. Shuffling at the start of each epoch makes each batch a varied sample.

## Try it in code

This is the skeleton of a complete training loop. There is no model yet, but the counting is real:

```python
import random

rng = random.Random(0)
examples = list(range(10))          # ten examples
batch_size, epochs, step = 4, 2, 0

for epoch in range(1, epochs + 1):
    rng.shuffle(examples)
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        step += 1
        print(f"epoch={epoch} step={step} batch={batch}")
```

```text
epoch=1 step=1 batch=[7, 8, 1, 5]
epoch=1 step=2 batch=[3, 4, 2, 0]
epoch=1 step=3 batch=[9, 6]
epoch=2 step=4 batch=[6, 3, 9, 2]
epoch=2 step=5 batch=[7, 8, 0, 1]
epoch=2 step=6 batch=[5, 4]
```

Each epoch has three batches, and the last has only two examples. Notice that every example appears once per epoch, in a different order. Now a `while` loop that stops when a number is small enough:

```python
loss, steps = 2.0, 0
while loss > 0.1:
    loss *= 0.7                     # assume each step cuts the loss by 30%
    steps += 1
print(steps, round(loss, 4))
```

```text
9 0.0807
```

## Common mistakes

- **A `while` loop that never ends** because nothing inside it changes the condition. Stop it with Ctrl+C, and always set a maximum number of steps.
- **Being off by one.** `range(1, 10)` gives nine numbers, not ten.
- **Changing a list while going through it.** You may skip items without noticing. Go through a copy or build a new list.
- **Resetting the counter inside the loop.** Put the initial value before the loop, not in it.

## Exercises

**1.** You have 5,000 examples, a batch size of 64 and 3 epochs. How many steps do you run?

<details>
<summary>Solution</summary>

$\lceil 5000/64 \rceil = 79$ batches per epoch, so $79 \times 3 = 237$ steps in total.

</details>

**2.** Write a loop that adds the numbers from 1 to 100.

<details>
<summary>Solution</summary>

`total = 0`, then `for n in range(1, 101): total += n`. The result is 5050. Notice the 101 at the end.

</details>

**3.** If you double the batch size and keep the number of epochs, what happens to the number of weight updates?

<details>
<summary>Solution</summary>

It falls by about half. This is why you should not compare two experiments by epochs alone if their batch sizes differ.

</details>

## Summary

- Use `for` to go through a collection and `while` to continue until a condition is met.
- A step is one update, a batch is the examples in that step, and an epoch is a full pass over the data.
- The number of steps is batches per epoch times the number of epochs.
- Shuffle the training data at the start of each epoch.

## References

1. Python Docs, [for Statements](https://docs.python.org/3/tutorial/controlflow.html#for-statements)
2. Python Docs, [Looping Techniques](https://docs.python.org/3/tutorial/datastructures.html#looping-techniques)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/03-loops.md) · [Previous: Conditions and decisions](../02-python/02-conditions.md) · [Next: Lists and dictionaries](../02-python/04-lists-and-dicts.md)
<!-- /nav -->
