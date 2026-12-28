<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/08-numpy.md) · [Previous: Classes and objects](../02-python/07-classes.md) · [Next: Pandas and plots](../02-python/09-pandas-and-plots.md)
<!-- /nav -->

# NumPy: computing with arrays

## What you will learn

- What an array is, and why it is much faster than a list.
- Reading a shape, the source of most beginners' errors in deep learning.
- Broadcasting, and computing along one axis.

## The problem

A small colour image of 224 by 224 holds 150,528 numbers. One batch may contain 64 images, which is about 9.6 million numbers. If you go through them with a Python `for` loop, you wait long seconds at every step, and training needs thousands of steps. We need to say "multiply all these numbers by 0.5" in one command that runs at the speed of C.

## An everyday example

You want to stamp a thousand envelopes. An ordinary loop picks up an envelope, checks what kind it is, stamps it, puts it down, and takes the next. An array is a press that stamps a whole row at once. The press works because all the envelopes are the same size and lie side by side. An array is the same: all its items have one type and sit next to each other in memory.

## The idea in a picture

```mermaid
flowchart TB
    S["One number<br/>shape ()"] --> V["Vector<br/>shape (3,)"]
    V --> M["Matrix<br/>shape (2, 3)"]
    M --> T["Batch of colour images<br/>shape (64, 3, 224, 224)"]
```

## Explanation

```python
import numpy as np

scores = np.array([[80, 90, 70],
                   [60, 50, 100]])        # two students, three subjects
print(scores.shape, scores.dtype)
print(scores[1, 0], scores[0], scores[:, 2])
print(scores.mean(), scores.mean(axis=0), scores.mean(axis=1))
```

```text
(2, 3) int64
60 [80 90 70] [ 70 100]
75.0 [70. 70. 85.] [80. 70.]
```

**The shape `(2, 3)`** means two rows and three columns. `scores[1, 0]` is the second row, first column. The colon in `scores[:, 2]` means "all rows", so you get the entire third column.

**The axis** confuses beginners more than anything else. The rule: the axis you name is **the one that disappears**. For the shape `(2, 3)`, `mean(axis=0)` removes the 2 and leaves 3 results, the average of each subject. `mean(axis=1)` removes the 3 and leaves 2 results, the average of each student.

**Computing item by item.** The operations `+`, `*` and `>` apply to all items at once. Be careful: adding two lists joins them, while adding two arrays adds their numbers.

**Broadcasting.** When two shapes differ, NumPy tries to stretch the smaller to match the larger, without really copying it. It compares the dimensions **from the right**, and two dimensions are compatible if they are equal or one of them is 1:

| First | Second | Result |
|---|---|---|
| `(2, 3)` | `()` | `(2, 3)`: one number applied to all |
| `(2, 3)` | `(3,)` | `(2, 3)`: applied to every row |
| `(2, 3)` | `(2, 1)` | `(2, 3)`: applied to every column |
| `(2, 3)` | `(2,)` | an error, because 3 does not equal 2 |

**The type of the numbers (dtype).** NumPy normally uses `float64`, which takes 8 bytes per number. Deep learning uses `float32` at half the size, because the extra precision rarely helps training, while memory is the limit.

## Try it in code

The most common use of broadcasting is **standardization**: from each column we subtract its mean and divide by its standard deviation, so the columns become comparable:

```python
people = np.array([[170.0, 60000], [160, 45000], [180, 90000], [150, 45000]])   # height and salary
z = (people - people.mean(axis=0)) / people.std(axis=0)
print(z.round(2))
print("mean:", np.abs(z.mean(axis=0)).round(6), "std:", z.std(axis=0))

try:
    people - people.mean(axis=1)
except ValueError as error:
    print(error)
print((people - people.mean(axis=1, keepdims=True)).shape)
```

```text
[[ 0.45  0.  ]
 [-0.45 -0.82]
 [ 1.34  1.63]
 [-1.34 -0.82]]
mean: [0. 0.] std: [1. 1.]
operands could not be broadcast together with shapes (4,2) (4,)
(4, 2)
```

The salary was hundreds of times larger than the height and would have dominated any model based on distance. After standardizing, each column has mean 0 and standard deviation 1. Then we saw a shape error, and its cure: `keepdims=True` keeps the dimension with size 1, so broadcasting works.

Now speed. We compare a loop with an array on a million numbers. Times differ between computers, so we print only the logical result:

```python
from time import perf_counter

values = np.random.default_rng(0).random(1_000_000)
numbers = values.tolist()

start = perf_counter(); slow = sum(x * x for x in numbers); loop_time = perf_counter() - start
start = perf_counter(); fast = float(values @ values); array_time = perf_counter() - start

print("same answer:", abs(slow - fast) < 1e-3)
print("array at least 5 times faster:", loop_time > 5 * array_time)
```

```text
same answer: True
array at least 5 times faster: True
```

Print `loop_time / array_time` on your own computer to see the real difference. The symbol `@` means matrix multiplication, which you will understand in the mathematics module.

## Common mistakes

- **Not printing the shape.** At any error, print `x.shape` for each array before anything else.
- **Mixing up `(3,)` and `(3, 1)`.** Subtracting one from the other gives a `(3, 3)` array with no error message, and your loss is silently wrong.
- **Thinking that slicing copies.** In NumPy `a[:2]` refers to the same memory, and changing it changes the original. Use `.copy()`.
- **Mixing up `*` and `@`.** The first works item by item, and the second is matrix multiplication.

## Exercises

**1.** An array of shape `(32, 10)` holds the scores of 32 images over 10 classes. What is the shape of `argmax(axis=1)`, and what does it mean?

<details>
<summary>Solution</summary>

`(32,)`. Axis 1 disappeared, leaving one number per image: the position of its highest score, which is the predicted class.

</details>

**2.** Are the shapes `(4, 1, 3)` and `(5, 3)` compatible, and what is the result?

<details>
<summary>Solution</summary>

Yes, and the result is `(4, 5, 3)`. From the right: 3 and 3 are equal, 1 stretches to 5, and 4 has no partner so it stays 4.

</details>

**3.** How much memory does a batch of shape `(64, 3, 224, 224)` take with `float32`?

<details>
<summary>Solution</summary>

The count is $64\times3\times224\times224 = 9{,}633{,}792$, and at 4 bytes each that is about 38.5 megabytes. This is only the input. What the network computes in between is much larger.

</details>

## Summary

- An array is numbers of one type sitting side by side in memory, which is why it is fast.
- The axis you name is the one that disappears.
- Broadcasting compares dimensions from the right and stretches those of size 1.
- At every error, print the shape first.

## References

1. NumPy, [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html)
2. NumPy, [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
3. Harris et al. (2020), [Array programming with NumPy](https://doi.org/10.1038/s41586-020-2649-2)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/08-numpy.md) · [Previous: Classes and objects](../02-python/07-classes.md) · [Next: Pandas and plots](../02-python/09-pandas-and-plots.md)
<!-- /nav -->
