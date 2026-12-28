<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/04-linear-systems.md) · [Previous: Matrices and matrix multiplication](../03-mathematics/03-matrices.md) · [Next: Derivatives: measuring the effect of change](../03-mathematics/05-derivatives.md)
<!-- /nav -->

# Linear transformations

## What you will learn

- Seeing a matrix as a movement: rotating, stretching and flipping.
- Knowing when information is lost and cannot be recovered.
- The meaning of rank, the idea behind the LoRA technique.

## The problem

You now know how to multiply a matrix by a vector, but what does the matrix **do** to it? If you see only a table of numbers, you will not understand why a linear layer helps or when it harms. We want a geometric picture that answers two questions: how does a layer move the data points, and can we get back to the original points?

## An everyday example

Hold your hand in front of a lamp and its shadow appears on the wall. Rotate your hand and the shadow changes. But the shadow is flat: depth is gone, and nobody can tell from the shadow alone whether the hand was near or far. Rotation is a movement you can undo. Projection onto the wall loses information for good. A matrix represents both.

## The idea in a picture

```mermaid
flowchart TB
    P["Data points"] --> R["Rotation<br/>det = 1"]
    P --> S["Stretching<br/>det = 4"]
    P --> F["Projection onto a line<br/>det = 0"]
    R --> Y["Can be undone"]
    S --> Y
    F --> N["Information lost"]
```

## Explanation

**A matrix's columns tell you everything.** The first column is where the vector $(1, 0)$ goes, and the second is where $(0, 1)$ goes. Every other vector is a mixture of these two, so it moves by the same mixture. This is the most important idea in the lesson.

| Matrix | What it does |
|---|---|
| $\begin{bmatrix}1&0\\0&1\end{bmatrix}$ | nothing (the identity) |
| $\begin{bmatrix}2&0\\0&2\end{bmatrix}$ | doubles the size |
| $\begin{bmatrix}0&-1\\1&0\end{bmatrix}$ | rotates 90 degrees anticlockwise |
| $\begin{bmatrix}-1&0\\0&1\end{bmatrix}$ | flips left and right |
| $\begin{bmatrix}1&0\\0&0\end{bmatrix}$ | projects onto the horizontal axis |

**Why "linear"?** Because straight lines stay straight and the zero point does not move. A matrix cannot bend or fold. This is why we add a bias to move the zero point, and an activation function to create the bend.

**Composition.** Multiplying two matrices means doing one movement after another. In $BAx$, $A$ acts first because it is next to the vector. Rotating and then stretching sideways is not the same as stretching sideways and then rotating, which is why order matters.

**The determinant** tells you how many times the area grows. If it is 4, areas become four times larger. If it is **zero**, the area is flattened onto a line or a point and there is no way back. If it is not zero, there is an **inverse** matrix $A^{-1}$ that returns every point to its place.

**The rank** is the number of independent directions left after the movement. A $1000 \times 1000$ matrix of rank 5 looks as if it holds a million numbers, but it moves in only five directions. It can be written as the product of two small matrices, $1000 \times 5$ and $5 \times 1000$, which is 10 thousand numbers. This is the idea of **LoRA** in fine-tuning: instead of changing a million weights, we learn a change of small rank.

## Try it in code

```python
import numpy as np

square = np.array([[0, 1, 1, 0],
                   [0, 0, 1, 1]])               # each column is a corner of the square
rotate = np.array([[0, -1], [1, 0]])
widen = np.array([[3, 0], [0, 1]])
flatten = np.array([[1, 2], [2, 4]])

for name, m in [("rotate", rotate), ("widen", widen), ("flatten", flatten)]:
    print(f"{name:8} det={np.linalg.det(m):.0f} rank={np.linalg.matrix_rank(m)} corners={(m @ square).T.tolist()}")

print("order matters:", not np.array_equal(rotate @ widen, widen @ rotate))
moved = rotate @ np.array([3, 1])
print("moved:", moved, "back:", (np.linalg.inv(rotate) @ moved).round().astype(int))
try:
    np.linalg.inv(flatten)
except np.linalg.LinAlgError as error:
    print("flatten:", error)
```

```text
rotate   det=1 rank=2 corners=[[0, 0], [0, 1], [-1, 1], [-1, 0]]
widen    det=3 rank=2 corners=[[0, 0], [3, 0], [3, 1], [0, 1]]
flatten  det=0 rank=1 corners=[[0, 0], [1, 2], [3, 6], [2, 4]]
order matters: True
moved: [-1  3] back: [3 1]
flatten: Singular matrix
```

After `flatten`, every corner of the square lies on one line: the second number is always twice the first. Notice that its second column is twice its first, so the two directions are really one, and that is why its rank is 1. Now we see how much we save when the rank is small:

```python
rng = np.random.default_rng(0)
small = rng.normal(size=(1000, 5)) @ rng.normal(size=(5, 1000))
print(small.shape, "rank", np.linalg.matrix_rank(small))
print("full:", 1000 * 1000, "factored:", 1000 * 5 + 5 * 1000)
```

```text
(1000, 1000) rank 5
full: 1000000 factored: 10000
```

## Common mistakes

- **Reading $BA$ from the left.** The movement nearest the vector happens first, so read from the right.
- **Computing an inverse to solve equations.** Use `np.linalg.solve(A, b)`, which is faster and more accurate.
- **Trusting a matrix whose determinant is nearly zero.** An inverse exists in theory, but it magnifies rounding errors.
- **Thinking that a larger layer adds information.** A linear layer can rearrange information or lose it. It cannot create it.

## Exercises

**1.** Where does the matrix $\begin{bmatrix}2&1\\0&3\end{bmatrix}$ send $(1,0)$ and $(0,1)$, and what is its determinant?

<details>
<summary>Solution</summary>

To its columns: $(2,0)$ and $(1,3)$. The determinant is $2\times3 - 1\times0 = 6$, so areas become six times larger.

</details>

**2.** Does the matrix $\begin{bmatrix}1&3\\2&6\end{bmatrix}$ have an inverse, and what is its rank?

<details>
<summary>Solution</summary>

No, because the determinant is $6-6=0$. The second column is three times the first, so the rank is 1.

</details>

**3.** A layer has weights of $4096 \times 4096$. How many numbers are in a LoRA change of rank 8 compared with the full layer?

<details>
<summary>Solution</summary>

The full layer has $16{,}777{,}216$ and the change has $2\times4096\times8 = 65{,}536$, only about 0.4%.

</details>

## Summary

- A matrix is a movement, and its columns are where the axes land.
- Multiplying matrices means successive movements, read from the right.
- A zero determinant means information is lost, so there is no inverse.
- A small rank means the matrix can be written with far fewer numbers.

## References

1. 3Blue1Brown, [Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra)
2. Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
3. NumPy, [Linear algebra](https://numpy.org/doc/stable/reference/routines.linalg.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/04-linear-systems.md) · [Previous: Matrices and matrix multiplication](../03-mathematics/03-matrices.md) · [Next: Derivatives: measuring the effect of change](../03-mathematics/05-derivatives.md)
<!-- /nav -->
