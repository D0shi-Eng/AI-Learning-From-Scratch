<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/03-matrices.md) · [Previous: Vectors: representing meaning with numbers](../03-mathematics/02-vectors.md) · [Next: Linear transformations](../03-mathematics/04-linear-systems.md)
<!-- /nav -->

# Matrices and matrix multiplication

## What you will learn

- Multiplying two matrices by hand and understanding what it means, not only the steps.
- The shape rule that reveals an error before you run the code.
- Why a whole network layer is a single matrix multiplication.

## The problem

One neuron is one dot product. But a layer has hundreds of neurons, and a batch has dozens of examples. That means thousands of dot products at every step. We want one way to write them all on a line, which a graphics card can carry out together. That way is matrix multiplication, the operation that takes most of the training time.

## An everyday example

Three customers send orders, each stating how many apples and loaves they want. You have price lists from two shops. The question: how much would each customer pay in each shop? For every pair of customer and shop, you multiply quantities by prices and add. The table of orders is a matrix, the table of prices is a matrix, and the resulting table is their product.

## The idea in a picture

```mermaid
flowchart LR
    A["Orders<br/>(3, 2)<br/>customers × items"] --> M(("@"))
    B["Prices<br/>(2, 2)<br/>items × shops"] --> M
    M --> C["Totals<br/>(3, 2)<br/>customers × shops"]
```

## Explanation

**A matrix** is a table of numbers with rows and columns. We write its shape as $(m, n)$, always with rows first.

**The multiplication rule:** the item in row $i$ and column $j$ of the result is the dot product of row $i$ of the first matrix with column $j$ of the second.

$$C_{ij} = \sum_k A_{ik} B_{kj}$$

**The shape rule:** the inner dimensions must match, and the outer ones remain:

$$(m, \mathbf{n}) \; @ \; (\mathbf{n}, p) \rightarrow (m, p)$$

This rule matters more than the arithmetic, because the computer does the arithmetic and you arrange the shapes. Before each multiplication, ask what the inner dimension means. In the shop example it is "items", and the order must be the same in both tables. The numbers may match by coincidence while the meaning is wrong, and then no error appears.

**Order matters.** With numbers, $3 \times 5 = 5 \times 3$. With matrices the result usually differs, and one of the two orders may not even be possible.

**The transpose**, written $A^T$, swaps rows and columns, turning the shape from $(m, n)$ into $(n, m)$. You use it to make inner dimensions match.

**A neural layer is one multiplication.** We have a batch $X$ of shape (examples, features) and weights $W$ of shape (features, neurons). The result $XW + b$ has shape (examples, neurons): for each example, the output of every neuron. We have computed all neurons for all examples in one operation.

**The number of parameters** in this layer is features times neurons, plus one bias per neuron. A layer that takes 784 inputs and has 128 neurons holds $784 \times 128 + 128 = 100{,}480$ parameters.

## Work it out by hand

$$\begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix} \begin{bmatrix} 4 & 5 \\ 6 & 1 \end{bmatrix} = \begin{bmatrix} 2\cdot4 + 1\cdot6 & 2\cdot5 + 1\cdot1 \\ 0\cdot4 + 3\cdot6 & 0\cdot5 + 3\cdot1 \end{bmatrix} = \begin{bmatrix} 14 & 11 \\ 18 & 3 \end{bmatrix}$$

Put one finger on a row of the first matrix and another on a column of the second, and move them together.

## Try it in code

```python
import numpy as np

A = np.array([[2, 1], [0, 3]])
B = np.array([[4, 5], [6, 1]])
print((A @ B).tolist(), (B @ A).tolist())

orders = np.array([[2, 1], [0, 3], [5, 0]])      # 3 customers: apples, loaves
prices = np.array([[3, 4], [2, 1]])              # apples then loaves, in 2 shops
totals = orders @ prices
print(totals.tolist())
print("cheaper shop per customer:", totals.argmin(axis=1).tolist())
```

```text
[[14, 11], [18, 3]] [[8, 19], [12, 9]]
[[8, 9], [6, 3], [15, 20]]
cheaper shop per customer: [0, 1, 0]
```

The first result matches the hand calculation, and the reversed order gave something else. Now we prove that a layer is a group of neurons:

```python
rng = np.random.default_rng(0)
X = rng.normal(size=(4, 3))          # 4 examples, 3 features
W = rng.normal(size=(3, 2))          # 2 neurons
b = np.array([0.5, -0.5])

layer = X @ W + b
one_by_one = [[sum(x[k] * W[k, j] for k in range(3)) + b[j] for j in range(2)] for x in X]
print(layer.shape, np.allclose(layer, one_by_one))

try:
    W @ X
except ValueError as error:
    print("shape error:", W.shape, "@", X.shape)
```

```text
(4, 2) True
shape error: (3, 2) @ (4, 3)
```

## Common mistakes

- **Using `*` instead of `@`.** The first multiplies item by item. Broadcasting may let it run without error and give a meaningless result.
- **Fixing a shape error by adding `.T` at random until it goes away.** Write the meaning of each dimension first.
- **Using `reshape` instead of a transpose.** The first refills the numbers in sequence and scrambles the data, while the second swaps the axes.
- **Forgetting the batch dimension.** One example has shape $(3,)$, and the model expects $(1, 3)$.

## Exercises

**1.** What is the shape of $(64, 512) \,@\, (512, 10)$, and what might it represent?

<details>
<summary>Solution</summary>

$(64, 10)$. For example, the scores of 64 images over 10 classes, from 512 features per image.

</details>

**2.** A network has two layers, from 784 to 128 and then from 128 to 10. How many parameters does it have with biases?

<details>
<summary>Solution</summary>

The first has $100{,}480$ and the second $128\times10+10 = 1{,}290$, for a total of $101{,}770$.

</details>

**3.** How many multiplications does $(m, n) \,@\, (n, p)$ need? What happens if you double all three dimensions?

<details>
<summary>Solution</summary>

$m \times n \times p$, because the result has $mp$ items and each needs $n$ multiplications. Doubling all three dimensions makes the work 8 times larger, which is why the cost of large models climbs so fast.

</details>

## Summary

- Each item of the result is the dot product of a row and a column.
- The inner dimensions match, and the outer ones remain.
- Order matters, and a transpose swaps the axes.
- A layer is $XW + b$ for all examples and all neurons together.

## References

1. 3Blue1Brown, [Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra)
2. MIT OpenCourseWare, [Linear Algebra 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/03-matrices.md) · [Previous: Vectors: representing meaning with numbers](../03-mathematics/02-vectors.md) · [Next: Linear transformations](../03-mathematics/04-linear-systems.md)
<!-- /nav -->
