<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/02-vectors.md) · [Previous: Functions and graphs: the language of models](../03-mathematics/01-functions-and-graphs.md) · [Next: Matrices and matrix multiplication](../03-mathematics/03-matrices.md)
<!-- /nav -->

# Vectors: representing meaning with numbers

## What you will learn

- What a vector is, and how it describes a real thing with numbers.
- The dot product and length, worked out by hand.
- Measuring how similar two words are by the angle between them.

## The problem

A computer knows that 7 is close to 8, but not that "cat" is close to "dog" and far from "plane". If we give each word a single number, closeness is a coincidence. We need a representation in which things with similar meaning have similar numbers, and then a way to measure that closeness.

## An everyday example

You describe films to a friend with three numbers from 0 to 10: how much comedy, action and romance each contains. A film with $(9, 1, 3)$ is a comedy, another with $(8, 2, 4)$ is similar, and a third with $(0, 10, 1)$ is completely different. You have not seen the films, yet you know which are alike from the numbers alone. Recommendation systems work this way.

## The idea in a picture

```mermaid
flowchart LR
    W1["cat"] --> V1["[0.9, 0.8, 0.1]"]
    W2["dog"] --> V2["[0.8, 0.9, 0.1]"]
    W3["plane"] --> V3["[0.1, 0.0, 0.9]"]
    V1 --> S1{"small angle"}
    V2 --> S1
    V2 --> S2{"large angle"}
    V3 --> S2
```

## Explanation

**A vector** is an ordered list of numbers. You can see it in two ways: as a point in space, or as an arrow from zero to that point. The count of numbers is its **dimension**. We can draw two or three dimensions. Word vectors in modern models have hundreds or thousands, and the calculation is the same.

**The basic operations** work item by item. Adding $(1,2)+(3,1)=(4,3)$ places one arrow after another. Multiplying by a number, $2\cdot(1,2)=(2,4)$, stretches the arrow without changing its direction.

**The dot product** is the most important operation in deep learning. Multiply each pair of matching numbers and add the results:

$$a \cdot b = a_1 b_1 + a_2 b_2 + \dots + a_n b_n$$

The result is large and positive if the arrows point the same way, zero if they are perpendicular, and negative if they are opposite. Think of it as a score of agreement. A neuron itself is a dot product between inputs and weights, plus a bias. The attention mechanism in transformers is a dot product between one word and another.

**The length (norm)** comes from the Pythagorean theorem: $\|a\| = \sqrt{a_1^2 + a_2^2 + \dots}$, the square root of the vector's dot product with itself.

**Cosine similarity.** The trouble with the dot product is that a long vector scores high merely because it is long. Dividing by both lengths leaves only the effect of direction, and the result is always between $-1$ and $1$:

$$\cos(a, b) = \frac{a \cdot b}{\|a\| \, \|b\|}$$

**Where do the numbers for words come from?** Nobody writes them. The model starts with random numbers and adjusts them during training, so words that appear in similar contexts move closer together. Unlike in the film example, each dimension usually has no clear meaning such as "size" or "speed".

## Work it out by hand

For the vectors $a = (3, 4)$ and $b = (4, 3)$:

1. Dot product: $3\times4 + 4\times3 = 24$.
2. Lengths: $\sqrt{9+16} = 5$ and $\sqrt{16+9} = 5$.
3. Similarity: $24 / (5 \times 5) = 0.96$, so the directions are very close.

## Try it in code

We build a tiny search engine that works by meaning. We wrote these numbers by hand for illustration, and the dimensions are animal, pet and machine:

```python
import numpy as np

vectors = {
    "cat":   np.array([0.9, 0.8, 0.1]),
    "dog":   np.array([0.8, 0.9, 0.1]),
    "lion":  np.array([0.9, 0.1, 0.0]),
    "plane": np.array([0.1, 0.0, 0.9]),
    "car":   np.array([0.0, 0.1, 0.8]),
}

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

assert abs(cosine(np.array([3, 4]), np.array([4, 3])) - 0.96) < 1e-12

def nearest(word):
    others = [(cosine(vectors[word], v), name) for name, v in vectors.items() if name != word]
    return [(name, round(float(score), 3)) for score, name in sorted(others, reverse=True)]

print("cat  :", nearest("cat"))
print("plane:", nearest("plane"))

big_cat = 10 * vectors["cat"]
print("dot  :", round(float(vectors["cat"] @ vectors["dog"]), 2), round(float(big_cat @ vectors["dog"]), 2))
print("cos  :", round(float(cosine(vectors["cat"], vectors["dog"])), 3), round(float(cosine(big_cat, vectors["dog"])), 3))
```

```text
cat  : [('dog', 0.993), ('lion', 0.813), ('plane', 0.165), ('car', 0.164)]
plane: [('car', 0.986), ('cat', 0.165), ('dog', 0.155), ('lion', 0.11)]
dot  : 1.45 14.5
cos  : 0.993 0.993
```

The last two lines show the difference: we made the cat vector ten times larger, the dot product grew with it, and the cosine similarity did not change. This is the idea behind semantic search and RAG systems: turn the question into a vector, then find the texts nearest to it.

## Common mistakes

- **Comparing vectors from two different models.** Each model has its own space, and comparing across them is meaningless.
- **Mixing up the dot product with item-by-item multiplication.** The first gives one number, the second gives a vector.
- **Thinking high similarity means the same meaning.** "Hot" and "cold" are often close because they appear in similar contexts.
- **Dividing by a length of zero.** A vector of zeros has no direction, so check for that case.

## Exercises

**1.** Compute the dot product of $(1, 0, 2)$ and $(3, 5, -1)$ and interpret the result.

<details>
<summary>Solution</summary>

$3 + 0 - 2 = 1$. It is positive and small, so the directions agree slightly.

</details>

**2.** What is the cosine similarity of $(1, 0)$ and $(0, 1)$? And of $(1, 2)$ and $(-1, -2)$?

<details>
<summary>Solution</summary>

The first is 0, because they are perpendicular. The second is $-1$, because they are exactly opposite.

</details>

**3.** Add "robot dog" to the dictionary with numbers you choose. Which words are nearest, and is the result sensible?

<details>
<summary>Solution</summary>

There is no single answer. For example, $(0.3, 0.7, 0.8)$ is nearest to `car`, then `plane`, then `dog`. The result depends on your numbers, which shows why we let training choose them from data.

</details>

## Summary

- A vector is a list of numbers describing something, both a point and an arrow.
- The dot product measures agreement and is the basis of neurons and attention.
- Cosine similarity measures direction and ignores length.
- A model learns word vectors from context.

## References

1. 3Blue1Brown, [Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra)
2. Mikolov et al. (2013), [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
3. Deisenroth, Faisal, Ong, [Mathematics for Machine Learning](https://mml-book.github.io/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/02-vectors.md) · [Previous: Functions and graphs: the language of models](../03-mathematics/01-functions-and-graphs.md) · [Next: Matrices and matrix multiplication](../03-mathematics/03-matrices.md)
<!-- /nav -->
