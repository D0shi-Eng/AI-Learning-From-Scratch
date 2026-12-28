<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/02-self-attention.md) · [Previous: Why did we need attention?](../10-transformers/01-why-attention.md) · [Next: Multi-head attention](../10-transformers/03-multi-head-attention.md)
<!-- /nav -->

# Self-attention by hand

## What you will learn

- Query, key and value: where they come from and what they mean.
- Computing self-attention by hand on three words, step by step.
- Why we divide by the square root of the dimension.

## The problem

We said each position "asks" and chooses. But what are these questions in numbers? The attention equation is one line, $\text{softmax}(QK^\top / \sqrt{d})\,V$, and it is the heart of every modern language model. Whoever understands it by hand calculation understands half of the transformer. We compute it on a three-word sentence with small vectors.

## An everyday example

Searching a digital library: you type a question (the query), each book has a short description (the key), and the engine compares your question with every description. But you do not want the description, you want the book's content (the value). The difference from ordinary search: instead of taking the single best book, you take a mixture of all books in proportion to their similarity.

## The idea in a picture

```mermaid
flowchart LR
    X["Word representations X"] --> Q["Q = X·W_Q"]
    X --> K["K = X·W_K"]
    X --> V["V = X·W_V"]
    Q --> S["Scores Q·Kᵀ / √d"]
    K --> S
    S --> P["softmax"]
    P --> O["Output = weights · V"]
    V --> O
```

## Explanation

**Three projections.** Each word has a representation $x$. We multiply it by three learned matrices to get three vectors: the query $q = x W_Q$, "what am I looking for?"; the key $k = x W_K$, "what do I show to whoever searches?"; and the value $v = x W_V$, "what do I give if someone picks me?". Separating key and value lets a word be found by one property and hand over another.

**Scores and weights.** The score of word $i$ toward word $j$ is $q_i \cdot k_j$. We collect all scores in the matrix $QK^\top$ of size (length × length). We divide by $\sqrt{d}$, then apply softmax to each row so it sums to one. Row $i$ says how much word $i$ attends to each word.

**Why $\sqrt{d}$?** If the elements of $q$ and $k$ are random with variance 1, their dot product is a sum of $d$ terms, with variance $d$. With $d = 64$, scores have a standard deviation of 8, and softmax on numbers that large gives one to a single word and zeros to the rest, so the gradient almost stops. Dividing by $\sqrt{d}$ brings the deviation back to 1.

**Self-attention.** "Self" because queries, keys and values all come from the same sentence: the sentence looks at itself. In early translation, attention was "cross": the translation's words looked at the source's words. The output for each word is a new representation that mixes information from the words it attended to.

## Work it out by hand

Two words with $d = 2$. The first word's query is $q = [1, 0]$, and the keys are $k_1 = [1, 0]$ and $k_2 = [0, 1]$. The scores are $1$ and $0$, and after dividing by $\sqrt{2}$: $0.71$ and $0$. Softmax: $e^{0.71} = 2.03$, so the weights are $2.03 / 3.03 = 0.67$ and $0.33$. If the values are $v_1 = [10, 0]$ and $v_2 = [0, 10]$, the output is $0.67 \times [10, 0] + 0.33 \times [0, 10] = [6.7, 3.3]$.

## Try it in code

```python
import numpy as np

np.set_printoptions(precision=2, suppress=True)
words = ["the", "cat", "sat"]
X = np.array([[1.0, 0.0, 0.0, 1.0],          # a simple representation per word
              [0.0, 1.0, 1.0, 0.0],
              [0.0, 1.0, 0.0, 1.0]])
W_Q = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
W_K = np.array([[0, 1], [1, 0], [1, 1], [0, 0.5]], dtype=float)
W_V = np.array([[1, 0], [0, 2], [1, 0], [0, 1]], dtype=float)

Q, K, V = X @ W_Q, X @ W_K, X @ W_V
d = Q.shape[1]
scores = Q @ K.T / np.sqrt(d)
weights = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
output = weights @ V
print("Q =\n", Q, "\nK =\n", K)
print("scores =\n", scores)
print("weights (each row sums to 1) =\n", weights, "\nrow sums:", weights.sum(axis=1))
for word, row in zip(words, weights):
    print(f"'{word}' attends most to '{words[row.argmax()]}'")
print("output =\n", output)

rng = np.random.default_rng(0)
q, k = rng.standard_normal((2, 10000, 64))
dots = (q * k).sum(axis=1)
print(f"dot product std with d=64: {dots.std():.1f} raw, {(dots / 8).std():.1f} after dividing by sqrt(64)")
big = np.array([8.0, 0.0, -8.0])
print("softmax of [8, 0, -8]:", np.exp(big) / np.exp(big).sum(), " of the same / 8:", np.exp(big / 8) / np.exp(big / 8).sum())
```

```text
Q =
 [[1. 1.]
 [1. 1.]
 [0. 2.]]
K =
 [[0.  1.5]
 [2.  1. ]
 [1.  0.5]]
scores =
 [[1.06 2.12 1.06]
 [1.06 2.12 1.06]
 [2.12 1.41 0.71]]
weights (each row sums to 1) =
 [[0.2  0.59 0.2 ]
 [0.2  0.59 0.2 ]
 [0.58 0.28 0.14]]
row sums: [1. 1. 1.]
'the' attends most to 'cat'
'cat' attends most to 'cat'
'sat' attends most to 'the'
output =
 [[0.8  2.  ]
 [0.8  2.  ]
 [0.86 1.56]]
dot product std with d=64: 8.1 raw, 1.0 after dividing by sqrt(64)
softmax of [8, 0, -8]: [1. 0. 0.]  of the same / 8: [0.67 0.24 0.09]
```

Each row of weights sums to one, and each word's output is a mixture of values. The last part measures the reason for the division: the dot product's deviation with 64 dimensions is about 8, and dividing brings it back to about 1. Softmax on scores of size 8 gives almost all the weight to one element, while after dividing the weights are graded and the gradient flows.

## Common mistakes

- **Softmax over columns instead of rows.** Each row (each asking word) must sum to one.
- **Forgetting to divide by $\sqrt{d}$.** Softmax saturates and learning stops.
- **Computing $e^x$ for large scores directly.** Subtract the row's maximum first to avoid overflow; PyTorch does this.
- **Mixing up key and value.** The key decides who is picked, the value is what gets carried.
- **Thinking $W_Q$, $W_K$ and $W_V$ are fixed.** They are weights the model learns.

## Exercises

**1.** What is the size of the score matrix for a 256-token sentence?

<details>
<summary>Solution</summary>

$256 \times 256 = 65{,}536$ scores per attention head.

</details>

**2.** Compute the two attention weights for scores $2$ and $0$ after dividing by $\sqrt{4}$.

<details>
<summary>Solution</summary>

They become $1$ and $0$, $e^1 = 2.72$, so the weights are $2.72 / 3.72 = 0.73$ and $0.27$.

</details>

**3.** If all keys are equal, what is the output?

<details>
<summary>Solution</summary>

All scores in the row are equal, so the weights are uniform, and the output is simply the mean of the values.

</details>

## Summary

- Each word makes a query, a key and a value with three learned matrices.
- The weights are $\text{softmax}(QK^\top / \sqrt{d})$, one row per word summing to one.
- The output is a weighted average of the values.
- Dividing by $\sqrt{d}$ prevents softmax saturation, and we measured it.

## References

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Luong, Pham & Manning (2015), [Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025)
3. Jurafsky & Martin, [Speech and Language Processing, 3rd ed. draft](https://web.stanford.edu/~jurafsky/slp3/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/10-transformers/02-self-attention.md) · [Previous: Why did we need attention?](../10-transformers/01-why-attention.md) · [Next: Multi-head attention](../10-transformers/03-multi-head-attention.md)
<!-- /nav -->
