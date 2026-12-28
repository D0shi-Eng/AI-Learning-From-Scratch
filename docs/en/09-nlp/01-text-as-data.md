<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/01-text-as-data.md) · [Previous: Vision Transformers](../08-computer-vision/08-vision-transformers.md) · [Next: What makes Arabic special](../09-nlp/02-arabic-nlp.md)
<!-- /nav -->

# Text as data

## What you will learn

- How we turn text into numbers: the vocabulary, one-hot encoding and bag of words.
- TF-IDF weighting, and why rare words matter more.
- Searching documents with cosine similarity.

## The problem

A model multiplies numbers by weights, and text is letters. Before any language AI, we must decide how "the cat eats fish" becomes numbers. The first methods are very simple, yet they still work in search engines and fast classification, and understanding them explains why we later needed embeddings and transformers.

## An everyday example

A librarian indexing books: each book has a card listing its important words and how often they appear. When you ask about "training neural networks", she looks for cards where these words recur, and ignores words like "in" and "of" because they are in every book.

## The idea in a picture

```mermaid
flowchart LR
    T["\"the cat eats fish\""] --> V["Vocabulary: a number per word"]
    V --> B["Bag of words: count of each word"]
    B --> W["TF-IDF: more weight to rare words"]
    W --> S["Cosine: document similarity"]
```

## Explanation

**The vocabulary.** We collect all the different words in the data and give each a number. A word's one-hot encoding is a vector as long as the vocabulary, all zeros except a one at its position. The problem: every two words are orthogonal, so "cat" is as far from "kitten" as from "aeroplane".

**Bag of words.** We represent a document by the count of each word in it, ignoring order. "The dog bit the man" and "the man bit the dog" have the same representation. It loses meaning tied to order, but it is enough to tell what a document is about.

**TF-IDF.** Common words such as "in" appear everywhere, so they distinguish nothing. We multiply a word's frequency in the document (TF) by its rarity across documents (IDF): $\text{idf}(w) = \log(N / \text{df}(w))$, where $N$ is the number of documents and $\text{df}$ the number containing the word. A word in every document gets weight zero.

**Similarity.** We measure how similar two documents are by the cosine of the angle between their vectors: the dot product divided by the product of the lengths. It is 1 for the same direction and 0 when no word is shared. Length does not matter, so a long document does not win just for being long.

## Work it out by hand

Three documents. The word "network" appears in one: $\text{idf} = \log(3/1) = 1.10$. The word "in" appears in all three: $\log(3/3) = 0$. If "network" appears twice in the first document, its weight there is $2 \times 1.10 = 2.20$, while "in" weighs zero however often it repeats.

## Try it in code

```python
import math
from collections import Counter

documents = [
    "the network learns weights from data",
    "the cat sleeps in the sun",
    "we train the network on data in batches",
    "the cat chases the mouse in the garden",
]
tokenised = [d.split() for d in documents]
vocabulary = sorted({w for words in tokenised for w in words})
print("vocabulary size:", len(vocabulary))
one_hot = [int(w == "cat") for w in vocabulary]
print("one-hot of 'cat' has", sum(one_hot), "one and", len(one_hot) - 1, "zeros")

N = len(documents)
df = Counter(w for words in tokenised for w in set(words))
idf = {w: math.log(N / df[w]) for w in vocabulary}
print("idf: the =", round(idf["the"], 2), " in =", round(idf["in"], 2), " network =", round(idf["network"], 2), " mouse =", round(idf["mouse"], 2))

def vector(words):
    counts = Counter(words)
    return [counts[w] * idf[w] for w in vocabulary]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0

vectors = [vector(words) for words in tokenised]
query = vector("train a network".split())
ranked = sorted(range(N), key=lambda i: -cosine(query, vectors[i]))
for i in ranked:
    print(f"{cosine(query, vectors[i]):.2f}  {documents[i]}")
print("word order ignored:", Counter("the dog bit the man".split()) == Counter("the man bit the dog".split()))
```

```text
vocabulary size: 17
one-hot of 'cat' has 1 one and 16 zeros
idf: the = 0.0  in = 0.29  network = 0.69  mouse = 1.39
0.52  we train the network on data in batches
0.12  the network learns weights from data
0.00  the cat sleeps in the sun
0.00  the cat chases the mouse in the garden
word order ignored: True
```

"the" and "in" weigh zero or near zero because they are in almost every document. The search for "train a network" put the document with both words first, then the other network document, and the two cat documents last at zero. Note that "a" is not in the vocabulary, so it had no effect.

## Common mistakes

- **Building the vocabulary from test data.** New words must be treated as unknown.
- **Forgetting to lowercase English.** "The" and "the" become two words.
- **Comparing vectors with Euclidean distance.** A long document drifts away just for its length.
- **Thinking bag of words understands meaning.** "not good" and "good" share a word.
- **A vocabulary of millions of words.** Drop the very rare ones or use units smaller than a word.

## Exercises

**1.** A thousand documents, and the word is in ten. What is the idf?

<details>
<summary>Solution</summary>

$\log(1000/10) = \log 100 = 4.61$.

</details>

**2.** Compute the cosine between $[1, 1, 0]$ and $[1, 0, 1]$.

<details>
<summary>Solution</summary>

The dot product is 1 and both lengths are $\sqrt{2}$, so the result is $1/2 = 0.5$.

</details>

**3.** Why is one-hot encoding not enough to capture meaning?

<details>
<summary>Solution</summary>

Because every two words in it are orthogonal and equally distant, so it cannot know that "cat" and "kitten" are close. Embeddings solve this.

</details>

## Summary

- The vocabulary gives each word a number, and one-hot is a vector with a single one.
- Bag of words counts words and ignores order.
- TF-IDF raises the weight of rare, distinctive words.
- Cosine measures similarity regardless of length.

## References

1. Sparck Jones (1972), [A statistical interpretation of term specificity and its application in retrieval](https://doi.org/10.1108/eb026526)
2. Manning, Raghavan & Schütze (2008), [Introduction to Information Retrieval](https://doi.org/10.1017/CBO9780511809071)
3. Jurafsky & Martin, [Speech and Language Processing, 3rd ed. draft](https://web.stanford.edu/~jurafsky/slp3/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/01-text-as-data.md) · [Previous: Vision Transformers](../08-computer-vision/08-vision-transformers.md) · [Next: What makes Arabic special](../09-nlp/02-arabic-nlp.md)
<!-- /nav -->
