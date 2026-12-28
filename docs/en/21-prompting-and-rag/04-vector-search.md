<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/04-vector-search.md) · [Previous: Structured output](../21-prompting-and-rag/03-structured-output.md) · [Next: RAG from scratch](../21-prompting-and-rag/05-rag-from-scratch.md)
<!-- /nav -->

# Vector search

## What you will learn

- How we turn texts into vectors that bring similar meanings close.
- Cosine similarity, and exhaustive nearest-neighbour search.
- Approximate search with clusters: we scan a small part and lose a little accuracy.

## The problem

You have a million documents, and a user asks "how do I recover my password?". The right document is titled "resetting your login credentials" and never contains the word "recover". Keyword search fails. We need search by meaning. And with a million documents, comparing the question with every one every time is slow. We need search by meaning, and fast.

## An everyday example

In a big library, books are arranged by subject: cookbooks together, astronomy books together. When you look for a book about stars, you go straight to the astronomy shelf, without passing every shelf. Vectors place each text at a "location" according to its meaning, and approximate search visits only the nearby shelves.

## The idea in a picture

```mermaid
flowchart LR
    Q["Question"] --> E["Embedding model"]
    E --> V["Question vector"]
    V --> C["Nearest cluster centres"]
    C --> S["Compare inside these clusters only"]
    S --> R["Nearest k documents"]
```

## Explanation

**Embedding.** An embedding model turns text into a vector of hundreds of numbers, and it was trained so that the vectors of texts similar in meaning are close to each other, even if their words differ. We saw the same idea with word embeddings in module 09, and with CLIP in module 14 where an image comes close to its description. We compute each document's vector once and store it, then compute the question's vector at each search.

**Cosine.** We measure similarity by the cosine of the angle between two vectors: the dot product divided by the product of the lengths. A value of 1 means the same direction, and 0 means unrelated. If we normalise all vectors to length 1 in advance, the cosine becomes just a dot product, which is very fast on matrices.

**Exhaustive search.** The simplest method: compare the question with every vector, sort, and take the top k. This is exactly accurate and enough up to tens of thousands of documents. But its cost grows with the number of documents: a million documents means a million dot products per question.

**Approximate search with clusters (IVF).** We split the vectors into clusters in advance with the k-means algorithm (module 05). At search time we find the cluster centres nearest the question and compare only inside those clusters. If we scan 5 of 100 clusters, we compare about 5% of the documents. The price: sometimes one of the true nearest neighbours is in a cluster we did not scan. We measure this with "recall at k": how many of the true nearest k did we find? Modern vector databases use this idea, or graph-based methods such as HNSW.

## Work it out by hand

Two normalised vectors: $a = (0.6, 0.8)$ and $b = (0.8, 0.6)$. The cosine is $0.6 \times 0.8 + 0.8 \times 0.6 = 0.96$: very similar. And $c = (0.8, -0.6)$ with $a$: $0.48 - 0.48 = 0$: unrelated. And with 20,000 documents in 100 clusters, scanning 5 clusters means about $20000 \times 5 / 100 = 1000$ comparisons instead of 20,000.

## Try it in code

```python
import numpy as np

def normalise(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

a, b, c = normalise(np.array([[0.6, 0.8], [0.8, 0.6], [0.8, -0.6]]))
print(f"cosine(a, b) = {a @ b:.2f}, cosine(a, c) = {abs(a @ c):.2f}")

rng = np.random.default_rng(0)
topics = rng.normal(size=(300, 64))                             # 300 topics; each document is near one
docs = normalise(topics[rng.integers(0, 300, 20000)] + 1.2 * rng.normal(size=(20000, 64)))
queries = normalise(topics[rng.integers(0, 300, 200)] + 1.2 * rng.normal(size=(200, 64)))

def exact(query, k=10):
    return np.argsort(-(docs @ query))[:k]                      # compare with every document

centres = docs[rng.choice(len(docs), 100, replace=False)]
for _ in range(10):                                             # simple k-means: assign then update the centres
    owner = np.argmax(docs @ centres.T, axis=1)
    centres = normalise(np.array([docs[owner == j].mean(0) for j in range(100)]))
owner = np.argmax(docs @ centres.T, axis=1)
lists = [np.flatnonzero(owner == j) for j in range(100)]

def approximate(query, probes, k=10):
    nearest = np.argsort(-(centres @ query))[:probes]           # only the nearest clusters
    candidates = np.concatenate([lists[j] for j in nearest])
    return candidates[np.argsort(-(docs[candidates] @ query))[:k]], len(candidates)

for probes in (1, 5, 20):
    recall, scanned = [], []
    for q in queries:
        found, n = approximate(q, probes)
        recall.append(len(set(found) & set(exact(q))) / 10)
        scanned.append(n / len(docs))
    print(f"scan {probes:2} of 100 clusters: compared {np.mean(scanned):.0%} of documents, recall@10 = {np.mean(recall):.2f}")
```

```text
cosine(a, b) = 0.96, cosine(a, c) = 0.00
scan  1 of 100 clusters: compared 1% of documents, recall@10 = 0.66
scan  5 of 100 clusters: compared 5% of documents, recall@10 = 0.81
scan 20 of 100 clusters: compared 20% of documents, recall@10 = 0.93
```

The hand calculation matches. And in the approximate search: scanning one cluster compares 1% of the documents and finds only two thirds of the nearest neighbours. Scanning 20 clusters compares a fifth of the documents and finds over 90% of them. Every gain in accuracy costs more comparisons, and the last ten percent is the most expensive. This is the basic trade-off in vector search: we choose the balance point between speed and accuracy for the application.

## Common mistakes

- **Comparing vectors from two different embedding models.** The spaces differ; use the same model for documents and questions.
- **Forgetting to normalise.** The dot product rewards long vectors.
- **Approximate search without measuring recall.** You may lose important results without knowing.
- **A complex index for a small number of documents.** Exhaustive search is enough for tens of thousands.
- **Relying on meaning alone.** Exact numbers and names are caught better by keyword search (lesson 06).

## Exercises

**1.** What is the cosine between $(1, 0)$ and $(0.6, 0.8)$?

<details>
<summary>Solution</summary>

$0.6$.

</details>

**2.** A million documents in 1,000 clusters, and we scan 10. About how many comparisons?

<details>
<summary>Solution</summary>

$1000000 \times 10 / 1000 = 10000$, plus 1,000 comparisons with the centres.

</details>

**3.** The approximate search found 8 of the true nearest 10. What is the recall?

<details>
<summary>Solution</summary>

$0.8$.

</details>

## Summary

- Embedding turns text into a vector, and similar meanings come close.
- Cosine after normalising is a dot product.
- Exhaustive search is exact; approximate search scans a small part.
- We measured: recall rose from 0.66 to 0.93 as comparisons grew from 1% to 20%.

## References

1. Jégou, Douze & Schmid (2011), [Product Quantization for Nearest Neighbor Search](https://doi.org/10.1109/TPAMI.2010.57)
2. Malkov & Yashunin (2016), [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320)
3. Reimers & Gurevych (2019), [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/04-vector-search.md) · [Previous: Structured output](../21-prompting-and-rag/03-structured-output.md) · [Next: RAG from scratch](../21-prompting-and-rag/05-rag-from-scratch.md)
<!-- /nav -->
