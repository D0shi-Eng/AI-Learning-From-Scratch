<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/06-chunking-and-reranking.md) · [Previous: RAG from scratch](../21-prompting-and-rag/05-rag-from-scratch.md) · [Next: Evaluating RAG](../21-prompting-and-rag/07-evaluating-rag.md)
<!-- /nav -->

# Chunking and reranking

## What you will learn

- How chunk size changes retrieval quality, measured on real questions.
- BM25: keyword search that is still strong, and hybrid search that combines it with vectors.
- Reranking: why it can spoil results if it is not measured.

## The problem

We built RAG in the previous lesson with chunks of 200 words. Why 200? If a chunk were one sentence, the idea might break off. If it were a whole lesson, many topics would mix in one vector. And is TF-IDF the best ranking method? Names like "LoRA" and "BPE" are caught precisely by keyword search, and synonyms by meaning search. Many questions, and one answer: measure.

## An everyday example

Cutting up a cookbook: if you cut it into separate sentences, you may find "add two spoons" without knowing two spoons of what. If you make the whole book one chunk, every recipe "resembles" every question a little. The right size is one recipe: a complete idea and a single topic. And a small overlap between chunks ensures a step is not split between two chunks.

## The idea in a picture

```mermaid
flowchart TB
    Q["Question"] --> B["BM25: keywords"]
    Q --> T["Vectors: meaning"]
    B --> F["Fuse the two rankings (RRF)"]
    T --> F
    F --> R["Rerank the top 20"]
    R --> K["Best chunks for the prompt"]
```

## Explanation

**Chunk size and overlap.** A small chunk is precise in topic but poor in context: the question's words may be spread over two chunks. A large chunk is rich in context but mixes topics, weakening the similarity score and filling the prompt with unneeded text. Overlap (here a quarter of the chunk size) repeats the end of each chunk at the start of the next, so every idea appears whole in at least one chunk. There is no theoretically correct size; it is chosen by measuring on questions like your users' questions.

**BM25.** A keyword search algorithm from the 1990s, still the basis of many search engines. It has three ideas: a rare word matters more (like TF-IDF), repeating a word in the text helps but with saturation (the tenth adds less than the first), and a long text is not rewarded for its length. BM25 is excellent at names, terms and numbers, and weak at synonyms.

**Hybrid search.** We rank both ways, then fuse the two rankings with "reciprocal rank fusion" (RRF): each chunk gets $\sum 1 / (60 + \text{its rank})$ from each list. The scores need not be on one scale; the rank alone is enough. A chunk that came second in both lists beats one that came first in one and is absent from the other.

**Reranking.** The first search is fast but approximate. So we take the top 20 chunks and reorder them with a slower, more precise method. In real systems the reranker is a "cross-encoder" model that reads the question and the chunk together, trained on millions of pairs. Here we try a simple hand-made reranker: it rewards a chunk containing the question's rare words and their consecutive pairs. And we will see whether it really helps.

## Work it out by hand

A chunk ranked second in BM25 and fifth in vectors: $1/62 + 1/65 = 0.0161 + 0.0154 = 0.0315$. A chunk ranked first in BM25 and absent from vectors: $1/61 = 0.0164$. The first wins by far: agreement between two methods is a stronger signal than one method's lead.

## Try it in code

```python
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from labs.rag import BM25, course_chunks, score_rankings, words

def index(size):
    pieces = course_chunks(size)                                # overlap of a quarter of the size
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    return pieces, BM25([p for _, p in pieces]), vectorizer, vectorizer.fit_transform([p for _, p in pieces])

def show(name, metrics):
    print(f"{name:24} hit@1 {metrics['hit@1']:.2f}   hit@5 {metrics['hit@5']:.2f}   MRR {metrics['MRR']:.2f}")

for size in (50, 200, 800, 100000):
    pieces, bm25, _, _ = index(size)
    show(f"BM25, chunks of {size if size < 100000 else 'a lesson'}", score_rankings(lambda q: [pieces[i][0] for i, _ in bm25.search(q, 50)]))

pieces, bm25, vectorizer, matrix = index(200)
keyword = lambda q: [i for i, _ in bm25.search(q, 50)]
meaning = lambda q: list(np.argsort(-(matrix @ vectorizer.transform([q]).T).toarray()[:, 0])[:50])

def hybrid(q):
    fused = {}
    for ranking in (keyword(q), meaning(q)):
        for rank, i in enumerate(ranking, 1):
            fused[i] = fused.get(i, 0) + 1 / (60 + rank)        # the rank alone, not the score
    return sorted(fused, key=fused.get, reverse=True)

def rerank(q, ranking):
    terms = [w for w in words(q) if w not in ENGLISH_STOP_WORDS]
    def score(i):
        text = " ".join(words(pieces[i][1]))
        rare = sum(bm25.idf.get(t, 0) for t in set(terms) if f" {t} " in f" {text} ")
        return rare + 2 * sum(f"{a} {b}" in text for a, b in zip(terms, terms[1:]))
    return sorted(ranking[:20], key=score, reverse=True) + ranking[20:]

keys = lambda f: (lambda q: [pieces[i][0] for i in f(q)])
print()
show("BM25 (keywords)", score_rankings(keys(keyword)))
show("TF-IDF (vectors)", score_rankings(keys(meaning)))
show("hybrid (RRF)", score_rankings(keys(hybrid)))
show("hybrid + hand reranker", score_rankings(keys(lambda q: rerank(q, hybrid(q)))))
```

```text
BM25, chunks of 50       hit@1 0.40   hit@5 0.85   MRR 0.60
BM25, chunks of 200      hit@1 0.50   hit@5 0.95   MRR 0.67
BM25, chunks of 800      hit@1 0.50   hit@5 0.90   MRR 0.67
BM25, chunks of a lesson hit@1 0.55   hit@5 0.85   MRR 0.69

BM25 (keywords)          hit@1 0.50   hit@5 0.95   MRR 0.67
TF-IDF (vectors)         hit@1 0.65   hit@5 0.90   MRR 0.76
hybrid (RRF)             hit@1 0.55   hit@5 0.90   MRR 0.68
hybrid + hand reranker   hit@1 0.45   hit@5 0.85   MRR 0.60
```

The results on 20 questions phrased differently from the lesson text. Very small chunks (50 words) are the worst at hit@1 and MRR, because the idea is spread over many chunks. A whole lesson comes close to medium chunks in MRR: it hits first place more often, but misses the answer in the top five more often. And its practical price is high: three whole lessons fill the prompt with thousands of words, most unrelated to the question. So medium chunks remain the best choice. Among the ranking methods, TF-IDF vectors were best on our questions, and hybrid fusion fell between the two. Fusion does not always win; it helps when each method errs on different questions. Our hand reranker, however, **spoiled** the results: a rule that seems logical ("reward rare words") did not survive measurement. This is why real rerankers are trained on huge data, and why no part is added to the system without measuring it. And remember: with 20 questions each question is worth 0.05, so differences of one or two questions may be luck (module 18).

## Common mistakes

- **Choosing chunk size without measuring.** The right size depends on the documents and questions.
- **Chunks without overlap.** Ideas split between two chunks.
- **Relying on vectors alone.** Exact names and numbers get lost; add BM25.
- **Adding a reranker without measuring.** It may spoil results, as we saw.
- **Judging with a small question set.** Small differences may be luck.

## Exercises

**1.** A chunk ranked first in both lists. What is its RRF score?

<details>
<summary>Solution</summary>

$2/61 = 0.0328$.

</details>

**2.** A 450-word text, chunks of 200 with an overlap of 50. How many chunks?

<details>
<summary>Solution</summary>

The step is 150, and the starts are 0, 150 and 300: three chunks.

</details>

**3.** Why does BM25 catch the word "LoRA" better than general meaning vectors?

<details>
<summary>Solution</summary>

Because it matches the rare word literally and gives it a large weight, while a general embedding model may not know the term.

</details>

## Summary

- We measured: very small chunks are worst; a whole lesson is close to medium chunks but fills the prompt.
- BM25 is strong at exact words, vectors at meaning, and fusion does not always win.
- RRF fuses by rank, not by score.
- A logical-looking hand reranker spoiled the results; every part is measured before it is added.

## References

1. Robertson & Zaragoza (2009), [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
2. Cormack, Clarke & Büttcher (2009), [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114)
3. Nogueira & Cho (2019), [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/06-chunking-and-reranking.md) · [Previous: RAG from scratch](../21-prompting-and-rag/05-rag-from-scratch.md) · [Next: Evaluating RAG](../21-prompting-and-rag/07-evaluating-rag.md)
<!-- /nav -->
