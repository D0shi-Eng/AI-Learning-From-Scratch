<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/05-embeddings.md) · [Previous: Build BPE from scratch](../09-nlp/04-bpe-from-scratch.md) · [Next: N-gram language models](../09-nlp/06-ngram-models.md)
<!-- /nav -->

# Embeddings: meaning as position

## What you will learn

- An embedding: each word a point in space, with similar words close together.
- "You shall know a word by the company it keeps": building embeddings from co-occurrence.
- What the embedding layer of our trained model learned.

## The problem

In one-hot encoding, every two words are the same distance apart. "Cairo" is as far from "Baghdad" as from "orange". The model cannot generalise: what it learned about "cat" does not help with "kitten". We want a representation where words close in meaning are close in numbers, so the model generalises from a word to its neighbours.

## An everyday example

A city map: restaurants cluster on one street, schools in one district, hospitals near each other. No law decided it; similar things gathered because they serve the same needs. An embedding is a map of words, and words that appear in the same situations end up neighbours.

## The idea in a picture

```mermaid
flowchart TB
    C["Lots of text"] --> M["Who neighbours whom? co-occurrence table"]
    M --> R["Compress to a few dimensions"]
    R --> E["A vector per word"]
    E --> S["cat ≈ dog, rice ≈ bread"]
```

## Explanation

**The distributional hypothesis.** Words that appear in similar contexts have similar meanings. "The cat eats fish" and "the dog eats meat": cat and dog appear before "eats", fish and meat after it. If we collect, for each word, the words that neighbour it, that collection becomes a description of its meaning.

**From counts to vectors.** We build a table: a row per word, a column per context word, and each cell counts how often they neighbour each other in a small window. Raw counts are dominated by common words, so we turn them into PPMI: how much more often they co-occur than chance predicts. Then we compress the table with singular value decomposition (SVD) to a few dimensions. Each compressed row is the word's embedding.

**Learning instead of counting.** Word2Vec (2013) learns embeddings directly: a small network predicts neighbouring words from a word. Modern language models start with an embedding layer: a table with one row per token, which the model learns along with all other weights while predicting the next token. The result is similar: words close in usage end up close in space.

## Work it out by hand

PPMI for two words: in 1000 neighbouring pairs, "cat" is in 50 and "eats" in 40, and they appear together 10 times. By chance we expect $1000 \times (50/1000) \times (40/1000) = 2$ times. The ratio is $10/2 = 5$, and $\log 5 = 1.61$, so PPMI is 1.61. If they appeared together only once, $\log(1/2)$ is negative, so PPMI is zero: we keep only positive association.

## Try it in code

```python
import numpy as np

rng = np.random.default_rng(0)
groups = {"animal": ["cat", "dog", "horse", "camel"], "food": ["bread", "rice", "dates", "fish"],
          "city": ["riyadh", "cairo", "paris", "tokyo"], "eat": ["eats", "likes"], "live": ["lives", "works"]}
sentences = []
for _ in range(3000):
    animal = rng.choice(groups["animal"])
    if rng.random() < 0.5:
        sentences.append(f"the {animal} {rng.choice(groups['eat'])} {rng.choice(groups['food'])}")
    else:
        sentences.append(f"the {animal} {rng.choice(groups['live'])} in {rng.choice(groups['city'])}")
print("example sentences:", sentences[:2])

words = sorted({w for s in sentences for w in s.split()})
index = {w: i for i, w in enumerate(words)}
counts = np.zeros((len(words), len(words)))
for s in sentences:
    tokens = s.split()
    for i, w in enumerate(tokens):
        for j in range(max(0, i - 2), min(len(tokens), i + 3)):      # a window of two words each side
            if j != i:
                counts[index[w], index[tokens[j]]] += 1

total = counts.sum()
expected = counts.sum(1, keepdims=True) * counts.sum(0, keepdims=True) / total
with np.errstate(divide="ignore"):
    ppmi = np.maximum(np.log(counts / expected), 0)
U, S, _ = np.linalg.svd(ppmi)
embedding = U[:, :4] * S[:4]
embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)
print(f"{len(words)} words, table {counts.shape}, embeddings {embedding.shape}")
for word in ("cat", "rice", "paris", "eats"):
    similarity = embedding @ embedding[index[word]]
    print(f"{word:6} nearest: {[words[i] for i in np.argsort(-similarity)[1:4]]}")
```

```text
example sentences: ['the camel likes rice', 'the cat eats fish']
18 words, table (18, 18), embeddings (18, 4)
cat    nearest: ['dog', 'camel', 'horse']
rice   nearest: ['dates', 'fish', 'bread']
paris  nearest: ['tokyo', 'cairo', 'riyadh']
eats   nearest: ['likes', 'horse', 'camel']
```

We told the algorithm no groups. From neighbourhood alone, the nearest neighbours of "cat" became animals, of "rice" foods, and of "paris" cities. The verb "eats" has "likes" as neighbour because they appear in the same position, then animals because they always precede it. Now the embedding layer of the ten-million model we trained in module 16, unchanged:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model on the author's machine -->
```python
from pathlib import Path
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
model, _ = load("runs/10m/best.pt", "cpu")
table = model.tokens.weight.detach()
table = table / table.norm(dim=1, keepdim=True)
print("embedding table:", tuple(table.shape))
for word in (" king", " London", " red", " القاهرة"):
    (token,) = tokenizer.encode(word)
    nearest = (table @ table[token]).topk(6).indices[1:].tolist()
    print(f"{word!r:12} -> {[tokenizer.decode([t]) for t in nearest]}")
```

```text
embedding table: (8192, 320)
' king'      -> [' King', ' queen', ' mole', ' rul', ' monarchy']
' London'    -> [' Berlin', ' England', ' Moscow', 'ondon', 'enmark']
' red'       -> [' blue', ' white', ' green', ' Red', ' black']
' القاهرة'   -> [' بغداد', ' ستوكهولم', ' باريس', ' المغرب', ' الرباط']
```

The model was never asked to group capitals or colours. It learned this map as a side effect because it helps predict the next token. "Cairo" neighboured Baghdad, Paris and Rabat, and "red" neighboured the other colours. Some neighbours are word pieces such as "ondon" because the tokenizer sometimes splits a word without its space.

## Common mistakes

- **Comparing embeddings with Euclidean distance without normalising.** Common words have longer vectors.
- **Thinking an embedding understands meaning.** It reflects usage, including the text's biases.
- **Comparing embeddings of two different models directly.** Each model has its own axes.
- **Forgetting a word may split into several tokens.** Its embedding is then not one row.
- **One embedding for a word with several meanings.** "bank" of a river and "bank" for money share one row in the embedding layer; transformers separate them by context.

## Exercises

**1.** Compute PPMI if two words are in 100 and 200 pairs out of 10000 and appear together 4 times.

<details>
<summary>Solution</summary>

Expected $10000 \times 0.01 \times 0.02 = 2$, the ratio is 2, so PPMI is $\log 2 = 0.69$.

</details>

**2.** How many parameters in an embedding layer with a vocabulary of 8192 and width 320?

<details>
<summary>Solution</summary>

$8192 \times 320 = 2{,}621{,}440$, over a quarter of the ten-million model.

</details>

**3.** Why did "eats" neighbour the animals in our experiment?

<details>
<summary>Solution</summary>

Because the window is two words, and "eats" always comes right after an animal, so it shares the same context words with it.

</details>

## Summary

- An embedding is a vector per word, with words close in usage close in space.
- From counts: co-occurrence, then PPMI, then SVD.
- Language models learn the embedding layer while predicting.
- Our model grouped capitals and colours without being asked.

## References

1. Firth (1957), [A synopsis of linguistic theory, 1930–1955](https://cs.brown.edu/courses/csci2952d/readings/lecture1-firth.pdf)
2. Mikolov et al. (2013), [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
3. Pennington, Socher & Manning (2014), [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/05-embeddings.md) · [Previous: Build BPE from scratch](../09-nlp/04-bpe-from-scratch.md) · [Next: N-gram language models](../09-nlp/06-ngram-models.md)
<!-- /nav -->
