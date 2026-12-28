<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/06-ngram-models.md) · [Previous: Embeddings: meaning as position](../09-nlp/05-embeddings.md) · [Next: RNNs and LSTMs](../09-nlp/07-rnn-and-lstm.md)
<!-- /nav -->

# N-gram language models

## What you will learn

- A language model: the probability of the next word.
- N-gram models by counting, smoothing, and perplexity.
- Why counting is not enough: a real comparison with our neural model.

## The problem

A language model answers one question: after this text, what is the probability of each possible word? The simplest way: count. How often did "fish" follow "the cat eats"? This idea ruled for decades in machine translation and speech recognition. But it hits a wall: the longer the context, the more every context becomes new, never seen before.

## An everyday example

A phone keyboard suggests the next word. You type "good" and it suggests "morning", because it saw that sequence a lot. But type an unusual sentence and it suggests something unrelated, because it never saw that sequence.

## The idea in a picture

```mermaid
flowchart TB
    U["Unigram: P(w)"] --> B["Bigram: P(w ∣ previous)"]
    B --> T["Trigram: P(w ∣ two previous)"]
    T -->|"longer context = unseen contexts"| X["Smoothing or a neural model"]
```

## Explanation

**Counting.** A bigram model estimates $P(w_t \mid w_{t-1}) = \text{count}(w_{t-1}, w_t) / \text{count}(w_{t-1})$. A trigram conditions on two words. To generate text, we take the last word, choose the next with these probabilities, and repeat.

**Smoothing.** If we never saw a pair, its count-based probability is zero, and one sentence containing a new pair gets zero probability overall. Add-$k$ smoothing adds $k$ to every count: $(\text{count} + k) / (\text{count}(w_{t-1}) + kV)$, where $V$ is the vocabulary size. Smarter methods exist, such as Kneser-Ney, but the idea is the same: take a little from the seen to give to the unseen.

**Perplexity.** We measure the model by perplexity: $\exp$ of the mean negative log-probability of the correct words in text it has not seen. A perplexity of 100 means the model is as unsure as if choosing among 100 equally likely words. Lower is better.

**The sparsity problem.** With a vocabulary of 8192 tokens, there are 67 million possible pairs and 550 billion triples. Even billions of words cover only a small part. A neural model solves this with embeddings: it generalises from "the cat eats" to "the kitten eats" because their embeddings are close, which counting cannot do.

## Work it out by hand

A small text: "the-cat eats fish. the-cat sleeps. the-dog eats-m". The word "the-cat" appeared twice, followed once by "eats" and once by "sleeps". So $P(\text{eats} \mid \text{the-cat}) = 1/2$. With smoothing $k = 1$ and a 7-word vocabulary: $(1 + 1)/(2 + 7) = 0.22$, and $P(\text{eats-m} \mid \text{the-cat}) = (0 + 1)/9 = 0.11$ instead of zero.

## Try it in code

```python
import math, random
from collections import Counter

text = ("the cat eats fish . the cat sleeps on the mat . the dog eats meat . "
        "the dog sleeps in the garden . a cat likes the sun . the dog likes the cat .")
train = text.split()
test = "the cat eats meat . the dog sleeps on the mat .".split()
vocabulary = sorted(set(train))
V = len(vocabulary)
unigrams, bigrams = Counter(train), Counter(zip(train, train[1:]))

def p_bigram(previous, word, k):
    return (bigrams[previous, word] + k) / (unigrams[previous] + k * V)

def perplexity(words, k):
    logs = [math.log(p_bigram(a, b, k)) for a, b in zip(words, words[1:])]
    return math.exp(-sum(logs) / len(logs))

print("P(eats | cat) =", round(p_bigram("cat", "eats", 0), 3), " P(meat | eats) =", round(p_bigram("eats", "meat", 0), 3))
print("unseen pair ('cat', 'meat') with no smoothing:", p_bigram("cat", "meat", 0))
for k in (1, 0.1, 0.01):
    print(f"k={k}: test perplexity {perplexity(test, k):.1f}")
print(f"uniform guess over {V} words: perplexity {V}")

random.seed(1)
word, sentence = "the", ["the"]
for _ in range(10):
    options = [b for (a, b) in bigrams if a == word]
    word = random.choices(options, weights=[bigrams[word, b] for b in options])[0]
    sentence.append(word)
print("generated:", " ".join(sentence))
```

```text
P(eats | cat) = 0.25  P(meat | eats) = 0.5
unseen pair ('cat', 'meat') with no smoothing: 0.0
k=1: test perplexity 7.7
k=0.1: test perplexity 3.3
k=0.01: test perplexity 2.3
uniform guess over 15 words: perplexity 15
generated: the cat . the cat sleeps on the garden . the
```

Smaller smoothing is better here because our text is very small with few words. The generated text is locally correct, every pair in it was seen, but meaningless as a sentence, because the model remembers only one word. Now the real experiment: N-gram models on 5 million tokens of the module 16 data, measured on the same validation data we used for the ten-million model:

> This block needs files on your computer. Create them first with the commands in [Train a 1M model](../16-train-from-scratch/09-train-1m.md).

<!-- skip: needs the token files on the author's machine -->
```python
import math
import numpy as np
from collections import Counter

tokens = np.memmap("datasets/tokens/train.bin", dtype=np.uint16, mode="r")[:5_000_000].astype(np.int64)
valid = np.fromfile("datasets/tokens/valid.bin", dtype=np.uint16).astype(np.int64)[:200_000]
V = 8192
uni = np.bincount(tokens, minlength=V).astype(float)
bi = Counter(zip(tokens[:-1].tolist(), tokens[1:].tolist()))
tri = Counter(zip(tokens[:-2].tolist(), tokens[1:-1].tolist(), tokens[2:].tolist()))
v = valid.tolist()

def ppl(logs):
    return math.exp(-sum(logs) / len(logs))

print(f"unigram (k=1): {ppl(np.log((uni[valid] + 1) / (uni.sum() + V))):.0f}")
for k in (1, 0.01):
    print(f"bigram  (k={k}): {ppl([math.log((bi.get((a, b), 0) + k) / (uni[a] + k * V)) for a, b in zip(v, v[1:])]):.0f}")
print(f"trigram (k=0.01): {ppl([math.log((tri.get((a, b, c), 0) + 0.01) / (bi.get((a, b), 0) + 0.01 * V)) for a, b, c in zip(v, v[1:], v[2:])]):.0f}")
seen = sum((a, b, c) in tri for a, b, c in zip(v, v[1:], v[2:])) / (len(v) - 2)
print(f"validation triples ever seen in training: {seen:.0%}")
print(f"10M neural model, validation loss 3.3129: perplexity {math.exp(3.3129):.1f}")
```

```text
unigram (k=1): 12801
bigram  (k=1): 1765
bigram  (k=0.01): 954
trigram (k=0.01): 2311
validation triples ever seen in training: 25%
10M neural model, validation loss 3.3129: perplexity 27.5
```

The bigram is much better than the unigram, but the trigram is worse than the bigram: three quarters of the validation triples never appeared in training, so the model relies on smoothing most of the time. A longer context by counting makes the problem worse instead of solving it. Our small neural model with a 256-token context has a perplexity more than thirty times lower than the bigram.

## Common mistakes

- **Zero probability with no smoothing.** One unseen sentence makes perplexity infinite.
- **Computing perplexity on training data.** The model memorised it.
- **Comparing perplexity across different tokenizers.** A token is not a fixed unit.
- **Lengthening the context of a counting model without more data.** Sparsity grows.
- **Too much smoothing.** It flattens probabilities toward a uniform guess.

## Exercises

**1.** A model gave the correct words probabilities 0.5, 0.25 and 0.125. What is the perplexity?

<details>
<summary>Solution</summary>

The mean negative log is $(0.69 + 1.39 + 2.08)/3 = 1.39$, and $e^{1.39} = 4$.

</details>

**2.** How many possible triples for a 50,000-word vocabulary?

<details>
<summary>Solution</summary>

$50000^3 = 1.25 \times 10^{14}$: no data is enough to see them all.

</details>

**3.** Why was the trigram worse than the bigram in our real experiment?

<details>
<summary>Solution</summary>

Because most of its contexts were unseen, so it relied on smoothing that spreads probability almost evenly over 8192 tokens, while the bigram was more precise in those cases.

</details>

## Summary

- A language model gives the probability of the next word.
- N-grams count, smoothing prevents zeros, and perplexity measures.
- A longer counting context gets sparse: only 25% of triples were seen.
- A neural model generalises through embeddings, with perplexity tens of times lower.

## References

1. Shannon (1948), [A Mathematical Theory of Communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)
2. Chen & Goodman (1999), [An empirical study of smoothing techniques for language modeling](https://doi.org/10.1006/csla.1999.0128)
3. Bengio et al. (2003), [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/06-ngram-models.md) · [Previous: Embeddings: meaning as position](../09-nlp/05-embeddings.md) · [Next: RNNs and LSTMs](../09-nlp/07-rnn-and-lstm.md)
<!-- /nav -->
