<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/04-bpe-from-scratch.md) · [Previous: Tokens: how models read text](../09-nlp/03-tokenization.md) · [Next: Embeddings: meaning as position](../09-nlp/05-embeddings.md)
<!-- /nav -->

# Build BPE from scratch

## What you will learn

- The BPE algorithm step by step: count pairs, merge the most frequent, repeat.
- Writing a complete tokenizer in under forty lines.
- Encoding and decoding, and why merges must be applied in the same order.

## The problem

We know what subwords do. But who decides that "al" is a piece and "itab" is a piece? Nobody writes this list by hand. BPE is a simple algorithm that builds it from data alone, and it underlies the tokenizers in most large models. The best way to understand it is to write it.

## An everyday example

A writer abbreviates in their notes: noticing they write "artificial intelligence" a lot, they replace it with "AI". Then noticing "AI" is often followed by "generative", they abbreviate the two together. Each new abbreviation builds on the previous ones. BPE does this at the character level.

## The idea in a picture

```mermaid
flowchart TB
    A["Start from characters"] --> B["Count every adjacent pair"]
    B --> C["Merge the most frequent pair into a new token"]
    C --> D{"Vocabulary at target size?"}
    D -->|"no"| B
    D -->|"yes"| E["Ordered merge list = the tokenizer"]
```

## Explanation

**Training.** We split the text into words, and each word into characters. We count every pair of adjacent tokens across all words, weighted by word frequency. We take the most frequent pair, say "a" and "l", and replace it everywhere with a new token "al". We record this merge and repeat. After thousands of merges, common words become a single token.

**Encoding.** To encode new text, we split it into characters and apply the merges in the order learned: the first merge first. Order matters: applying a later merge before an earlier one can produce pieces different from those the model saw in training. Decoding is easy: we glue the tokens' text together.

**In practice.** Our model's tokenizer in module 16 works on bytes instead of characters, so it reads any language and emoji, and uses a priority heap to train on millions of words in seconds. But the idea is the same one we write here in its simple form.

## Work it out by hand

Words and counts: "low" five times, "lower" twice, "lowest" once. The pairs: "l o" appears $5 + 2 + 1 = 8$ times, "o w" also 8, "w e" $2 + 1 = 3$. The top is "l o" (ties broken by first appearance), so we merge it into "lo". Now "lo w" appears 8 times, so we merge it into "low". After two merges "low" is a single token, and "lower" is "low", then "e", then "r".

## Try it in code

```python
from collections import Counter

def pairs(words):
    counts = Counter()
    for word, n in words.items():
        for pair in zip(word, word[1:]):
            counts[pair] += n
    return counts

def apply(word, pair):
    out, i = [], 0
    while i < len(word):
        if word[i:i + 2] == pair:
            out.append(word[i] + word[i + 1])
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)

def train(text, merges_wanted):
    words = Counter(tuple(w) for w in text.split())
    merges = []
    for _ in range(merges_wanted):
        counts = pairs(words)
        if not counts:
            break
        best = max(counts, key=counts.get)          # the first pair with the top count wins ties
        merges.append(best)
        words = Counter({apply(w, best): n for w, n in words.items()})
    return merges

def encode(word, merges):
    word = tuple(word)
    for pair in merges:                              # in the order learned
        word = apply(word, pair)
    return list(word)

text = "low " * 5 + "lower " * 2 + "lowest"
print("first pair counts:", dict(sorted(pairs(Counter(tuple(w) for w in text.split())).items(), key=lambda kv: -kv[1])[:3]))
merges = train(text, 4)
print("merges:", ["".join(m) for m in merges])
for word in ("low", "lower", "lowest", "slow", "newer"):
    print(f"{word:7} -> {encode(word, merges)}")

arabic = "الكتاب " * 4 + "الكاتب " * 3 + "المكتبة " * 2 + "كتب " * 3 + "يكتب " * 2
merges_ar = train(arabic, 6)
print("Arabic merges:", ["".join(m) for m in merges_ar])
for word in ("الكتب", "مكتب", "يكتبون"):
    pieces = encode(word, merges_ar)
    print(f"{word} -> {pieces}  decoded back: {''.join(pieces) == word}")
```

```text
first pair counts: {('l', 'o'): 8, ('o', 'w'): 8, ('w', 'e'): 3}
merges: ['lo', 'low', 'lowe', 'lower']
low     -> ['low']
lower   -> ['lower']
lowest  -> ['lowe', 's', 't']
slow    -> ['s', 'low']
newer   -> ['n', 'e', 'w', 'e', 'r']
Arabic merges: ['كت', 'ال', 'كتب', 'الكت', 'الكتا', 'الكتاب']
الكتب -> ['ال', 'كتب']  decoded back: True
مكتب -> ['م', 'كتب']  decoded back: True
يكتبون -> ['ي', 'كتب', 'و', 'ن']  decoded back: True
```

After two merges "low" became one token, then the algorithm learned "lowe" and "lower" because "lower" was more frequent than "lowest". The new word "slow" was split into "s" and "low" without having been seen, while "newer" stayed as letters because none of its pieces is on the list. In Arabic it learned "kt" and "al" first because they are the most frequent, then "ktb", then built "al-kitab" piece by piece, so it split "yaktubun" into "y", "ktb", "u" and "n". And decoding always gives the word back unchanged.

## Common mistakes

- **Applying merges in an order different from training.** It yields pieces the model never saw.
- **Merging across word boundaries.** It creates tokens that blur meaning.
- **Counting pairs without word frequency.** A common word should weigh more.
- **Recounting all pairs after every merge on huge text.** Very slow; real versions update counts locally.
- **Characters instead of bytes in a real tokenizer.** A character unseen in training becomes unknown.

## Exercises

**1.** The words "ab" three times and "abc" twice. What are the first and second merges?

<details>
<summary>Solution</summary>

"a b" appears 5 times, so it is first; then "ab c" twice, so it is second.

</details>

**2.** How many tokens in the vocabulary after 1000 merges starting from 256 bytes?

<details>
<summary>Solution</summary>

$256 + 1000 = 1256$: each merge adds one token.

</details>

**3.** Why did our algorithm split "yaktubun" into "y", "ktb", "u", "n" rather than "y", "ktb", "un"?

<details>
<summary>Solution</summary>

Because "un" never appeared in the small training text, so no merge was learned for it. With more text it becomes a common suffix and gets merged.

</details>

## Summary

- BPE: start from characters, merge the most frequent pair, repeat.
- The tokenizer is the ordered list of merges.
- Encoding applies merges in the same order, and decoding is gluing.
- New words split into known pieces with no unknown token.

## References

1. Kudo (2018), [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959)
2. Sennrich, Haddow & Birch (2015), [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
3. Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/04-bpe-from-scratch.md) · [Previous: Tokens: how models read text](../09-nlp/03-tokenization.md) · [Next: Embeddings: meaning as position](../09-nlp/05-embeddings.md)
<!-- /nav -->
