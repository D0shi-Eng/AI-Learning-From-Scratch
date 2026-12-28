<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/03-tokenization.md) · [Previous: What makes Arabic special](../09-nlp/02-arabic-nlp.md) · [Next: Build BPE from scratch](../09-nlp/04-bpe-from-scratch.md)
<!-- /nav -->

# Tokens: how models read text

## What you will learn

- Three ways to split text: characters, words, and subwords.
- The trade-off between vocabulary size and sequence length.
- How our model's tokenizer actually splits Arabic and English.

## The problem

We saw that Arabic words are very numerous and rare. If we split into characters, the vocabulary becomes small, but one sentence becomes a very long sequence, and the model pays for every token in compute and in the context window. We need a middle unit: bigger than a letter and smaller than a word, frequent enough to learn from.

## An everyday example

Building blocks: with very small blocks you can build any shape, but you need thousands of pieces and a long time. With large ready-made pieces, such as a door and a window, you build fast but cannot build a shape no piece was made for. A smart set has small pieces for detail and large ones for common parts.

## The idea in a picture

```mermaid
flowchart TB
    T["\"wal-kitab mufid\""]
    T --> C["Characters: 13 tokens, small vocabulary"]
    T --> W["Words: 2 tokens, huge vocabulary"]
    T --> S["Subwords: walk + itab + mufid"]
```

## Explanation

**Characters.** The vocabulary is tiny, and no word is ever unknown. But sequences are long, and the model struggles to learn that "k t a b" is one unit. And attention cost grows with the square of the length.

**Words.** Sequences are short, but the vocabulary is huge, and any word not seen in training becomes an unknown token `<unk>`. In Arabic, with so many forms, this happens a lot.

**Subwords.** We start with characters or bytes and add the most frequent pieces to the vocabulary until we reach a size we choose, such as 8192 or 100 thousand. Common words become a single token, rare ones are built from several pieces, and no word is ever unknown because the bytes stay in the vocabulary. This is the BPE method most modern models use.

**Fairness between languages.** A tokenizer that learned from mostly English text splits Arabic into more pieces per word. The result is that an Arabic sentence costs more tokens: slower, more expensive if you pay per token, and it fills the context window faster. This is one reason some models are weaker in Arabic.

## Work it out by hand

The sentence "the cat sat on the mat" has 22 characters and 6 words. By characters 22 tokens, by words 6. A 256-token context window holds about 256 / 22 × 6 ≈ 70 words by characters, and 256 words by words. Subwords at an average of 1.65 tokens per word hold about $256 / 1.65 \approx 155$ words.

## Try it in code

```python
import re
from collections import Counter

train = "the cat sat on the mat . the dog sat on the log . a cat and a dog played"
test = "the cats sat on a mat"

characters = sorted(set(train))
words = sorted(set(train.split()))
print(f"character vocabulary: {len(characters)}  word vocabulary: {len(words)}")
print("characters:", len(test), "tokens  words:", len(test.split()), "tokens")
unknown = [w for w in test.split() if w not in words]
print("words never seen in training:", unknown)

# simple subwords: the whole word if known, else the longest known prefix then letters
def subwords(word):
    if word in words:
        return [word]
    for end in range(len(word) - 1, 0, -1):
        if word[:end] in words:
            return [word[:end]] + [f"##{c}" for c in word[end:]]
    return [f"##{c}" if i else c for i, c in enumerate(word)]

print("subwords:", [piece for w in test.split() for piece in subwords(w)])
```

```text
character vocabulary: 16  word vocabulary: 11
characters: 21 tokens  words: 6 tokens
words never seen in training: ['cats']
subwords: ['the', 'cat', '##s', 'sat', 'on', 'a', 'mat']
```

Characters know everything but are long, and words are short but did not know "cats". The simple subwords knew "cat" and added "s". A real tokenizer learns its pieces from data. Here is our model's tokenizer from module 16, with a vocabulary of 8192, learned from text about a quarter Arabic:

> This block needs files on your computer. Create them first with the commands in [Train a 1M model](../16-train-from-scratch/09-train-1m.md).

<!-- skip: needs the trained tokenizer and the Wikipedia files on the author's machine -->
```python
import re
from pathlib import Path
from labs.llm.corpus import clean, read_parquet
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
folder = Path("datasets/wikipedia")
for name, file in (("Arabic", "20231101.ar-train-00004-of-00007.parquet"), ("English", "20231101.simple-train-00000-of-00001.parquet")):
    text = " ".join(clean(t) for _, t in read_parquet(folder / file, 200_000))[:200_000]
    tokens = tokenizer.encode(text)
    word_count = len(re.findall(r"[^\W\d_]+", text))
    print(f"{name}: {len(tokens) / word_count:.2f} tokens per word, {len(text) / len(tokens):.2f} characters per token")
for word in ("والكتاب", "بالمدرسة", "يكتبون", "the", "international"):
    print(f"  {word:15} -> {[tokenizer.decode([t]) for t in tokenizer.encode(' ' + word)]}")
```

```text
Arabic: 1.96 tokens per word, 3.13 characters per token
English: 1.65 tokens per word, 3.66 characters per token
  والكتاب         -> [' والك', 'تاب']
  بالمدرسة        -> [' بالم', 'درسة']
  يكتبون          -> [' ي', 'كتب', 'ون']
  the             -> [' the']
  international   -> [' international']
```

An Arabic word costs more tokens than an English one, even though our tokenizer was trained on Arabic too. Note that it split "yaktubun" into a prefix, the root and a suffix without being taught morphology. But it split "wal-kitab" into "walk" and "itab": pieces follow frequency in the data, not the rules of the language.

## Common mistakes

- **Comparing models by token count.** A hundred tokens from one tokenizer differ from a hundred from another.
- **Changing the tokenizer after training.** The model learned specific token numbers.
- **Forgetting the leading space.** " the" and "the" are usually different tokens.
- **A tokenizer with a tiny vocabulary for a large model.** Sequences grow needlessly.
- **Ignoring Arabic's token cost** when estimating price or context length.

## Exercises

**1.** An Arabic document has 1000 words and the tokenizer gives 1.96 tokens per word. How many tokens? And at 3 tokens per word?

<details>
<summary>Solution</summary>

1960 tokens, and 3000: 53% more, so cost and time rise by about the same share.

</details>

**2.** Why is there no unknown token in byte-level BPE?

<details>
<summary>Solution</summary>

Because all 256 bytes are in the vocabulary, so any text can be written with them in the worst case.

</details>

**3.** What is the drawback of a vocabulary of a million tokens?

<details>
<summary>Solution</summary>

The embedding and output layers become huge, and most tokens are rare, so the model does not learn them well.

</details>

## Summary

- Characters: small vocabulary, long sequences. Words: the reverse, plus unknown words.
- Subwords are the middle: common words one token, rare ones pieces, nothing unknown.
- We measured: Arabic 1.96 tokens per word and English 1.65 with our tokenizer.
- Pieces follow frequency, not morphology.

## References

1. Sennrich, Haddow & Birch (2015), [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
2. Kudo & Richardson (2018), [SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226)
3. Petrov et al. (2023), [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/03-tokenization.md) · [Previous: What makes Arabic special](../09-nlp/02-arabic-nlp.md) · [Next: Build BPE from scratch](../09-nlp/04-bpe-from-scratch.md)
<!-- /nav -->
