<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/04-train-a-tokenizer.md) · [Previous: Clean and deduplicate](../16-train-from-scratch/03-clean-and-deduplicate.md) · [Next: Design the architecture](../16-train-from-scratch/05-design-the-architecture.md)
<!-- /nav -->

# Train an Arabic and English tokenizer

## What you will learn

- How byte-level byte-pair encoding works.
- How to train one tokenizer for Arabic and English.
- How to measure its quality, and why Arabic costs more.

## The problem

A model reads numbers, not letters. If every character became a number, the text would be very long, and attention costs grow with the square of the length. If every word became a number, we would need millions of numbers, and the model would be helpless before any new word. Arabic makes it harder: "وسيكتبونها" is one word holding a conjunction, a future marker, a verb, a subject and an object. We need a middle ground the computer learns from the data itself.

## An everyday example

You take quick notes in a lecture and invent abbreviations for phrases that repeat: "AI" for "artificial intelligence". You do not abbreviate everything, only what repeats often, and you write rare words out letter by letter. BPE does exactly that: it starts with characters, merges the most frequent pair into one token, and repeats.

## The idea in a picture

```mermaid
flowchart TB
    A["Text"] --> B["Pieces: words, spaces, digits"]
    B --> C["UTF-8 bytes: 256 tokens"]
    C --> D["Merge the most frequent pair"]
    D -->|"until 8192 tokens"| D
    D --> E["The merge list is the tokenizer"]
```

## Explanation

**Why bytes?** We start from UTF-8 bytes, not characters, so the base vocabulary of 256 tokens covers any text in any language, even emoji and Chinese. There is never an unknown word: at worst it is written byte by byte. An Arabic letter takes two bytes in UTF-8 and an English one takes one, which explains part of what we will measure.

**Pre-tokenisation.** Before merging, we split the text into pieces: a word with the space before it, digits in groups of at most three, punctuation, or spaces. Merges never cross a piece boundary. The tokenizer then never learns tokens that join the end of one word to the start of the next, and every token stays part of a word.

**Training.** We count every adjacent pair of tokens in all pieces, choose the most frequent, replace it everywhere with a new token, and repeat. After 7936 merges the vocabulary has 8192 tokens. The clear version recounts everything after every merge, and it is slow. Our version in `labs/llm/tokenizer.py` updates only the words containing the merged pair and keeps the counts in a heap. The tests check that both versions produce exactly the same merges, and the fast one was ten times faster on real Arabic text.

**Encoding.** To encode new text we replay the merges in the order they were learned: at each step we merge the pair learned earliest. Decoding is simple: join each token's bytes and read them as UTF-8.

**Fairness between languages.** If you train the tokenizer on mostly English text, it learns whole English words and leaves Arabic cut into bytes, so Arabic text becomes much longer and costs more to train on and generate. So we took an equal sample of both languages: 4 million characters each. We found this as a bug in a first version of the code: the sample took the first 8 million characters, and they were all Arabic.

**The metric.** We measure characters per token in each language on text the tokenizer was not trained on. The higher the number, the shorter the text, and the longer the context the model sees for the same compute.

## Work it out by hand

The text "aa ab aa" after splitting: "aa", " ab" and " aa". The pairs: (a,a) twice, ( ,a) twice, (a,b) once. The tie between (a,a) and ( ,a) is broken by a fixed rule: the smaller numbers. The space is 32 and a is 97, so ( ,a) is merged first into token 256. The text becomes "aa", "256 b" and "256 a". Now (a,a), (256,b) and (256,a) each appear once.

## Try it in code

```python
from labs.llm.tokenizer import Tokenizer, pieces

text = ("الطالب يكتب الدرس. الطالبة تكتب الدروس. كتب الطلاب دروسهم.\n"
        "The student writes the lesson. The students write their lessons.\n") * 30
print(pieces("الطالب يكتب 2024 lessons!"))

tok = Tokenizer.train(text, 300)
print("vocab:", tok.size)
print("first merges:", [tok.decode([256 + i]) for i in range(8)])
print("last merges:", [tok.decode([256 + i]) for i in range(36, 44)])

for sentence in ("الطلاب يكتبون الدروس.", "The students write.", "Новый текст 😀"):
    ids = tok.encode(sentence)
    print(f"{len(sentence):2} chars -> {len(ids):2} tokens, round trip: {tok.decode(ids) == sentence}")
```

```text
['الطالب', ' يكتب', ' 202', '4', ' lessons', '!']
vocab: 300
first merges: ['��', 'ل�', '�ل�', 'ال�', ' ال�', 'he', 'ب', 'ت']
last merges: ['dent', '�الب', ' student', ' �', ' �', ' ت', ' كتب', ' The']
21 chars -> 15 tokens, round trip: True
19 chars ->  6 tokens, round trip: True
13 chars -> 26 tokens, round trip: True
```

The � symbol means the token holds a byte that does not form a whole character on its own. The first merges join the bytes of Arabic letters, sometimes the end of one letter with the start of the next, because BPE does not know letters, only frequency. After a few merges " ال" appears, then whole words such as " student" and " كتب". Notice that "2024" was cut into " 202" and "4": the groups of three digits start from the left. The Russian text and the emoji never appeared in training, yet they came back unchanged, because they were written byte by byte, so 13 characters took 26 tokens. Now the real tokenizer we trained on 8 million characters:

> This block needs files on your computer. Create them first with the commands in [Train a 1M model](09-train-1m.md).

<!-- skip: needs the prepared data -->
```python
from pathlib import Path
from labs.llm.corpus import read_parquet, clean
from labs.llm.tokenizer import Tokenizer

tok = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
arabic = sum(any("\u0600" <= ch <= "\u06ff" for ch in tok.decode([t])) for t in range(256, tok.size))
print(f"vocab={tok.size} tokens with Arabic letters={arabic} ({arabic / (tok.size - 256):.0%} of the merges)")
folder = "datasets/wikipedia/"
for lang, name in (("ar", "20231101.ar-train-00004-of-00007.parquet"), ("en", "20231101.simple-train-00000-of-00001.parquet")):
    pages = [clean(t) for _, t in read_parquet(folder + name, 10 ** 12)][-400:]   # the last pages: outside the tokenizer sample
    text = "\n".join(p for p in pages if len(p) >= 200)
    n = len(tok.encode(text))
    print(f"{lang}: chars/token={len(text) / n:.2f} bytes/token={len(text.encode()) / n:.2f}")
print([tok.decode(tok.encode(w)) for w in ("وسيكتبونها",)], [tok.decode([t]) for t in tok.encode("وسيكتبونها والمدارس")])
```

```text
vocab=8192 tokens with Arabic letters=4154 (52% of the merges)
ar: chars/token=2.88 bytes/token=5.19
en: chars/token=3.18 bytes/token=3.18
['وسيكتبونها'] ['وس', 'يك', 'تب', 'ون', 'ها', ' والم', 'د', 'ارس']
```

About half of the merges went to Arabic, which is what we wanted from the equal sample. Even so, Arabic text needs about 10% more tokens for the same number of characters (2.88 characters per token against 3.18), because an Arabic word joins prefixes and suffixes, so its forms vary more. Look at "وسيكتبونها": the tokenizer knows the suffixes "ون" and "ها", but it cut the start of the word into "وس", "يك" and "تب" instead of "و", "سي" and "كتب". BPE follows frequency, not morphology, so it is sometimes right and sometimes wrong.

## Common mistakes

- **Training the tokenizer on an unbalanced sample.** One language takes the tokens and the other is cut into bytes.
- **Measuring compression on the training text itself.** Measure on text it has not seen.
- **Changing the tokenizer after training the model.** The numbers lose their meaning, and the model must be trained again.
- **A very large vocabulary for a small model.** The token table takes most of the parameters, and each rare token learns from few examples.
- **Forgetting a separator between documents.** The model learns that the end of one article continues into the start of another.

## Exercises

**1.** Continue the worked example: what is the second merge?

<details>
<summary>Solution</summary>

The three pairs tie at one each. The smallest numbers are (97,97), that is (a,a), which becomes token 257.

</details>

**2.** The model's context is 256 tokens at 3.2 characters per token. How many characters does it see? And if Arabic were cut into bytes only?

<details>
<summary>Solution</summary>

About 820 characters. With bytes, an Arabic letter takes two tokens, so only 128 characters: a context six times shorter.

</details>

**3.** Why do we split digits into groups of three?

<details>
<summary>Solution</summary>

So the tokenizer does not learn whole long numbers as tokens that rarely appear, and so every number is written in a consistent way that helps the model with arithmetic.

</details>

## Summary

- Byte-level BPE starts with 256 tokens, so no word is unknown.
- It merges the most frequent pair until the vocabulary size is reached, never crossing a word boundary.
- Train it on a balanced sample of the languages, and measure it on unseen text.
- The tokenizer is part of the model: do not change it after training.

## References

1. Sennrich et al. (2016), [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
2. Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
3. Rust et al. (2021), [How Good is Your Tokenizer?](https://arxiv.org/abs/2012.15613)
4. Petrov et al. (2023), [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/04-train-a-tokenizer.md) · [Previous: Clean and deduplicate](../16-train-from-scratch/03-clean-and-deduplicate.md) · [Next: Design the architecture](../16-train-from-scratch/05-design-the-architecture.md)
<!-- /nav -->
