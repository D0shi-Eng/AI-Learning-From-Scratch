<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/02-arabic-nlp.md) · [Previous: Text as data](../09-nlp/01-text-as-data.md) · [Next: Tokens: how models read text](../09-nlp/03-tokenization.md)
<!-- /nav -->

# What makes Arabic special

## What you will learn

- What makes Arabic hard for computers: rich morphology, prefixes and suffixes, diacritics, and letter variants.
- Normalising the script: hamzas, alef maqsura, taa marbuta and tatweel.
- Measuring the effect on vocabulary size in real Arabic Wikipedia.

## The problem

In English, "book" and "books" are two words. In Arabic, from the root k-t-b we get kitab (book), kutub (books), katib (writer), maktaba (library), yaktubun (they write), sayaktubunaha (they will write it), bil-kitab (with the book), lil-kitab (for the book), all separate words if we split text on spaces. And the same word is written in different forms: with or without a hamza on the alef, a final taa marbuta written like a haa. A model that treats each form as its own unit sees many rare words, and learns little from each.

## An everyday example

A dictionary that puts every form in its own entry: "wrote", "writes", "writer", "with the book". It becomes huge, and you find a word on one page and its sibling on a distant one. A real Arabic dictionary is ordered by root, so you find the whole family together.

## The idea in a picture

```mermaid
flowchart TB
    R["Root: k-t-b"] --> P["Pattern: katib, maktub, maktaba"]
    P --> A["Affixes: wa + bi + al + kitab"]
    A --> W["One written word: wabilkitab"]
```

## Explanation

**Morphology.** An Arabic word usually consists of a three-letter root set in a pattern, then letters attach to it: the conjunctions "wa" and "fa", the prepositions "bi", "li" and "ka", the article "al", and pronouns at the end such as "ha" and "hum". One written word can equal an English sentence: "fasayakfikahum" means "so He will suffice you against them".

**Letter variants.** Alef is written with a hamza above, below, with a madda, or bare, and many writers ignore the hamza. A final yaa is written as alef maqsura or yaa. Taa marbuta is sometimes written as haa. Tatweel stretches a word for decoration. And diacritics are absent from most text, so the same letters can mean knowledge, flag or "was taught". So we normalise before processing: remove tatweel and diacritics, unify alef, and sometimes yaa and taa.

**The cost.** Normalisation merges words that really differ: "maktaba" (library) and "maktabuhu" (his office) become one when taa marbuta is unified with haa. And stripping prefixes with simple rules makes mistakes: "wasal" (arrived) is not "wa" + "sal". The modern solution does not depend on rules we write: a BPE tokenizer learns from data that "al" and "wa" are frequent pieces and separates them itself, as we will see in the next two lessons.

## Work it out by hand

The word "bilkitaba" starts with the prefix "bil", so we remove it, leaving "kitaba", 5 letters, three or more, so we accept. As for "wasal": removing "wa" leaves "sal", only two letters, so the rule "keep at least three letters" blocks the removal. But the same rule strips the kaf from "kathirun" (many), leaving "thirun", because kaf can be the preposition "like". Rules save some cases and spoil others.

## Try it in code

```python
import re
from collections import defaultdict
from labs.llm.corpus import clean

def normalise(word):
    word = re.sub("[إأآ]", "ا", word)               # unify alef
    return word.replace("ى", "ي").replace("ة", "ه")

PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ل", "ك")
def strip_prefix(word):
    for p in PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3:   # keep at least three letters
            return word[len(p):]
    return word

raw = "ذهبَ الطـــلاب إلى المكتبة، وقرأوا الكتاب. وبالكتاب يتعلم الطالب، وللكتاب قيمة، وفي مكتبه كتب. كتب عن الإسلام كثيرون، وقرأ الطالب عن الاسلام."
text = clean(raw)
print("cleaned:", text)
words = re.findall(r"[^\W\d_]+", text)
print("words:", len(words), " unique:", len(set(words)))
print("unique after normalising:", len(set(map(normalise, words))))
stems = [strip_prefix(normalise(w)) for w in words]
print("unique after stripping prefixes:", len(set(stems)))
groups = defaultdict(set)
for word, stem in zip(words, stems):
    groups[stem].add(word)
for stem, forms in groups.items():
    if len(forms) > 1:
        print(f"  {stem} <- {sorted(forms)}")
print("protected short word:", strip_prefix("وصل"))
```

```text
cleaned: ذهب الطلاب إلى المكتبة، وقرأوا الكتاب. وبالكتاب يتعلم الطالب، وللكتاب قيمة، وفي مكتبه كتب. كتب عن الإسلام كثيرون، وقرأ الطالب عن الاسلام.
words: 22  unique: 19
unique after normalising: 18
unique after stripping prefixes: 17
  مكتبه <- ['المكتبة', 'مكتبه']
  اسلام <- ['الإسلام', 'الاسلام']
protected short word: وصل
```

Cleaning removed diacritics and tatweel. Unifying alef plus removing "al" joined the two spellings of "al-islam" into one word, which is right. But unifying taa also joined "the library" and "his office", which are different words. Note that "wabil-kitab" did not join "al-kitab", because our rule removes only one prefix. Now on real Arabic Wikipedia: three million characters, against three million characters of Simple English Wikipedia:

> This block needs the Wikipedia files. Download them first, as shown in [Collect a corpus](../16-train-from-scratch/02-collect-a-corpus.md).

<!-- skip: needs the Wikipedia files on the author's machine -->
```python
import re
from collections import Counter
from pathlib import Path
from labs.llm.corpus import clean, read_parquet

folder = Path("datasets/wikipedia")
arabic = " ".join(clean(t) for _, t in read_parquet(folder / "20231101.ar-train-00004-of-00007.parquet", 3_000_000))
english = " ".join(clean(t) for _, t in read_parquet(folder / "20231101.simple-train-00000-of-00001.parquet", 3_000_000))
words = lambda s: re.findall(r"[^\W\d_]+", s)
ar, en = words(arabic), words(english.lower())
print(f"Arabic:  {len(ar):,} words, {len(set(ar)):,} unique")
print(f"English: {len(en):,} words, {len(set(en)):,} unique")
print(f"Arabic unique after normalising: {len(set(map(normalise, ar))):,}")
print(f"Arabic unique after stripping prefixes: {len(set(strip_prefix(normalise(w)) for w in ar)):,}")
once = lambda ws: sum(1 for c in Counter(ws).values() if c == 1) / len(set(ws))
print(f"share of unique words seen only once: Arabic {once(ar):.0%}, English {once(en):.0%}")
```

```text
Arabic:  327,159 words, 55,377 unique
English: 414,325 words, 22,653 unique
Arabic unique after normalising: 54,049
Arabic unique after stripping prefixes: 36,405
share of unique words seen only once: Arabic 56%, English 45%
```

With an equal number of characters, Arabic has fewer words but more than twice as many unique ones. Over half of its unique words appeared only once, so the model sees most of them only rarely. Unifying letters saved little, because `clean` had already removed diacritics. Stripping prefixes cut the vocabulary by about a third. This same problem is what the tokenizer solves by splitting words into pieces.

## Common mistakes

- **Stripping prefixes with no minimum length.** "wasal" becomes "sal".
- **Always unifying taa marbuta.** It merges different words; decide per task.
- **Removing diacritics from text that depends on them**, such as the Quran, poetry or teaching reading.
- **Evaluating on normalised text and serving raw text.** Normalise the same way in both.
- **Forgetting dialects.** Social media text differs greatly from the Modern Standard Arabic of Wikipedia.

## Exercises

**1.** Apply `strip_prefix` to "falmadrasa" and "bayt".

<details>
<summary>Solution</summary>

"falmadrasa" becomes "madrasa", and "bayt" stays as is because removing "b" leaves two letters.

</details>

**2.** Why is unifying alef usually safe while taa marbuta is less so?

<details>
<summary>Solution</summary>

Because dropping the hamza is a common spelling slip that usually leaves the word unchanged, while taa and haa distinguish real words.

</details>

**3.** 56% of unique words appeared once. What does that mean for a model treating the word as a unit?

<details>
<summary>Solution</summary>

That most of its vocabulary has a single example each, too little to learn from, and in use it meets words it never saw.

</details>

## Summary

- Arabic is morphologically rich: root, pattern and affixes in one written word.
- Normalise tatweel, diacritics and alef before processing, and decide the rest per task.
- We measured: twice as many unique words as English, 56% of them seen once.
- Handwritten rules help and err; the tokenizer learns splitting from data.

## References

1. Habash (2010), [Introduction to Arabic Natural Language Processing](https://doi.org/10.2200/S00277ED1V01Y201008HLT010)
2. Obeid et al. (2020), [CAMeL Tools: An Open Source Python Toolkit for Arabic Natural Language Processing](https://aclanthology.org/2020.lrec-1.868/)
3. Antoun, Baly & Hajj (2020), [AraBERT: Transformer-based Model for Arabic Language Understanding](https://arxiv.org/abs/2003.00104)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/09-nlp/02-arabic-nlp.md) · [Previous: Text as data](../09-nlp/01-text-as-data.md) · [Next: Tokens: how models read text](../09-nlp/03-tokenization.md)
<!-- /nav -->
