<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/03-clean-and-deduplicate.md) · [Previous: Collect a corpus](../16-train-from-scratch/02-collect-a-corpus.md) · [Next: Train an Arabic and English tokenizer](../16-train-from-scratch/04-train-a-tokenizer.md)
<!-- /nav -->

# Clean and deduplicate

## What you will learn

- Normalising Arabic letters and spaces without damaging the text.
- Removing lines that are not sentences, short pages and duplicates.
- Splitting the data into training and validation in a fixed way that does not leak.

## The problem

Raw text contains everything: Arabic letters in different presentation forms, tatweel, odd spaces, headings, category lines like "births in 1993", and pages produced by bots from one template. A model does not tell good from bad: it learns whatever you give it in proportion to how often it appears. If a template sentence repeats thousands of times, the model spends part of its small capacity memorising it.

## An everyday example

Before you cook rice you wash it and remove the stones. You do not inspect every grain under a lens, but use simple rules that work on the whole bag: what floats is thrown away, and what has an odd colour is thrown away. Cleaning data is the same: a few clear rules you apply to millions of pages, then you measure what you removed and read samples of it to be sure you did not throw out rice with the stones.

## The idea in a picture

```mermaid
flowchart TB
    A["Raw text"] --> B["Normalise: NFKC, tatweel, diacritics, spaces"]
    B --> C["Lines that end a sentence"]
    C --> D["At least 200 characters"]
    D --> E["Remove duplicates by hash"]
    E --> F["Split by hash: 99% and 1%"]
```

## Explanation

**Normalisation.** One Arabic letter can be stored as more than one code point: "ﻻ" is a single presentation form, while "لا" is two letters. Unicode's NFKC normalisation turns presentation forms into their base letters. Then we remove tatweel "ـ", because it is decoration, and diacritics, because most text does not use them, so keeping them would make "عِلم" and "علم" two different words in a small vocabulary. If your goal is a model that adds diacritics, keep them, which is why it is an option.

**The sentence rule.** The C4 dataset used a simple rule: keep a line only if it ends with sentence-ending punctuation. This single rule removes headings like "References", category lines, lists and leftover tables, without our writing a list of them by hand. The price is that it also removes some useful lists, which is acceptable for a model that is learning to write sentences.

**The length rule.** After the sentence rule, one-sentence pages remain. Reading samples of them, we found most were produced by bots from one template: "So-and-so is an American football player, born on ... in ...", and some were broken, such as "in in". So we remove every page under 200 characters. The decision did not come from a magic number but from reading the samples, and you will see in the code what it costs.

**Removing duplicates.** There are two kinds. Exact duplicates we catch with a SHA-256 hash of each page after cleaning: two pages with the same hash are identical. Near duplicates, such as two pages that differ in a date or a name, we measure with Jaccard similarity: split each text into sets of five consecutive words, and divide the number of shared sets by the number of all sets. Comparing every page with every page is impossible with hundreds of thousands, so large projects use MinHash, which approximates Jaccard quickly. Here we remove exact duplicates and explain near ones on examples.

**A fixed split.** If we split at random, then added data and split again, pages would move from validation to training and the validation loss would look better than it is. The solution is to decide each page's place from the hash of its identifier: if the hash falls in the first 1% of the range, it goes to validation. The decision stays the same however often you rerun or add data. And we split by page, not by line, so the model never sees half an article in training and the other half in validation.

## Work it out by hand

Two texts: "born in Riyadh in 1990 and worked as an engineer" and the same with Jeddah. In Arabic each has 7 words, so 3 sets of five words. Only the third is shared, since it starts after the city name. The union is 5 sets and the shared part 1, so the Jaccard similarity is $1/5 = 0.2$. Notice how one word changed two sets: Jaccard on five-word sets is harsh with short texts and suitable for long ones.

## Try it in code

```python
from labs.llm.corpus import clean, fingerprint, is_valid, jaccard

raw = "مـــرحبًا   بالقارئ.\n\nهذا نص فيه ﻻ وتشكيلٌ.\nالمراجع\nمواليد 1993\nThe end."
print(repr(clean(raw)))

a = "ولد في الرياض عام 1990 وعمل مهندسا"
b = "ولد في جدة عام 1990 وعمل مهندسا"
print("jaccard:", jaccard(a, b), " same hash:", fingerprint(clean(a)) == fingerprint(clean(a + "  ")))

pages = [f"page-{i}" for i in range(10000)]
valid = [p for p in pages if is_valid(p)]
print("validation share:", len(valid) / len(pages), " first:", valid[:3])
print("same decision again:", valid == [p for p in pages if is_valid(p)])
```

```text
'مرحبا بالقارئ.\nهذا نص فيه لا وتشكيل.\nThe end.'
jaccard: 0.0  same hash: True
validation share: 0.0102  first: ['page-227', 'page-301', 'page-323']
same decision again: True
```

The "References" and "births in 1993" lines fell because they do not end with a full stop, "ﻻ" was normalised, and tatweel, diacritics and empty lines were removed. The text's hash did not change when spaces were added, because cleaning comes before it. Now the real data:

> This block needs the Wikipedia files. Download them first, as shown in [Collect a corpus](02-collect-a-corpus.md).

<!-- skip: needs the downloaded Wikipedia files -->
```python
from labs.llm.corpus import read_parquet, clean

pages = [clean(text) for _, text in read_parquet("datasets/wikipedia/20231101.ar-train-00004-of-00007.parquet", 10 ** 12)]
for minimum in (0, 100, 200):
    kept = [p for p in pages if len(p) >= minimum]
    print(f"minimum {minimum:3}: pages={len(kept):,} chars={sum(map(len, kept)) / 1e6:.1f}M")
```

```text
minimum   0: pages=174,171 chars=39.2M
minimum 100: pages=65,475 chars=31.2M
minimum 200: pages=13,093 chars=24.4M
```

There were 174 thousand Arabic pages holding 84 million characters. The sentence rule alone kept 39 million, and the length rule kept 13 thousand pages with 24 million characters. We removed 92% of the pages but kept 62% of the sentence characters, because what was removed is short and repeats a template. After that, exact deduplication found only 3 Arabic pages and none in English, so Wikipedia is clean in this respect, which general web sources will not be. In the end 24.4 million Arabic characters and 69 million English ones remained.

## Common mistakes

- **Cleaning without reading what was removed.** Print a sample of what each rule removes.
- **Splitting by line.** Text from the same article leaks into validation and the loss looks better than it is.
- **Deduplicating after the split.** One copy may stay in training and another in validation. Deduplicate first, then split.
- **Removing every non-Arabic character.** Numbers and scientific names disappear, and real text is mixed.
- **Many overlapping rules.** Each rule needs a reason and a measurement, or you will not know which one damaged the data.

## Exercises

**1.** Why do we deduplicate after cleaning and not before?

<details>
<summary>Solution</summary>

Because two pages may differ only in spaces, tatweel or diacritics. After cleaning they match, so their hashes match.

</details>

**2.** Compute Jaccard with two-word sets instead of five for the two texts in the worked example.

<details>
<summary>Solution</summary>

Each text has 6 sets. Four are shared, and the union is $6 + 6 - 4 = 8$, so the similarity is $4/8 = 0.5$. Shorter sets are more forgiving.

</details>

**3.** You add 10,000 new pages and prepare again. Do the old validation pages change?

<details>
<summary>Solution</summary>

No. Each page's decision depends only on the hash of its identifier. About 1% of the new pages go to validation, and the old ones stay where they were.

</details>

## Summary

- Normalise with NFKC, and remove tatweel and diacritics unless you need them.
- The C4 rule (a line ends a sentence) removes headings, lists and categories.
- Set the minimum page length after reading samples, and measure what you lose.
- Deduplicate, then split by hash and by page.

## References

1. Raffel et al. (2020), [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)
2. Lee et al. (2022), [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)
3. Broder (1997), [On the resemblance and containment of documents](https://doi.org/10.1109/SEQUEN.1997.666900)
4. Unicode, [UAX #15: Unicode Normalization Forms](https://unicode.org/reports/tr15/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/03-clean-and-deduplicate.md) · [Previous: Collect a corpus](../16-train-from-scratch/02-collect-a-corpus.md) · [Next: Train an Arabic and English tokenizer](../16-train-from-scratch/04-train-a-tokenizer.md)
<!-- /nav -->
