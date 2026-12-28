<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/02-collect-a-corpus.md) · [Previous: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md) · [Next: Clean and deduplicate](../16-train-from-scratch/03-clean-and-deduplicate.md)
<!-- /nav -->

# Collect a corpus

## What you will learn

- Choosing a data source whose licence allows you to use it.
- Reading large Parquet files without filling memory.
- Inspecting data before you trust it.

## The problem

A model is a compressed copy of its data. If the data is full of lists and broken tables, it learns lists and broken tables. If its licence does not allow use, the whole project may become impossible to publish. If it is larger than memory and you read it in one go, the program stops before it starts. This lesson collects the text in a way that solves all three.

## An everyday example

A good cook chooses a supplier before cooking: they know where the meat comes from, inspect every box on arrival, and do not open all the boxes at once in a small kitchen. They take what they need in batches. Collecting data is the same: a known source, inspection on arrival, and reading in batches.

## The idea in a picture

```mermaid
flowchart TB
    S["Source and licence"] --> D["Download at a pinned revision with a hash"]
    D --> R["Read in batches"]
    R --> I["Inspect: lengths, languages, samples"]
    I --> C["On to cleaning"]
```

## Explanation

**Choosing the source.** We use Wikipedia for three reasons: its text is written with relative care, it covers many subjects, and its CC BY-SA licence allows training and publishing, on condition that you credit the source and release derived works under the same licence. From the Arabic edition we took one file out of seven (65 megabytes), and from Simple English Wikipedia its only file (157 megabytes). We chose Simple English because its sentences are short and its words common, which suits a small model.

**The licence is not a detail.** Before any download, read three things: does the source allow training, does it allow publishing a model trained on it, and what are the conditions? Data scraped from the internet without a clear licence, or containing personal information, brings problems no code can fix. This is also why we do not commit the data to the repository: it stays on your machine, and the repository holds only the code that prepares it.

**Pin the version.** Sources change. Download from a fixed revision and keep a SHA-256 hash for every file, then check it after downloading. Anyone who repeats your experiment then gets the same bytes, and you catch an incomplete or corrupted download at once.

This command does all of that: it downloads the two files (222 megabytes) from a fixed revision and rejects any file whose hash differs. A file that is already there and intact is not downloaded again.

```bash
python -m labs.llm.download datasets/wikipedia
```

**Parquet.** The Wikipedia files are stored as Parquet: a compressed table split into columns and row groups. You can read just two columns and one batch at a time, so you never need to load the whole file. The 65-megabyte compressed Arabic file holds about 84 million characters, more than 150 megabytes once decompressed, because an Arabic letter takes two bytes.

**Inspect before you trust.** Print random samples, look at the distribution of lengths, and count the share of Arabic letters, Latin letters and digits. You will always find surprises: one-line pages, pages that are only lists, and Arabic text full of English words.

## Try it in code

The following code runs on a small sample written in the page, so that it works for every reader. Then we run the same functions on the real data.

```python
import unicodedata
from collections import Counter

pages = [
    "الرياض هي عاصمة المملكة العربية السعودية وأكبر مدنها من حيث عدد السكان.",
    "Paris is the capital of France. It is on the river Seine.",
    "انظر أيضا",
    "قائمة: 1 2 3 4 5 6 7 8 9 10",
    "The year 1990 (MCMXC) was a common year starting on Monday.",
]

def scripts(text):
    counts = Counter()
    for ch in text:
        if ch.isspace(): continue
        name = unicodedata.name(ch, "")
        counts["arabic" if "ARABIC" in name else "latin" if "LATIN" in name else "digit" if ch.isdigit() else "other"] += 1
    total = sum(counts.values())
    return {k: round(v / total, 2) for k, v in sorted(counts.items())}

for page in pages:
    print(f"{len(page):3} chars {scripts(page)}")
```

```text
 71 chars {'arabic': 0.98, 'other': 0.02}
 57 chars {'latin': 0.96, 'other': 0.04}
  9 chars {'arabic': 1.0}
 27 chars {'arabic': 0.29, 'digit': 0.65, 'other': 0.06}
 59 chars {'digit': 0.08, 'latin': 0.86, 'other': 0.06}
```

The third page is far too short, and the fourth is more digits than words. The cleaning in the next lesson removes this kind. Now the real data. This block needs the files on your machine, so it does not run in the automatic check.

<!-- skip: needs the downloaded Wikipedia files -->
```python
import statistics
from labs.llm.corpus import read_parquet

folder = "datasets/wikipedia/"
for name in ("20231101.ar-train-00004-of-00007.parquet", "20231101.simple-train-00000-of-00001.parquet"):
    lengths = [len(text) for _, text in read_parquet(folder + name, 10 ** 12)]
    print(f"{name[9:15]} pages={len(lengths):,} chars={sum(lengths) / 1e6:.0f}M median={statistics.median(lengths):.0f} "
          f"under 200 chars={sum(n < 200 for n in lengths) / len(lengths):.0%}")
```

```text
ar-tra pages=174,171 chars=84M median=310 under 200 chars=18%
simple pages=241,787 chars=267M median=514 under 200 chars=19%
```

The typical page is short, and a noticeable share is under 200 characters. These are mostly redirects or article stubs. We decide what to do with them in the next lesson.

## Common mistakes

- **Downloading before reading the licence.**
- **Committing the data to Git.** The repository grows without limit, and you may break the licence. Commit only the preparation code.
- **Loading the whole file into memory.** Read the columns you need, in batches.
- **Not pinning the version.** In a month you will not be able to repeat your experiment.
- **Trusting the data without printing samples.** Five minutes of reading reveals what statistics do not.

## Exercises

**1.** A dataset is licensed CC BY-NC. Can you sell a model trained on it?

<details>
<summary>Solution</summary>

No. NC means "non-commercial". You can learn and research with it, not sell.

</details>

**2.** Why do we keep a SHA-256 hash of the file and not just its size?

<details>
<summary>Solution</summary>

Because two files of the same size can differ in content, such as a download corrupted in the middle. Any change to any byte changes the hash.

</details>

**3.** Change `scripts` to compute the share of English words in an Arabic page.

<details>
<summary>Solution</summary>

Split the text with `split()`, and count a word as English if all its letters are Latin: `all("LATIN" in unicodedata.name(c, "") for c in w if c.isalpha())`, with at least one letter. Then divide their count by the number of words.

</details>

## Summary

- Choose a source with a clear licence that allows what you want.
- Pin the version, keep the hash and check it.
- Read large files column by column and batch by batch.
- Inspect lengths, languages and samples before any training.

## References

1. Wikimedia, [wikimedia/wikipedia dataset card](https://huggingface.co/datasets/wikimedia/wikipedia)
2. Creative Commons, [CC BY-SA 3.0 legal code](https://creativecommons.org/licenses/by-sa/3.0/legalcode)
3. Apache Parquet, [Documentation](https://parquet.apache.org/docs/)
4. Gebru et al. (2018), [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/02-collect-a-corpus.md) · [Previous: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md) · [Next: Clean and deduplicate](../16-train-from-scratch/03-clean-and-deduplicate.md)
<!-- /nav -->
