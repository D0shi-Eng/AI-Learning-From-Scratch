<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/06-writing-and-publishing.md) · [Previous: How to invent an architecture](../26-research/05-new-architectures.md)
<!-- /nav -->

# Writing and publishing

## What you will learn

- The structure of a research paper: what goes in each section, and why.
- Writing a four-sentence abstract: the problem, the method, the result, and the significance.
- Publishing routes: arXiv, conferences, review, and releasing code and data.

## The problem

You ran an excellent experiment. You found something new. But if you do not write it clearly, nobody will understand it, nobody will build on it, as if it never was. And scientific writing differs from other writing: the reader is busy, reads dozens of papers, and wants to know in a minute: what is new? Is it correct? Does it concern me? A good paper answers these three questions in the abstract, then proves each answer in the following sections.

## An everyday example

A lawyer in court does not start by recounting their client's life. They say first: "my client is innocent, because they were in another city, and here are three pieces of evidence". Then they present each piece in detail, and answer the expected objections. A research paper is a pleading: the claim first, then the evidence, then the response to doubts, then the claim's limits, honestly.

## The idea in a picture

```mermaid
flowchart TB
    A["Abstract: problem, method, result, significance"] --> I["Introduction: why it matters, and the contributions"]
    I --> R["Related work: what is new compared with others"]
    R --> M["Method: in enough detail to reproduce"]
    M --> E["Experiments: comparisons, ablation, spread"]
    E --> L["Limitations and conclusion"]
```

## Explanation

**The sections.** The abstract: four to six sentences that stand alone. The introduction: the problem and why it matters, what current solutions lack, then an explicit list of contributions. Related work: not a list of names, but your position among them: what you do differently. The method: in enough detail for others to repeat it (lesson 04). The experiments: the setup, fair comparisons, the ablation study, and the spread (lesson 03). Limitations: where your method does not work, honestly. And the conclusion: what we learned, and the next step.

**Clarity.** One sentence per idea. One term per concept; do not vary it for style. Every figure has a caption saying what the reader should notice, not a neutral description: "our method keeps accuracy with half the compute" is better than "accuracy versus compute". Every number with its unit and spread. And do not overclaim: "state of the art" by a difference within the noise harms your reputation more than it helps.

**Publishing.** arXiv: an open preprint server, you publish instantly without review, and everyone reads it. Conferences (NeurIPS, ICML, ICLR, ACL and others) and journals: review by experts, often anonymous, assessing originality, correctness and clarity. Rejection is very common even for good papers, and the feedback improves the paper. And publish the code, data and models with a clear licence, with a model card (module 24). A paper others can run within an hour gets cited far more.

## Work it out by hand

An abstract for the lesson 05 experiment, in four sentences. (1) The problem: "fully connected and convolutional networks fail to generalise on tasks of distant comparison between tokens". (2) The method: "we propose a matching module that measures a query token's similarity to every token and takes the maximum". (3) The result: "on a first-token repetition task, the module generalises almost perfectly with 548 parameters, while the two networks, 30 to 91 times larger, stay at chance level". (4) The significance: "matching the inductive bias to the task's structure replaces size". Four sentences, and each is checkable.

## Try it in code

```python
import re

abstract = (
    "Fully connected and convolutional networks fail to generalise on tasks that compare distant tokens. "
    "We propose a matching module that scores a query token against every token and takes the maximum. "
    "On a first-token repetition task the module generalises almost perfectly with 548 parameters, "
    "while networks 30 to 91 times larger stay at chance on held-out data. "
    "Matching the inductive bias to the task's structure can replace size."
)

def check_abstract(text, words_limit=250):
    """a simple automatic abstract check: no substitute for a human reader, but it catches common mistakes"""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    words = len(text.split())
    hype = [w for w in ("revolutionary", "groundbreaking", "unprecedented", "novel", "state-of-the-art") if w in text.lower()]
    return {
        "sentences 4 to 6": 4 <= len(sentences) <= 6,
        f"under {words_limit} words": words < words_limit,
        "states a number": bool(re.search(r"\d", text)),
        "names a comparison": bool(re.search(r"\b(while|than|compared|versus)\b", text)),
        "no hype words": not hype,
    }

for name, passed in check_abstract(abstract).items():
    print(f"{name:22} {passed}")

weak = "We present a novel, groundbreaking approach that achieves state-of-the-art results across many tasks."
failed = [name for name, passed in check_abstract(weak).items() if not passed]
print("\na hype-only abstract fails:", failed)

paper = ["Abstract", "Introduction", "Related work", "Method", "Experiments", "Limitations", "Conclusion"]
release = {"code": "a public repository", "data": "generated by a seeded function", "licence": "MIT",
           "model card": "module 24", "seeds and versions": "lesson 04 record"}
print(f"\nsections: {len(paper)}; release checklist complete: {all(release.values())}")
```

```text
sentences 4 to 6       True
under 250 words        True
states a number        True
names a comparison     True
no hype words          True

a hype-only abstract fails: ['sentences 4 to 6', 'states a number', 'names a comparison', 'no hype words']

sections: 7; release checklist complete: True
```

The abstract we wrote by hand passed every check: four to six sentences, short, with a number, with a comparison, and without marketing words. The marketing abstract, full of "groundbreaking" and "state-of-the-art", fails more than one check: no number, no comparison, and one sentence. This is a simple automatic check that does not judge the quality of the science, but it reminds you of what writers often forget. True quality is judged by a human reader asking the questions of lesson 01.

## Common mistakes

- **An abstract without a result.** "We study X" does not say what you found.
- **Hiding the limitations.** Reviewers find them, and you lose their trust.
- **Related work as a list of names.** Show your position among them.
- **Overclaiming.** A difference within the noise is not "better".
- **Publishing the paper without code.** Those who cannot run it do not build on you.

## Exercises

**1.** Rewrite: "We present a revolutionary new method for classification".

<details>
<summary>Solution</summary>

Example: "We propose a matching module that raises test accuracy from chance level to above 0.95 on distant-comparison tasks, with 91 times fewer parameters".

</details>

**2.** What is the difference between arXiv and a peer-reviewed conference?

<details>
<summary>Solution</summary>

arXiv is instant publishing without review; at a conference experts review originality and correctness before acceptance.

</details>

**3.** Why do we write a "limitations" section?

<details>
<summary>Solution</summary>

Because it defines where the claim holds, builds trust, and directs the next researchers to what deserves work.

</details>

## Summary

- A paper is a pleading: a claim, then evidence, then limits.
- The abstract is four sentences: problem, method, a result with a number, significance.
- Publish on arXiv, submit for review, and release the code and data.
- We measured: our abstract passed the checks, and the marketing abstract failed.

## References

1. Whitesides (2004), [Whitesides' Group: Writing a Paper](https://doi.org/10.1002/adma.200400767)
2. arXiv, [Submission Guidelines](https://info.arxiv.org/help/submit/index.html)
3. NeurIPS, [Paper Checklist Guidelines](https://neurips.cc/public/guides/PaperChecklist)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/06-writing-and-publishing.md) · [Previous: How to invent an architecture](../26-research/05-new-architectures.md)
<!-- /nav -->
