<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/07-myths-and-limits.md) · [Previous: The life of a model, from idea to use](../01-ai-fundamentals/06-model-lifecycle.md) · [Next: Variables and data types](../02-python/01-variables-and-types.md)
<!-- /nav -->

# Myths and limits of AI

## What you will learn

- The most common myths about AI, and what is true in each of them.
- Why a model trained only on true sentences produces false ones.
- When to rely on a model, when to check its work, and when not to use it.

## The problem

People often split into two camps. One believes everything the model says and copies medical or legal information without checking. The other rejects the whole tool after seeing it fail once. Both positions are costly. The useful position is to know **where** these systems fail and **why**.

## An everyday example

Imagine a colleague who has read an entire library and speaks fluently on every subject, but has one bad habit: when they forget a fact, they finish the sentence with whatever sounds right, in the same confident tone.

You would not dismiss them, because they save you a great deal of time. But you would not send their writing to a court before reviewing it. Treat language models the same way.

## The idea in a picture

```mermaid
flowchart TD
    Q1{"Is a mistake costly?"}
    Q1 -->|"no"| A["Use it directly<br/>ideas and drafts"]
    Q1 -->|"yes"| Q2{"Can you check<br/>the output?"}
    Q2 -->|"yes"| B["Use it, then review<br/>code, translation, summaries"]
    Q2 -->|"no"| C["Do not rely on it alone<br/>consult a specialist"]
```

## Explanation

**Myth 1: "The model searches for the truth."** A language model predicts a suitable next word from what it has learned. A suitable sentence is often a true one too, but nothing in the prediction itself checks reality. When it states something false with confidence, we call it a **hallucination**. Connecting it to sources, as in RAG, reduces the problem without removing it.

**Myth 2: "Machines are objective."** A model learns from data written and selected by people. A well-known study of commercial systems that classify gender from face photos found the highest error rate on darker-skinned women, at up to 34.7%, while the error on lighter-skinned men was at most 0.8% [1]. The overall accuracy hid that gap.

**Myth 3: "It will take every job" or "it will not affect any job".** Both are simplifications. Tools automate **tasks** within a job, and rarely the whole job. The effect differs a great deal between fields, and long-term forecasts are uncertain.

**Myth 4: "You need a supercomputer."** Training the largest models really is expensive, but learning and experimenting are not. In this course you will train models on an ordinary computer, and most lessons work without a graphics card.

**Myth 5: "If it passed the exam, it understands."** The exam questions may have been in its training data. Or the model may have learned a side signal. This is known as **shortcut learning** [2]: a model recognises cows by the grass behind them, and then fails when it sees a cow on a beach.

**Real limits worth knowing:**

| Limit | What it means for you |
|---|---|
| Knowledge cut-off | It does not know what happened after its data was collected unless it searches |
| Sensitivity to wording | The answer may change if you rephrase the question |
| Weakness outside its distribution | It gets worse on examples unlike its training data |
| Hard to explain | It is difficult to know why it gave this particular answer |
| Privacy of inputs | What you type may be stored, so read the service's policy |

## Try it in code

Let us create a hallucination ourselves. We train a model that predicts the next word from the previous word alone, on four sentences that are **all true**, and then ask for every sentence it can produce:

```python
facts = [
    "Riyadh is the capital of Saudi-Arabia",
    "Cairo is the capital of Egypt",
    "Amman is the capital of Jordan",
    "Rabat is the capital of Morocco",
]

after = {}
for sentence in facts:
    words = sentence.split()
    for word, following in zip(words, words[1:]):
        if following not in after.setdefault(word, []):
            after[word].append(following)

def continuations(word):
    if word not in after:
        return [[word]]
    return [[word] + rest for following in after[word] for rest in continuations(following)]

generated = [" ".join(s) for first in ("Riyadh", "Cairo", "Amman", "Rabat") for s in continuations(first)]
true = [s for s in generated if s in facts]
print("sentences it can generate:", len(generated))
print("true:", len(true), " false:", len(generated) - len(true))
print("example:", next(s for s in generated if s not in facts))
```

```text
sentences it can generate: 16
true: 4  false: 12
example: Riyadh is the capital of Egypt
```

The model never read a single lie, yet most of what it can say is false. Each sentence it produces is grammatical, because each pair of neighbouring words appeared together in training. But by the time it reaches the word "of", it has forgotten which city it started with.

Large models see a much longer context, so they avoid this simple error. The principle remains: **fluency is not evidence of truth**.

## Common mistakes

- **Asking the model "are you sure?" and accepting the reply.** It may change a correct answer or insist on a wrong one. Check an independent source.
- **Accepting a reference without opening it.** Models can invent paper titles that look real.
- **Pasting confidential data.** Do not put passwords or customer data into a service whose policy you do not know.
- **Judging from one try.** One success or one failure is not enough. Try dozens of examples.

## Exercises

**1.** Classify each use with the diagram. (a) Suggesting names for a cat. (b) Writing a function for which you have tests. (c) Deciding a child's medicine dose.

<details>
<summary>Solution</summary>

(a) Use it directly. (b) Use it, then run the tests. (c) Do not rely on it. Ask a doctor or a pharmacist.

</details>

**2.** In the code, how many true and how many false sentences become possible if you add a fifth city with its country?

<details>
<summary>Solution</summary>

There are $5 \times 5 = 25$ sentences, of which 5 are true and 20 are false. As facts are added, false combinations grow faster than true ones, because the model does not remember the city.

</details>

**3.** Suggest a change that would stop the model making mistakes on these sentences, and then name its drawback.

<details>
<summary>Solution</summary>

Let it predict from everything since the city instead of one word. After "Riyadh is the capital of" only "Saudi-Arabia" is possible. The drawback is that it needs far more data, because each longer combination of words has to appear in training. You will study this problem in the lesson on n-gram models.

</details>

## Summary

- Fluency and confidence are not evidence of truth.
- Mistakes come from the way the model learns and from its data, not from deliberate "lying".
- Decide how to use it with two questions: what does a mistake cost, and can I check it?
- Overall accuracy can hide unfairness to a whole group, so examine each group separately.

## References

1. Buolamwini and Gebru (2018), [Gender Shades](https://proceedings.mlr.press/v81/buolamwini18a.html).
2. Geirhos et al. (2020), [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780).
3. Ji et al. (2022), [Survey of Hallucination in Natural Language Generation](https://arxiv.org/abs/2202.03629).
4. NIST, [AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework).

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/07-myths-and-limits.md) · [Previous: The life of a model, from idea to use](../01-ai-fundamentals/06-model-lifecycle.md) · [Next: Variables and data types](../02-python/01-variables-and-types.md)
<!-- /nav -->
