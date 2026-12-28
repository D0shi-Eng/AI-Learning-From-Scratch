<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/07-evaluating-rag.md) · [Previous: Chunking and reranking](../21-prompting-and-rag/06-chunking-and-reranking.md) · [Next: Assistant memory](../21-prompting-and-rag/08-memory.md)
<!-- /nav -->

# Evaluating RAG

## What you will learn

- Why a RAG system is not evaluated by trying a few questions and liking the answers.
- Retrieval metrics: hit in the top k, and mean reciprocal rank (MRR).
- Answer metrics: grounding in the source, overlap with a reference answer, and error analysis.

## The problem

You built a RAG system, tried five questions, and the answers were good. Then you changed the chunk size to improve something. Is the system better or worse now? You do not know, unless you try the same questions again and compare with numbers. Worse: the system may retrieve the right chunk and then write an answer that is not in it. Or retrieve a wrong chunk and write a convincing answer from it. Two different errors, each needing a metric.

## An everyday example

A restaurant kitchen: if a dish is bad, either the ingredients were wrong (from the store room) or the cook spoiled correct ingredients. A good manager checks the two separately: did the right ingredients arrive? And were they cooked faithfully? In RAG, retrieval is the store room, and generation is the cook.

## The idea in a picture

```mermaid
flowchart LR
    G["Fixed set: question + right source + reference answer"] --> R["Retrieval: did the source come? hit@k and MRR"]
    G --> A["Answer: grounded in the chunks? matches the reference?"]
    R --> E["Error analysis: why did it fail?"]
    A --> E
```

## Explanation

**The golden set.** The foundation of every evaluation: a fixed set of questions, each with its right source, and preferably a reference answer too. The questions are written the way users write them, not by copying sentences from the documents, or the search becomes misleadingly easy. We run every version of the system on the same set and compare the numbers. In this module we used 20 questions; in production you need hundreds, because small differences on a small set may be luck.

**Retrieval metrics.** "Hit at k" (hit@k): the share of questions whose right source appeared among the first k results. And MRR: the average of $1/\text{rank of the right source}$; first place gives 1, second 0.5, absent 0. MRR rewards the source appearing early. And if the system puts the first 3 chunks in the prompt, hit@3 is the metric closest to what the model actually sees.

**Grounding in the source.** An answer is "grounded" if every piece of information in it is in the retrieved chunks. A simple metric: the share of the answer's important words that appear in the chunks. An answer copied from the chunk scores 1, and an answer that added its own number drops. This metric exposes hallucination even when the answer looks right. Real tools use a language model as a judge that splits the answer into claims and checks each one (module 18), but the idea is the same.

**Error analysis.** Numbers say "how much", and error analysis says "why". Show the questions that failed and what was retrieved instead of the right source. You will find patterns: synonyms keyword search does not catch, a topic explained in several lessons, or an ambiguous question. Each pattern suggests a specific improvement, instead of random trial and error.

## Work it out by hand

Three questions: the right source came in places 1 and 3, and was absent for the third. hit@1 = $1/3$, hit@5 = $2/3$, and MRR = $(1 + 1/3 + 0)/3 = 0.44$. And an answer with 8 important words, 6 of them in the retrieved chunks: grounding is $6/8 = 0.75$; two words came from outside the source and must be checked.

## Try it in code

```python
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from labs.rag import QUESTIONS, course_chunks, score_rankings, words

ranks = [1, 3, None]
print(f"by hand: hit@1 {sum(r == 1 for r in ranks) / 3:.2f}, hit@5 {sum(bool(r) and r <= 5 for r in ranks) / 3:.2f}, "
      f"MRR {np.mean([1 / r if r else 0 for r in ranks]):.2f}")

pieces = course_chunks(200)
vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
matrix = vectorizer.fit_transform([text for _, text in pieces])
retrieve = lambda q: list(np.argsort(-(matrix @ vectorizer.transform([q]).T).toarray()[:, 0])[:50])
metrics = score_rankings(lambda q: [pieces[i][0] for i in retrieve(q)])
print(f"course questions: hit@1 {metrics['hit@1']:.2f}, hit@5 {metrics['hit@5']:.2f}, MRR {metrics['MRR']:.2f}")

print("\nerror analysis: questions whose source was not first")
for question, wanted in QUESTIONS:
    got = list(dict.fromkeys(pieces[i][0] for i in retrieve(question)))
    if got[0] != wanted:
        place = got.index(wanted) + 1 if wanted in got else "absent"
        print(f"- {question[:58]:58} right source at place {place}; first was {got[0]}")

def grounding(answer, context):
    important = [w for w in words(answer) if w not in ENGLISH_STOP_WORDS]
    found = set(words(context))
    return sum(w in found for w in important) / len(important), [w for w in important if w not in found]

def overlap_f1(answer, reference):
    a, r = set(words(answer)) - ENGLISH_STOP_WORDS, set(words(reference)) - ENGLISH_STOP_WORDS
    common = len(a & r)
    return 0.0 if not common else 2 * common / (len(a) + len(r))   # the balance of word precision and recall

question = "why does the agent store past steps and train on random batches"
context = " ".join(pieces[i][1] for i in retrieve(question)[:3])
reference = "Consecutive steps are correlated, so a replay memory stores past steps and training uses random batches from it."
answers = {
    "copied from the source": "Keep the last thousands of steps in a memory and train on random batches from it.",
    "adds an invented number": "DeepMind stored exactly 7 million steps on 512 GPUs and sampled batches.",
    "off topic": "Temperature below 1 makes the model pick the likeliest word.",
}
print()
for name, answer in answers.items():
    score, missing = grounding(answer, context)
    print(f"{name:24} grounding {score:.2f}  F1 vs reference {overlap_f1(answer, reference):.2f}  not in source: {missing}")
```

```text
by hand: hit@1 0.33, hit@5 0.67, MRR 0.44
course questions: hit@1 0.65, hit@5 0.90, MRR 0.76

error analysis: questions whose source was not first
- why does a model that memorised its training data fail on  right source at place 22; first was 18-evaluation/01-why-evaluate
- how do I stop information from the test set leaking into t right source at place 2; first was 18-evaluation/01-why-evaluate
- why is generating text faster when we keep the keys and va right source at place 2; first was 19-optimization/06-serving-throughput
- how many gigabytes does a 7 billion parameter model need i right source at place 2; first was 16-train-from-scratch/06-estimate-memory-and-time
- how are gradients passed backwards through the layers with right source at place 4; first was 03-mathematics/06-gradients-and-chain-rule
- is the difference between two models real or just luck     right source at place 3; first was 05-machine-learning/11-model-selection
- why do we split a big model's weights across several GPUs  right source at place absent; first was 10-transformers/01-why-attention

copied from the source   grounding 1.00  F1 vs reference 0.47  not in source: []
adds an invented number  grounding 0.20  F1 vs reference 0.19  not in source: ['deepmind', 'stored', 'exactly', '7', 'million', '512', 'gpus', 'sampled']
off topic                grounding 0.43  F1 vs reference 0.00  not in source: ['temperature', 'makes', 'likeliest', 'word']
```

The hand calculation matches. On the course questions, the right source came first for about two thirds of the questions. Error analysis reveals why the others failed, and there are two kinds. The first kind: another lesson that really explains the same topic came first, such as the mathematics lesson on the chain rule before the backpropagation lesson, and the memory-estimation lesson before the VRAM lesson. This is not a complete error; it means the "right source" can be more than one, and our golden set sometimes needs a list of acceptable sources rather than one. The second kind is a real failure: the question about splitting weights across several GPUs did not find its lesson at all, and the overfitting question found its lesson far down. The cause in both is different words: the question says "memorised" and the lesson says "overfitting". This is what embedding models that understand synonyms solve. In evaluating answers: the copied answer is fully grounded, the answer that invented numbers was exposed by the metric through the words not in the source, and the off-topic answer is low on both metrics.

## Common mistakes

- **Evaluating with a few questions you tried yourself.** Use a fixed, varied set.
- **Questions copied from the documents.** They make search misleadingly easy.
- **Measuring the answer alone.** You will not know whether the error comes from retrieval or generation.
- **One right source per question when several documents cover it.** You count correct answers as errors.
- **Numbers without error analysis.** You know you failed, not why.

## Exercises

**1.** The right source came in places 2, 2, 1 and 4. What is the MRR?

<details>
<summary>Solution</summary>

$(0.5 + 0.5 + 1 + 0.25)/4 = 0.5625$.

</details>

**2.** An answer of 10 important words, all 10 in the chunks. Is it necessarily correct?

<details>
<summary>Solution</summary>

No. It is grounded in the chunks, but the chunks themselves may be wrong or may not answer the question; so we also measure retrieval and overlap with the reference.

</details>

**3.** The system puts only the first two chunks in the prompt. Which retrieval metric matters most to you?

<details>
<summary>Solution</summary>

hit@2: anything after second place the model never sees.

</details>

## Summary

- Evaluate retrieval and answer separately, on a fixed set.
- hit@k and MRR for retrieval, grounding and overlap for the answer.
- We measured: the grounding metric exposed an answer that invented numbers.
- Error analysis revealed two kinds: other correct lessons, and real failures caused by synonyms.

## References

1. Es et al. (2023), [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217)
2. Rajpurkar et al. (2016), [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250)
3. Voorhees (1999), [The TREC-8 Question Answering Track Report](https://trec.nist.gov/pubs/trec8/papers/qa_report.pdf)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/07-evaluating-rag.md) · [Previous: Chunking and reranking](../21-prompting-and-rag/06-chunking-and-reranking.md) · [Next: Assistant memory](../21-prompting-and-rag/08-memory.md)
<!-- /nav -->
