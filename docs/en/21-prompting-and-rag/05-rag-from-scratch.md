<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/05-rag-from-scratch.md) · [Previous: Vector search](../21-prompting-and-rag/04-vector-search.md) · [Next: Chunking and reranking](../21-prompting-and-rag/06-chunking-and-reranking.md)
<!-- /nav -->

# RAG from scratch

## What you will learn

- Why a model errs on information it never saw, and how retrieval (RAG) fixes that.
- Building a full RAG system that answers questions from the lessons of this very course.
- Citing the source, and saying "I don't know" when there is no answer.

## The problem

A language model knows only what was in its training data. It does not know your company's policy, your internal documents, or what changed after its training date. And if you ask it, it usually will not say "I don't know"; it will invent a convincing answer (module 11, hallucination). Retraining it on your documents is expensive, and you must repeat it with every change. Is there a cheaper way to make it answer from your documents, and tell you where the answer came from?

## An everyday example

An "open book" exam: you are not asked to memorise the whole book, but to know where to look in it, then write the answer from the right page and cite its number. The student who searches well beats the one who tries to remember. RAG turns every question into an open-book exam: search first, then answer from what you found.

## The idea in a picture

```mermaid
flowchart TB
    D["Documents"] --> C["Chunks + vectors (once)"]
    Q["Question"] --> R["Retrieve nearest chunks"]
    C --> R
    R --> P["Prompt: question + chunks + 'answer only from these'"]
    P --> M["Model: answer with source"]
```

## Explanation

**The idea.** RAG stands for "retrieval-augmented generation". Before the model answers, we search our documents for the chunks nearest to the question and put them in the prompt with an instruction: "answer only from the following text, cite the source, and if you do not find the answer, say you don't know". The model does not need to know the information; it only needs to read and phrase it.

**Indexing (once).** We cut the documents into small chunks, because the prompt cannot fit whole documents, and because a small focused chunk is closer to the question than a whole chapter. Then we turn each chunk into a vector and store it (the previous lesson). In this lesson we use TF-IDF vectors: they give each word a weight by its rarity, and they work without any trained model. Real systems use stronger embedding models that understand synonyms.

**Retrieval and generation.** For each question: turn it into a vector, take the three nearest chunks, and build the prompt with clear source numbers. Then the model writes the answer. Here we do not use a language model, so that the code runs anywhere; we use a simple "extractive reader": it picks, from the retrieved chunks, the sentence that shares the most important words with the question. This is what question-answering systems did before large language models, and it is enough to see where the answer comes from and from which source.

**"I don't know".** If the highest similarity score is very low, the documents probably do not cover the question. The honest answer then is "I don't know", not an answer from outside the documents. Without this threshold, the system answers confidently from a chunk unrelated to the question. But, as we will measure, the threshold alone is not enough.

## Work it out by hand

A question: "why does the agent store its past steps?". Its important words: store, agent, past, steps. A first sentence from a retrieved chunk contains "agent" and "steps": score 2. A second sentence contains "store the last thousands of steps in a memory" plus "agent" and "past": score 3. The reader picks the second and cites its source: the DQN lesson.

## Try it in code

```python
import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from labs.rag import QUESTIONS, course_chunks, words

pieces = course_chunks(200)                                     # 200-word chunks of prose from modules 00 to 20
vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
matrix = vectorizer.fit_transform([text for _, text in pieces])   # indexing, once
print(f"indexed {len({key for key, _ in pieces})} lessons as {len(pieces)} chunks")

def retrieve(question, k=3):
    scores = (matrix @ vectorizer.transform([question]).T).toarray()[:, 0]
    best = np.argsort(-scores)[:k]
    return [(pieces[i], float(scores[i])) for i in best]

def build_prompt(question, hits):
    sources = "\n\n".join(f"[{n}] ({key})\n{text}" for n, ((key, text), _) in enumerate(hits, 1))
    return f"Answer only from the sources below and cite the source number. If they do not contain the answer, say you don't know.\n\n{sources}\n\nQuestion: {question}"

def read(question, hits):
    wanted = {w for w in words(question) if w not in ENGLISH_STOP_WORDS}
    best = (0, None, None)
    for n, ((key, text), _) in enumerate(hits, 1):
        for sentence in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")):
            overlap = len(wanted & set(words(sentence)))          # how many important words it shares with the question?
            if overlap > best[0]:
                best = (overlap, sentence.strip(), f"[{n}] {key}")
    return best[1], best[2]

question = "why does the agent store past steps and train on random batches"
print(build_prompt(question, retrieve(question))[:150].replace("\n", " ") + " ...")
for question in (question, "how does temperature change which word the model picks"):
    sentence, source = read(question, retrieve(question))
    print(f"\nQ: {question}\n   source {source}\n   A: {sentence[:170]}")

outside = ["how do I bake sourdough bread at home", "who won the football world cup in 2010",
           "what is the best season to plant tomatoes", "how do I renew my passport", "what is the capital city of Peru"]
inside_scores = [retrieve(q, 1)[0][1] for q, _ in QUESTIONS]
outside_scores = [retrieve(q, 1)[0][1] for q in outside]
print(f"\nbest score for {len(QUESTIONS)} course questions: {min(inside_scores):.2f} to {max(inside_scores):.2f}")
print(f"best score for {len(outside)} questions outside the course: {min(outside_scores):.2f} to {max(outside_scores):.2f}")
for threshold in (0.10, 0.15, 0.20):
    kept = sum(s >= threshold for s in inside_scores)
    refused = sum(s < threshold for s in outside_scores)
    print(f"threshold {threshold:.2f}: answers {kept}/{len(QUESTIONS)} course questions, refuses {refused}/{len(outside)} outside questions")
```

```text
indexed 162 lessons as 1046 chunks
Answer only from the sources below and cite the source number. If they do not contain the answer, say you don't know.  [1] (15-reinforcement-learning/ ...

Q: why does the agent store past steps and train on random batches
   source [1] 15-reinforcement-learning/04-deep-q-networks
   A: The fix: keep the last thousands of steps in a memory and train on random batches from it.

Q: how does temperature change which word the model picks
   source [2] 03-mathematics/10-logs-and-softmax
   A: Below 1, the differences grow and the model almost always picks the likeliest word.

best score for 20 course questions: 0.16 to 0.33
best score for 5 questions outside the course: 0.08 to 0.25
threshold 0.10: answers 20/20 course questions, refuses 1/5 outside questions
threshold 0.15: answers 20/20 course questions, refuses 2/5 outside questions
threshold 0.20: answers 13/20 course questions, refuses 4/5 outside questions
```

The system indexed the course lessons and answered both questions with a correct sentence plus the source number. The second came from the mathematics lesson on softmax, not the sampling lesson, and both explain temperature: the right source is not always unique. Notice the answer is a copied sentence, not a new phrasing: a real language model phrases it better, but the source of the information is the same. Then the most important part: the similarity scores of course questions and of questions outside it **overlap**. A question about Peru's capital scored higher than some course questions, because the course mentions capitals in its examples. So no threshold separates them perfectly: a low threshold answers outside questions, and a high one refuses questions the course covers. The score alone is a weak signal. Real systems add a second check: they ask the model to decide whether the chunks actually contain an answer, then measure that on a fixed set of questions (lesson 07).

## Common mistakes

- **No "I don't know" threshold.** The system confidently answers from an unrelated chunk.
- **Chunks that are too big.** They fill the prompt with irrelevant text and weaken similarity.
- **No source numbers.** The user cannot verify the answer.
- **Not re-indexing after the documents change.** The system answers from an old version.
- **Assuming RAG prevents hallucination completely.** The model may mix chunks or add its own; evaluate the answers (lesson 07).

## Exercises

**1.** What is the difference between RAG and retraining the model on the documents?

<details>
<summary>Solution</summary>

RAG puts the documents in the prompt at each question, so it updates instantly as documents change and cites the source; retraining changes the weights, is expensive, and cites no source.

</details>

**2.** Why do we put numbers on the sources in the prompt?

<details>
<summary>Solution</summary>

So the model can cite them and the user can verify the answer.

</details>

**3.** What happens if we raise the threshold too much?

<details>
<summary>Solution</summary>

The system says "I don't know" even for questions the documents cover.

</details>

## Summary

- RAG: search first, then answer from what you found, and cite the source.
- Index once, retrieve at each question.
- The "I don't know" threshold prevents answers from unrelated chunks.
- We measured: scores of questions inside and outside the course overlap, so a threshold alone is not enough.

## References

1. Lewis et al. (2020), [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
2. Karpukhin et al. (2020), [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)
3. Manning, Raghavan & Schütze (2008), [Introduction to Information Retrieval](https://doi.org/10.1017/CBO9780511809071)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/05-rag-from-scratch.md) · [Previous: Vector search](../21-prompting-and-rag/04-vector-search.md) · [Next: Chunking and reranking](../21-prompting-and-rag/06-chunking-and-reranking.md)
<!-- /nav -->
