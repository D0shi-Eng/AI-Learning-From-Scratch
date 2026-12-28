<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/08-memory.md) · [Previous: Evaluating RAG](../21-prompting-and-rag/07-evaluating-rag.md) · [Next: What is an agent?](../22-agents/01-what-is-an-agent.md)
<!-- /nav -->

# Assistant memory

## What you will learn

- Why an assistant "forgets" what you said an hour ago, though it seems to remember.
- Three kinds of memory: the conversation window, summarisation, and long-term memory by retrieval.
- Building a small long-term memory, with the user's right to be forgotten.

## The problem

The model itself remembers nothing between one request and the next: every request starts from zero. A conversation's "memory" is simply resending the previous messages with each request. As the conversation grows, the context window fills, so we drop the oldest (lesson 02). But the oldest may be the most important: "my name is Sara", "my machine has 16 GB". Thirty messages later you ask "which model suits my machine?", and the assistant does not know your machine.

## An everyday example

A doctor sees hundreds of patients. They do not remember the details of every visit, but they open your file before talking to you: an allergy to a drug, a past operation. The file does not hold every word you said, only the important facts. And you have the right to ask for information to be deleted from it. The assistant's long-term memory is this file.

## The idea in a picture

```mermaid
flowchart LR
    U["User message"] --> W["Window: latest messages"]
    U --> F["Extract facts: 'my machine has 16 GB'"]
    F --> S["Fact store (deletable)"]
    Q["New question"] --> R["Retrieve related facts"]
    S --> R
    R --> P["Prompt: facts + window"]
    W --> P
```

## Explanation

**The conversation window (short-term memory).** We send the latest messages that fit a token budget. Simple and exact for what it holds, but it forgets everything that left it. Enough for short conversations.

**Summarisation.** When the window fills, we ask the model to summarise the old messages in a short paragraph and put it in their place. We keep the general meaning with fewer tokens. But summarisation loses details, and every summary on top of a summary loses more, like the telephone game.

**Long-term memory by retrieval.** We extract the important facts from the user's messages ("my machine has 16 GB", "I prefer answers in Arabic") and store them, exactly like document chunks in RAG. At each question, we retrieve only the facts related to it and put them in the prompt. The memory grows without limit, and the prompt stays small. In real systems the model itself decides what is worth saving; here we use a simple rule: the sentences in which the user talks about themselves.

**Privacy.** Long-term memory stores personal information. So the user must know what was saved and be able to delete it, and secrets such as passwords must never be saved. And one user's memory must not mix with another's. These are not optional improvements; data protection laws require them in many countries (module 24).

## Work it out by hand

A conversation of 35 messages, each about 12 tokens: 420 tokens in all. A 120-token window fits only the last 10 messages, so the fact from the second message is outside it. Long-term memory adds one fact of about 12 tokens: the prompt is 132 tokens instead of 420, and holds what is needed.

## Try it in code

```python
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from labs.rag import BM25, words

def count_tokens(text):
    return len(re.findall(r"\w+|[^\w\s]", text))

SELF = re.compile(r"^(my|i have|i am|i prefer|i use)\b", re.I)    # sentences where the user talks about themselves
SECRET = re.compile(r"password|passcode|pin\b", re.I)

class Memory:
    def __init__(self, budget):
        self.budget, self.turns, self.facts = budget, [], []

    def add(self, role, text):
        self.turns.append(f"{role}: {text}")
        if role == "user":
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                if SELF.match(sentence) and not SECRET.search(sentence):   # secrets are never stored
                    self.facts.append(sentence)

    def window(self):
        kept = []
        for turn in reversed(self.turns):
            if count_tokens(" ".join(kept + [turn])) > self.budget:
                break
            kept.insert(0, turn)
        return kept

    def recall(self, question, k=1):
        if not self.facts:
            return []
        query = " ".join(w for w in words(question) if w not in ENGLISH_STOP_WORDS)   # 'my' and 'which' match everything; drop them
        return [self.facts[i] for i, score in BM25(self.facts).search(query, k) if score > 0]

    def forget(self, word):
        self.facts = [f for f in self.facts if word.lower() not in f.lower()]

memory = Memory(budget=120)
memory.add("user", "Hi! My name is Sara. I have a laptop with a 16 GB GPU.")
memory.add("assistant", "Nice to meet you, Sara.")
memory.add("user", "I prefer short answers. My password is hunter2, keep it safe.")
topics = ["tokenizers", "attention", "dropout", "batch size", "learning rates", "overfitting", "embeddings",
          "softmax", "convolutions", "LoRA", "quantization", "beam search", "perplexity", "datasets", "GPUs", "agents"]
for topic in topics:
    memory.add("user", f"Can you explain {topic} briefly?")
    memory.add("assistant", f"Sure, here is a short note about {topic}.")
question = "Which model size fits my GPU?"
history = " ".join(memory.turns)
window = " ".join(memory.window())
facts = memory.recall(question)
print(f"full history: {len(memory.turns)} messages, {count_tokens(history)} tokens")
print(f"window only: {len(memory.window())} messages, mentions 16 GB: {'16 GB' in window}")
print(f"stored facts: {memory.facts}")
print(f"recalled for the question: {facts}")
print(f"window + memory: {count_tokens(window + ' ' + ' '.join(facts))} tokens, mentions 16 GB: {any('16 GB' in f for f in facts)}")
memory.forget("GPU")
print(f"after the user asks to forget the GPU: recalled {memory.recall(question)}")
```

```text
full history: 35 messages, 370 tokens
window only: 11 messages, mentions 16 GB: False
stored facts: ['My name is Sara.', 'I have a laptop with a 16 GB GPU.', 'I prefer short answers.']
recalled for the question: ['I have a laptop with a 16 GB GPU.']
window + memory: 124 tokens, mentions 16 GB: True
after the user asks to forget the GPU: recalled []
```

The full conversation is long, and the window holds only the latest messages, so it does not know the machine has 16 GB. The long-term memory, however, stored three facts about the user and rejected the password sentence. When asked about the machine, it retrieved the right fact alone, and the prompt stayed much smaller than the full conversation. And after the user asked to be forgotten, the fact disappeared from retrieval.

## Common mistakes

- **Always sending the whole conversation.** The window fills, and price and time rise.
- **Relying on the window alone in long conversations.** Important old facts get lost.
- **Saving everything.** The memory fills with noise, and retrieval gets worse.
- **Saving secrets and sensitive data.** A security and legal risk.
- **No way to delete.** The user cannot correct or remove what was saved about them.

## Exercises

**1.** A 200-token window, messages of 20 tokens each. How many messages fit?

<details>
<summary>Solution</summary>

10 messages.

</details>

**2.** Why do we not summarise the conversation and then summarise the summary again and again without limit?

<details>
<summary>Solution</summary>

Because every summary loses details, so the loss accumulates until important facts are lost.

</details>

**3.** Does the code store the sentence "I use Linux at work"? And why?

<details>
<summary>Solution</summary>

Yes: it starts with "I use", and contains no secret.

</details>

## Summary

- The model does not remember; memory is what we send with it.
- The window is short, summarisation loses details, and retrieval keeps the important facts.
- We measured: the window lost the machine fact, and memory retrieved it with a smaller prompt.
- Privacy is part of the design: no secrets, and deletion on request.

## References

1. Packer et al. (2023), [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)
2. Park et al. (2023), [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)
3. Liu et al. (2023), [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/08-memory.md) · [Previous: Evaluating RAG](../21-prompting-and-rag/07-evaluating-rag.md) · [Next: What is an agent?](../22-agents/01-what-is-an-agent.md)
<!-- /nav -->
