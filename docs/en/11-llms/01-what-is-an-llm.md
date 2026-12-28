<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/01-what-is-an-llm.md) · [Previous: Efficient attention](../10-transformers/08-efficient-attention.md) · [Next: Temperature and sampling](../11-llms/02-sampling-and-temperature.md)
<!-- /nav -->

# What is a large language model?

## What you will learn

- What exactly a large language model is: a machine that gives a probability distribution over the next token, called again and again.
- The three stages of making one: pretraining, instruction tuning and preference tuning.
- What our small model actually "knows", and what it does not.

## The problem

ChatGPT, Claude and Gemini seem to think and talk. But inside, each does one repeated thing: read the text so far, give every token in its vocabulary a probability of being next, then a token is chosen and appended, and the process repeats. Understanding this simple fact explains their abilities, and also their strange mistakes.

## An everyday example

The sentence-completion game: I say "in the morning I drink a cup of..." and you say "coffee" or "tea". You did not think long, but you have seen thousands of similar sentences. Now imagine a player who has read trillions of words: they would complete sentences with astonishing accuracy, even sentences like "solve 2x + 3 = 7: x =". To complete that, they must have learned something like arithmetic.

## The idea in a picture

```mermaid
flowchart TB
    P["Pretraining: next token on trillions of tokens"] --> S["Instruction tuning: question and answer"]
    S --> R["Preference tuning: which answer is better?"]
    R --> A["An assistant"]
```

## Explanation

**Pretraining.** A decoder transformer, like the one we built in module 10, is trained on one objective: the next token, on as much text as possible. This is where it learns language, facts, style and patterns of reasoning. This stage uses most of the compute: weeks on thousands of GPUs. The result is a "base model" that continues text, but does not necessarily answer questions: ask it a question and it may continue with more questions.

**Instruction tuning.** We continue training on examples in conversation form: a user's question and a good answer. The data is much smaller, but it teaches the model the role of an assistant. We did this in module 17 with LoRA on our model.

**Preference tuning.** We show two answers to the same question, humans or a model choose the better one, and we train the model to prefer answers like it: RLHF or DPO. This is where it learns to be helpful, honest and to refuse harm. We detail this in module 15.

**What does "large" mean?** There is no official threshold. Our model has 10 million parameters, GPT-2 had 1.5 billion, and the largest open models today have hundreds of billions. Size brings abilities absent in small models: following complex instructions, translating without special training, programming. But the mechanism is the same, and our small model is enough to see all its parts.

## Work it out by hand

How many times is the model called for a 200-token answer? Once per new token: 200 times. An 8-billion-parameter model needs about $2 \times 8 \times 10^9 = 1.6 \times 10^{10}$ operations per token, so the whole answer is about $3.2 \times 10^{12}$ operations. A GPU doing 50 trillion operations per second would theoretically finish in under a tenth of a second, but reading 16 GB of weights for each token is what really slows it, as we saw in module 20.

## Try it in code

```python
import numpy as np

# a tiny hand-written language model: next-word probabilities for each word
model = {
    "<start>": {"the": 0.7, "a": 0.3},
    "the": {"cat": 0.5, "dog": 0.3, "sun": 0.2},
    "a": {"cat": 0.4, "dog": 0.6},
    "cat": {"sleeps": 0.6, "eats": 0.4},
    "dog": {"barks": 0.7, "eats": 0.3},
    "sun": {"shines": 1.0},
    "sleeps": {"<end>": 1.0}, "eats": {"<end>": 1.0}, "barks": {"<end>": 1.0}, "shines": {"<end>": 1.0},
}

def generate(choose):
    word, words = "<start>", []
    while True:
        options = model[word]
        word = choose(options)
        if word == "<end>":
            return " ".join(words)
        words.append(word)

greedy = lambda options: max(options, key=options.get)
print("greedy, always the most likely:", generate(greedy))
rng = np.random.default_rng(0)
sample = lambda options: rng.choice(list(options), p=list(options.values()))
print("sampled five times:", [generate(sample) for _ in range(5)])

def probability(sentence):
    words = ["<start>"] + sentence.split() + ["<end>"]
    return np.prod([model[a].get(b, 0.0) for a, b in zip(words, words[1:])])
for s in ("the cat sleeps", "a dog barks", "the sun barks"):
    print(f"P('{s}') = {probability(s):.3f}")
```

```text
greedy, always the most likely: the cat sleeps
sampled five times: ['the cat sleeps', 'a dog barks', 'the sun shines', 'a cat eats', 'a dog barks']
P('the cat sleeps') = 0.210
P('a dog barks') = 0.126
P('the sun barks') = 0.000
```

This is all a language model does, but with a small hand-written table instead of a transformer with billions of parameters. Greedy choice always gives the same sentence, sampling gives variety. And the model gives a probability to any sentence; "the sun barks" has probability zero because it is not in its table. Now our real ten-million-parameter model:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model on the author's machine -->
```python
import torch
from pathlib import Path
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
llm, _ = load("runs/10m/best.pt", "cpu")
print(f"parameters: {llm.count():,}, vocabulary: {llm.config.vocab}, context: {llm.config.context}")
prompt = "The city of"
tokens = torch.tensor([tokenizer.encode(prompt)])
with torch.no_grad():
    probabilities = llm(tokens)[0, -1].softmax(-1)
top = probabilities.topk(5)
print("next-token candidates:", [(tokenizer.decode([i]), round(p, 3)) for p, i in zip(top.values.tolist(), top.indices.tolist())])
print("greedy continuation:", repr(tokenizer.decode(llm.generate(tokens, 25, temperature=0)[0].tolist())))
```

```text
parameters: 10,101,760, vocabulary: 8192, context: 256
next-token candidates: [(' S', 0.072), (' B', 0.053), (' L', 0.047), (' K', 0.039), (' N', 0.036)]
greedy continuation: 'The city of Santa Cruz de la Loire in the northwest of France.\nThe city of Sant'
```

The model gave a distribution over 8192 tokens, and the top five are first letters of city names such as S, B and L, because most city names are rare and the tokenizer splits them into pieces starting with a letter. None exceeds 8%: after "The city of" there are many sensible options. The greedy continuation is a well-formed English sentence in Wikipedia style, but its content is invented: the model learned what sentences look like, not which are true. This is the difference between a ten-million-parameter model and one with tens of billions.

## Common mistakes

- **Thinking the model searches a database.** It generates from its weights, not by retrieving stored text.
- **Treating a base model as an assistant.** Without instruction tuning, it only continues text.
- **Thinking the answer is written all at once.** It is written token by token, and each token affects what follows.
- **Measuring intelligence by parameter count alone.** Data and tuning quality matter just as much.
- **Forgetting that a "token" is not a word.** Limits, prices and context are all in tokens.

## Exercises

**1.** What is the probability of "a cat eats" in our hand-written model?

<details>
<summary>Solution</summary>

$0.3 \times 0.4 \times 0.4 \times 1.0 = 0.048$.

</details>

**2.** How many calls does the model need to write a 500-token answer?

<details>
<summary>Solution</summary>

500 calls, one per token, after an initial pass over the question.

</details>

**3.** Why does a base model sometimes continue your question with more questions?

<details>
<summary>Solution</summary>

Because it saw many lists of questions in training, and what most often follows a question in such text is another question. Instruction tuning changes that.

</details>

## Summary

- A language model gives a distribution over the next token and is called for each token.
- It is made in stages: pretraining, then instruction tuning, then preference tuning.
- Our small model masters the shape of language and invents the content.
- Abilities grow with size and data; the mechanism is the same.

## References

1. Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
2. Brown et al. (2020), [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
3. Ouyang et al. (2022), [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/01-what-is-an-llm.md) · [Previous: Efficient attention](../10-transformers/08-efficient-attention.md) · [Next: Temperature and sampling](../11-llms/02-sampling-and-temperature.md)
<!-- /nav -->
