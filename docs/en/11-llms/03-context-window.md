<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/03-context-window.md) · [Previous: Temperature and sampling](../11-llms/02-sampling-and-temperature.md) · [Next: KV cache](../11-llms/04-kv-cache.md)
<!-- /nav -->

# The context window

## What you will learn

- What the context window is, and why it has a limit.
- What happens when text is longer than the window, and ways to deal with it.
- A measurement: how our model's loss drops as it sees more context.

## The problem

The model remembers nothing between one call and the next. All it "knows" about the conversation is the text given to it now: system instructions, previous messages, files and the last question. All of this must fit in a context window limited to a number of tokens. Our model has 256 tokens, commercial models from thousands to millions. Whatever falls outside the window does not exist for the model.

## An everyday example

A phone call with someone who has no long-term memory, but reads a written transcript of the whole call before each reply. If their sheet holds two pages and the call grows to ten pages, you must decide: give them only the last two pages, a summary of everything, or the most important passages.

## The idea in a picture

```mermaid
flowchart LR
    D["A long text: 10,000 tokens"] --> W1["Truncate: last 256 tokens"]
    D --> W2["Summarise the oldest"]
    D --> W3["Retrieve the relevant passages (RAG)"]
    W1 --> M["Model: 256 window"]
    W2 --> M
    W3 --> M
```

## Explanation

**Why the limit?** Three reasons. First: attention cost grows with the square of the length, as we measured in module 10. Second: KV cache memory grows linearly with length, and becomes larger than the model itself at long contexts. Third: the model was trained only on windows of a certain length, and it never saw farther positions; in our model with learned positions, position 257 has no embedding at all.

**Context helps.** The more text the model sees before a token, the more accurate its prediction: it knows the topic, the names mentioned and the style. The first token in the window is predicted with no context at all, so its loss is high. We measure this directly on our model.

**When text is too long.** The simplest way is truncation: keep the newest and drop the oldest, which is what `model.generate` in our model does with `tokens[:, -context:]`. But important instructions at the start may be lost. Alternatives: summarise old parts, or retrieve only the relevant passages (RAG, in module 21). And even in models with very long contexts, the ability to use information in the middle is weaker than at the start and end.

## Work it out by hand

An 8192-token window. System instructions are 500 tokens, a document 6000, and the question 100. That leaves $8192 - 6600 = 1592$ tokens for the answer. At an average of 1.65 tokens per English word with our tokenizer, that is about 950 words. If the document were 9000 tokens, it would not fit at all, and must be truncated, summarised or retrieved in parts.

## Try it in code

```python
import torch
from labs.llm.model import GPT, Config

torch.manual_seed(0)
model = GPT(Config(vocab=100, context=16, width=32, layers=2, heads=2)).eval()
print("context:", model.config.context, "positions table:", tuple(model.positions.weight.shape))
try:
    model(torch.randint(0, 100, (1, 20)))
    print("20 tokens accepted")
except IndexError:
    print("20 tokens in a 16-token model: IndexError, position 16 has no embedding")

long_prompt = torch.randint(0, 100, (1, 40))
out = model.generate(long_prompt, 5, temperature=0)
print("generate() keeps only the last 16 tokens, so 40 + 5 tokens work:", tuple(out.shape))
early_change = long_prompt.clone()
early_change[0, 0] = (early_change[0, 0] + 1) % 100
print("changing token 0 of 40 changes nothing (it fell out of the window):",
      torch.equal(model.generate(early_change, 5, temperature=0)[0, -5:], out[0, -5:]))

def budget(window, system, document, question):
    left = window - system - document - question
    return f"{left} tokens left for the answer" if left > 0 else f"does not fit, {-left} tokens over"
print("8192 window:", budget(8192, 500, 6000, 100))
print("8192 window, longer document:", budget(8192, 500, 9000, 100))
```

```text
context: 16 positions table: (16, 32)
20 tokens in a 16-token model: IndexError, position 16 has no embedding
generate() keeps only the last 16 tokens, so 40 + 5 tokens work: (1, 45)
changing token 0 of 40 changes nothing (it fell out of the window): True
8192 window: 1592 tokens left for the answer
8192 window, longer document: does not fit, 1408 tokens over
```

The model with context 16 rejects 20 tokens because the positions table ends at 15, and `generate` avoids this by truncating, so changing the first of forty tokens changed nothing: it fell out of the window. Now the measurement on the ten-million model: we take 64 windows of validation data of length 256 and compute the mean loss by the token's position in the window.

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and the token files on the author's machine -->
```python
import numpy as np
from labs.llm.report import load

llm, _ = load("runs/10m/best.pt", "cpu")
valid = np.fromfile("datasets/tokens/valid.bin", dtype=np.uint16)
windows = torch.from_numpy(np.stack([valid[s:s + 257] for s in range(0, 64_000, 1000)]).astype(np.int64))
with torch.no_grad():
    logits = llm(windows[:, :-1])
    loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), windows[:, 1:], reduction="none").mean(0)
for start, end in ((0, 1), (1, 2), (2, 4), (4, 16), (16, 64), (64, 256)):
    print(f"tokens seen before: {start:3}-{end - 1:3}  mean loss {loss[start:end].mean():.2f}")
```

```text
tokens seen before:   0-  0  mean loss 5.52
tokens seen before:   1-  1  mean loss 5.34
tokens seen before:   2-  3  mean loss 4.69
tokens seen before:   4- 15  mean loss 4.27
tokens seen before:  16- 63  mean loss 3.97
tokens seen before:  64-255  mean loss 3.86
```

The first token in the window, with no context, has a loss above 5.5, meaning the model chooses as if among about 250 tokens. After 64 tokens of context the loss drops below 3.9, as if among 50 tokens. The improvement slows: the first four tokens give the biggest gain, and after that improvement comes slowly. This is why researchers evaluate models on full windows, and why long context helps.

## Common mistakes

- **Putting important instructions at the start of a long conversation and then truncating them.** Re-insert or summarise them.
- **Thinking the model remembers earlier conversations.** Memory is whatever is sent in the window.
- **Counting the limit in words.** The limit is in tokens, and Arabic costs more tokens.
- **Filling the whole window with input.** The answer needs tokens inside the same window too.
- **Thinking longer context is always better.** Information in the middle is used less well, and the cost is higher.

## Exercises

**1.** A 4096 window, 300 tokens of instructions, a 50-token question, and we want 1000 tokens for the answer. What is the largest document that fits?

<details>
<summary>Solution</summary>

$4096 - 300 - 50 - 1000 = 2746$ tokens.

</details>

**2.** A loss of 5.5 is equivalent to guessing among how many tokens?

<details>
<summary>Solution</summary>

$e^{5.5} \approx 245$ tokens.

</details>

**3.** Why is dropping the oldest usually better than dropping the newest?

<details>
<summary>Solution</summary>

Because the tokens near the question are more relevant to it, and because the answer continues the end of the text.

</details>

## Summary

- The window is everything the model sees, and it is limited in tokens.
- The limit comes from attention cost, KV memory and training at a set length.
- When text is too long: truncate, summarise or retrieve.
- We measured: loss drops from 5.5 with no context to below 3.9 after 64 tokens.

## References

1. Liu et al. (2023), [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)
2. Peng et al. (2023), [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)
3. Lewis et al. (2020), [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/11-llms/03-context-window.md) · [Previous: Temperature and sampling](../11-llms/02-sampling-and-temperature.md) · [Next: KV cache](../11-llms/04-kv-cache.md)
<!-- /nav -->
