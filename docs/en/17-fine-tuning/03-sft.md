<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/03-sft.md) · [Previous: Prepare instruction data](../17-fine-tuning/02-instruction-data.md) · [Next: LoRA from scratch](../17-fine-tuning/04-lora.md)
<!-- /nav -->

# SFT: instruction tuning

## What you will learn

- Training the model on instruction examples: full fine-tuning.
- Measuring accuracy per task before and after tuning.
- Choosing the learning rate and the number of steps for tuning.

## The problem

We have a model that knows language, and 4000 examples with a fixed template and mask. Full fine-tuning (SFT) continues training every weight on these examples. It looks simple, but its settings differ from pre-training: the data is much smaller, so a large learning rate erases what the model learned, and too many steps make it memorise the examples.

## An everyday example

A skilled surgeon moves to a related specialty. They do not go back to medical school but train for weeks on the new operations, carefully, so as not to forget their original skill. The small learning rate is that care.

## The idea in a picture

```mermaid
flowchart TB
    B["10M model"] -->|"600 steps, rate 0.0001"| S["Tuned model"]
    D["4000 masked examples"] --> S
    S --> A["Accuracy on 300 new examples"]
```

## Explanation

**The loop.** It is the same training loop with two differences: the batch comes from examples, not from the token file, and the loss is masked. The `tune` function in `labs/llm/finetune.py` picks 32 random examples each step, builds the batch with padding and mask, computes the loss on the answer and updates.

**The learning rate.** In pre-training we used 0.0015 for the ten-million model. For full fine-tuning we use 0.0001, fifteen times smaller. The rule of thumb is a tuning rate between a tenth and a thirtieth of the pre-training rate. We do not need a long warm-up, because the weights are already in a good region.

**The number of steps.** 600 steps with batches of 32 means the model saw each example about five times. The answer is short and the task narrow, so learning is quick. Going much further would lower the training loss without improving accuracy on new examples.

**Measuring.** We generate the answer with the highest probability (temperature zero) up to the end token, then compare it with the correct answer character by character. We compute accuracy per task and per question language, because the average can hide a failing task behind an easy one.

## Work it out by hand

Before tuning, the model gives the token "English" after `### A` a tiny probability, since it rarely or never saw `### A` in Wikipedia. At a probability of $10^{-4}$ the loss would be $-\ln 10^{-4} = 9.2$. After tuning, if the probability becomes 0.98, the loss is $-\ln 0.98 = 0.02$. That is what we will see: the tuning loss falls from several units to near zero.

## Try it in code

We try the whole loop on a very small model trained from scratch on the same task, so it runs for any reader on the processor.

```python
import torch
from labs.llm.finetune import accuracy, make_tasks, tune
from labs.llm.model import GPT, Config
from labs.llm.tokenizer import Tokenizer

sentences = {"ar": ["القطة تجلس على السجادة الحمراء قرب النافذة الكبيرة", "يحب الأطفال اللعب في الحديقة بعد المدرسة كل يوم"],
             "en": ["The cat sits on the red carpet near the big window", "Children like playing in the garden after school every day"]}
train, test = make_tasks(sentences, 400, seed=0), make_tasks(sentences, 40, seed=1)
tok = Tokenizer.train("\n".join(q + " " + a for q, a in train) + "\n### Q\n### A\n", 400)

torch.manual_seed(0)
model = GPT(Config(vocab=tok.size, context=64, width=64, layers=2, heads=4))
print("before:", accuracy(model, tok, test))
loss = tune(model, list(model.parameters()), train, tok, steps=300, lr=3e-3, batch_size=16)
score = accuracy(model, tok, test)
# the tiny model swings between processors, so we print judgements, not numbers
print("training loss below 0.1:", loss < 0.1)
print("test accuracy between 40% and 80%:", 0.4 < score < 0.8)
```

```text
before: 0.0
training loss below 0.1: True
test accuracy between 40% and 80%: True
```

The small model, trained from scratch on 400 examples from four sentences, memorised the training examples so its loss fell below 0.1, but its accuracy on new examples stayed between 40% and 80%: it has no language to build on. Now the real model that knows both languages, on the card and with the real text:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import time, torch
from pathlib import Path
from labs.llm.finetune import accuracy, by_task, task_data, tune
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
model, _ = load("runs/10m/best.pt", "cuda")
print("before:", accuracy(model, tok, test, "cuda"))
torch.manual_seed(0)
start = time.perf_counter()
loss = tune(model, list(model.parameters()), train, tok, steps=600, lr=1e-4, device="cuda")
print(f"after: loss={loss:.3f} accuracy={accuracy(model, tok, test, 'cuda'):.3f} seconds={time.perf_counter() - start:.0f}")
print(by_task(model, tok, test, "cuda"))
```

```text
before: 0.0
after: loss=0.016 accuracy=0.837 seconds=28
{'count-ar': 0.71, 'count-en': 0.68, 'language-ar': 1.0, 'language-en': 0.99}
```

From zero to over 80% in under half a minute. The language task is nearly perfect in both languages, and counting is clearly harder, as expected: the model knew both languages from pre-training but never learned to count. Results on the card change slightly from run to run, so we will repeat the important comparisons with several seeds in the next lesson.

## Common mistakes

- **The pre-training learning rate.** It erases what the model learned in a few steps.
- **Judging from the tuning loss.** It reaches zero even when memorising. Measure accuracy on new examples.
- **Comparing the answer after trimming it differently from training.** Spaces and the end marker change the result.
- **One run per comparison.** Small differences may be noise.
- **Forgetting `model.eval()` when measuring** if the model has dropout.

## Exercises

**1.** Why do we measure at temperature zero?

<details>
<summary>Solution</summary>

So the answer is the same every time, and we measure what the model knows, not the luck of random sampling.

</details>

**2.** Accuracy is 99% on the language task and 72% on counting. What do you do to improve counting?

<details>
<summary>Solution</summary>

More and more varied counting examples, or splitting the answer into steps such as numbering the words before the count, or a larger model. Then measure counting alone to see the effect.

</details>

**3.** 4000 examples, a batch of 32 and 600 steps. How many times did the model see each example?

<details>
<summary>Solution</summary>

$600 \times 32 / 4000 = 4.8$ times on average.

</details>

## Summary

- SFT continues training every weight on masked examples.
- The learning rate is ten to thirty times smaller than in pre-training.
- Measure accuracy on new examples, per task and language.
- Our model went from 0% to over 80%, and counting is harder than language.

## References

1. Ouyang et al. (2022), [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
2. Chung et al. (2022), [Scaling Instruction-Finetuned Language Models](https://arxiv.org/abs/2210.11416)
3. Hugging Face, [TRL: SFT Trainer](https://huggingface.co/docs/trl/sft_trainer)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/03-sft.md) · [Previous: Prepare instruction data](../17-fine-tuning/02-instruction-data.md) · [Next: LoRA from scratch](../17-fine-tuning/04-lora.md)
<!-- /nav -->
