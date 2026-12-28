<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/04-lora.md) · [Previous: SFT: instruction tuning](../17-fine-tuning/03-sft.md) · [Next: QLoRA](../17-fine-tuning/05-qlora.md)
<!-- /nav -->

# LoRA from scratch

## What you will learn

- The idea of LoRA: a low-rank update added to a frozen layer.
- Writing a LoRA layer from scratch, and merging it after training.
- Comparing LoRA with full fine-tuning over several seeds.

## The problem

Full fine-tuning trains every weight. In our model that is easy, but a seven-billion-parameter model needs more than 100 gigabytes for weights, gradients and optimiser, and stores a full copy of the model for each task. LoRA trains less than 1% of the parameters and stores, for each task, a small file that is added to the original model.

## An everyday example

A printed book you do not want to reprint. You stick small notes on it that correct certain paragraphs. The book stays as it is, the notes are light, and you can make a set of notes for each reader. If you want a final edition, you print the book once with the notes merged in.

## The idea in a picture

```mermaid
flowchart TB
    X["x"] --> W["W frozen"]
    X --> A["A: d to r"]
    A --> B["B: r to d, starts at zero"]
    W --> P["+"]
    B -->|"× α/r"| P
    P --> Y["y"]
```

## Explanation

**The idea.** Instead of changing the weight matrix $W$ of size $d_{out} \times d_{in}$, we add the product of two small matrices: $W + BA$, where $A$ is $r \times d_{in}$ and $B$ is $d_{out} \times r$, with a small $r$ such as 8. LoRA's hypothesis is that the change tuning needs has a low rank: a few directions are enough to describe it.

**The start.** We initialise $A$ with small random numbers and $B$ with zeros. Then $BA = 0$ at the start, and the model gives exactly the same results as before tuning. Starting both randomly would damage the model before the first step.

**The scale.** We multiply the update by $\alpha / r$. The purpose is that changing the rank does not require changing the learning rate: double $r$ and the addition is divided by twice as much. We used $r = 8$ and $\alpha = 16$.

**Where do we put it?** We put it on the two attention layers in every block: `qkv` and `out`. That is the common choice from the original LoRA paper. Many setups today put it on every linear layer, including the feed-forward network, improving results slightly with more parameters.

**The learning rate.** LoRA needs a larger rate than full tuning, because $B$ starts at zero and must grow. We used 0.001, ten times the full-tuning rate.

**Merging.** After training we compute $W' = W + BA \cdot \alpha / r$ once and replace the layer with an ordinary one. The model then has exactly its original size and speed, with no extra cost at use time.

## Work it out by hand

The `qkv` layer in our model: $d_{in} = 320$ and $d_{out} = 960$, holding $307{,}200$ weights. LoRA at rank 8: $8 \times 320 + 960 \times 8 = 10{,}240$ parameters, 3.3%. The `out` layer: $8 \times 320 + 320 \times 8 = 5{,}120$. Across six blocks: $6 \times 15{,}360 = 92{,}160$ parameters, 0.9% of the model.

## Try it in code

```python
import torch
from torch import nn
from labs.llm.finetune import LoRALinear, add_lora
from labs.llm.model import GPT, SIZES

torch.manual_seed(0)
base = nn.Linear(320, 960)
lora = LoRALinear(base, rank=8, alpha=16)
x = torch.randn(4, 320)
print("same output at start:", torch.equal(lora(x), base(x)))
print("trainable:", sum(p.numel() for p in lora.parameters() if p.requires_grad), "of", sum(p.numel() for p in lora.parameters()))

# a target whose change has rank 2: can rank-8 LoRA find it?
change = torch.randn(960, 2) @ torch.randn(2, 320) * 0.05
optimizer = torch.optim.Adam([lora.A, lora.B], lr=1e-2)
for step in range(300):
    x = torch.randn(64, 320)
    loss = ((lora(x) - (base(x) + x @ change.T)) ** 2).mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step()
print(f"error after training: {loss.item():.6f}")
print("merged equals unmerged:", torch.allclose(lora.merged()(x), lora(x), atol=1e-5))

model = GPT(SIZES["10m"])
params = add_lora(model)
print(f"10M model: trainable={sum(p.numel() for p in params):,} share={sum(p.numel() for p in params) / model.count():.2%}")
```

```text
same output at start: True
trainable: 10240 of 318400
error after training: 0.000001
merged equals unmerged: True
10M model: trainable=92,160 share=0.90%
```

LoRA found the change almost completely, because its rank is only 2, less than 8. The merged layer gives the same result. In the real model: 92 thousand trainable parameters. Note that `count` now includes LoRA's parameters too, so the share is just under 1%. Now the real comparison with three seeds:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, statistics, torch
from pathlib import Path
from labs.llm.finetune import accuracy, add_lora, task_data, tune
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
base, _ = load("runs/10m/best.pt", "cuda")
results = {"full": [], "lora": []}
for seed in (0, 1, 2):
    for method in results:
        torch.manual_seed(seed)
        model = copy.deepcopy(base)
        params = list(model.parameters()) if method == "full" else add_lora(model)
        tune(model, params, train, tok, lr=1e-4 if method == "full" else 1e-3, device="cuda", seed=seed)
        results[method].append(accuracy(model, tok, test, "cuda"))
for method, values in results.items():
    print(f"{method}: {[round(v, 3) for v in values]} mean={statistics.mean(values):.3f} sd={statistics.stdev(values):.3f}")
```

```text
full: [0.837, 0.793, 0.82] mean=0.817 sd=0.022
lora: [0.837, 0.827, 0.8] mean=0.821 sd=0.019
```

The difference between the two methods is smaller than the spread between seeds: we cannot say either is better on this task. But LoRA did it with under 1% of the parameters trainable. Had we written the averages of a single run, we might have thought one wins, which is why we repeat seeds.

## Common mistakes

- **Starting $B$ randomly.** The model is damaged before training.
- **Using the full-tuning learning rate with LoRA.** It learns very slowly.
- **Forgetting to freeze the original weights.** It becomes full tuning with extra parameters.
- **Judging from one run.**
- **Publishing a LoRA without naming the base model and its version.** The file only works with the same base.

## Exercises

**1.** How many parameters does a rank-16 LoRA add to a $4096 \times 4096$ layer, and what share is that?

<details>
<summary>Solution</summary>

$16 \times 4096 \times 2 = 131{,}072$, 0.78% of $16.8$ million.

</details>

**2.** Why does the model's speed stay the same after merging?

<details>
<summary>Solution</summary>

Because $W + BA\alpha/r$ is one matrix the same size as $W$, so the computation is the same.

</details>

**3.** You have ten tasks for one model. What does LoRA save in storage?

<details>
<summary>Solution</summary>

One copy of the base model and ten small files, instead of ten full copies. You can switch tasks by swapping only the small file.

</details>

## Summary

- LoRA adds $BA\alpha/r$ to a frozen layer, with $B$ starting at zero.
- It trains under 1% of the parameters at a larger rate.
- Merging returns the model to its original size and speed.
- On our task, LoRA and full tuning are equal within the spread between seeds.

## References

1. Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
2. Aghajanyan et al. (2020), [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255)
3. Hugging Face, [PEFT](https://huggingface.co/docs/peft/index)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/04-lora.md) · [Previous: SFT: instruction tuning](../17-fine-tuning/03-sft.md) · [Next: QLoRA](../17-fine-tuning/05-qlora.md)
<!-- /nav -->
