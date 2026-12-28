<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/07-distillation.md) · [Previous: DPO: tuning on preferences](../17-fine-tuning/06-dpo.md) · [Next: Forgetting and continual learning](../17-fine-tuning/08-continual-learning.md)
<!-- /nav -->

# Distillation

## What you will learn

- Distillation: training a small model on the distributions of a large one, not on the correct answers alone.
- The role of temperature in revealing what the teacher knows.
- A real experiment: a one-million-parameter student learning from a ten-million-parameter teacher.

## The problem

The large model is more accurate but slower and more expensive. The small model is cheap but weaker. When we train the small one on text, it sees only one correct token per position. The large model gives a whole distribution per position: this token is very likely, that one a little, the third unlikely. That is free extra information. Distillation uses it.

## An everyday example

A student learning from an answer book sees only the final answer. Another student sits with a teacher who says: "The answer is B, but C was close for this reason, and A is clearly wrong." The second learns more from the same problem, because they know which mistakes are close to right.

## The idea in a picture

```mermaid
flowchart TB
    X["Text"] --> T["Teacher 10M, frozen"]
    X --> S["Student 1M"]
    T -->|"distribution ÷ T"| K["KL"]
    S -->|"distribution ÷ T"| K
    Y["Correct token"] --> H["Ordinary loss"]
    S --> H
    K --> L["Loss = mix of both"]
    H --> L
```

## Explanation

**Soft targets.** We pass the same text through teacher and student. Then we ask the student to bring its distribution close to the teacher's, measuring the distance between them with KL, which is zero when the two distributions match. These are called soft targets, as opposed to the hard target, the correct token alone.

**Temperature.** We divide the logits by $T$ before softmax in both. At $T = 1$ the teacher gives most of the probability to one or two tokens, so the rest look like zeros. At $T = 2$ the distribution softens, revealing the differences among unlikely tokens, which Hinton calls "dark knowledge". We multiply the loss by $T^2$ because dividing by $T$ shrinks the gradients by that amount.

**Mixing.** The final loss is $(1 - m) \cdot$ the ordinary loss $+ m \cdot$ the distillation loss. We tried $m = 0$ (ordinary training), $m = 0.5$ and $m = 1$ (distillation alone).

**The result.** Mixing at one half gave the best validation loss with both seeds, about 0.1 better than ordinary training, a gap larger than the difference between seeds. Distillation alone did not beat ordinary training. A reasonable explanation: our teacher is itself weak, with a loss of 3.3, so its distribution carries errors it passes on, and the correct token corrects them. With large models the teacher is far stronger, so distillation helps more; models such as DistilBERT were made this way.

**The price.** Every distillation step also passes the batch through the teacher. In our experiment training became two to three times slower, because the teacher is ten times larger than the student. The timings vary because another model was sharing the card. You can compute the teacher's distributions once and store them, but they are huge: 8192 numbers per token.

## Work it out by hand

The teacher gives three tokens the logits $[4, 2, 0]$. At $T = 1$: $e^4 = 54.6$, $e^2 = 7.4$, $e^0 = 1$, summing to 63, so the probabilities are $[0.87, 0.12, 0.02]$. At $T = 2$ the logits become $[2, 1, 0]$ and the probabilities $[0.67, 0.24, 0.09]$. The third token is now visible: its probability is four and a half times larger, and the student learns that it is less unlikely than other tokens near zero.

## Try it in code

```python
import torch
from torch.nn import functional as F
from labs.llm.finetune import distillation_loss

teacher = torch.tensor([[4.0, 2.0, 0.0]])
for t in (1, 2, 4):
    print(f"T={t}:", [round(p, 2) for p in F.softmax(teacher / t, -1)[0].tolist()])

students = {"copies the teacher": torch.tensor([[4.0, 2.0, 0.0]]),
            "right top, wrong order below": torch.tensor([[4.0, 0.0, 2.0]]),
            "confident in the wrong token": torch.tensor([[0.0, 4.0, 2.0]])}
for name, student in students.items():
    hard = F.cross_entropy(student, torch.tensor([0]))
    print(f"{name:30} hard loss={hard.item():.2f} distillation loss={distillation_loss(student, teacher).item():.2f}")
```

```text
T=1: [0.87, 0.12, 0.02]
T=2: [0.67, 0.24, 0.09]
T=4: [0.51, 0.31, 0.19]
copies the teacher             hard loss=0.14 distillation loss=0.00
right top, wrong order below   hard loss=0.14 distillation loss=0.62
confident in the wrong token   hard loss=4.14 distillation loss=3.98
```

Note the second student: the ordinary loss barely separates it from the first, because the correct token is on top for both. The distillation loss penalises it for ordering the other two tokens opposite to the teacher. Now the real experiment: a 1M-sized student trains for 1500 steps three ways, with two seeds each.

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import time, numpy as np, torch
from pathlib import Path
from torch.nn import functional as F
from labs.llm.finetune import distillation_loss
from labs.llm.model import GPT, SIZES
from labs.llm.report import load
from labs.llm.train import Plan, evaluate, rate

data = Path("datasets/tokens")
text = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
valid = np.fromfile(data / "valid.bin", dtype=np.uint16)
teacher, _ = load("runs/10m/best.pt", "cuda")
plan = Plan(steps=1500, top=3e-3, warmup=100)
for mix in (0.0, 0.5, 1.0):
    for seed in (0, 1):
        torch.manual_seed(seed)
        student = GPT(SIZES["1m"]).cuda()
        optimizer = torch.optim.AdamW(student.parameters(), lr=plan.top, betas=(0.9, 0.95), weight_decay=0.1)
        rng, start = np.random.default_rng(seed), time.perf_counter()
        for step in range(plan.steps):
            for group in optimizer.param_groups:
                group["lr"] = rate(step, plan)
            chunk = torch.from_numpy(np.stack([text[s:s + 129] for s in rng.integers(0, len(text) - 129, 64)]).astype(np.int64)).cuda()
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = student(x).float().flatten(0, 1)
                loss = F.cross_entropy(logits, y.flatten())
                if mix:
                    with torch.no_grad():
                        soft = teacher(x).float().flatten(0, 1)
                    loss = (1 - mix) * loss + mix * distillation_loss(logits, soft)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); optimizer.step()
        print(f"mix={mix} seed={seed} validation loss={evaluate(student, valid, 128, 'cuda'):.3f} seconds={time.perf_counter() - start:.0f}")
```

```text
mix=0.0 seed=0 validation loss=4.799 seconds=49
mix=0.0 seed=1 validation loss=4.805 seconds=49
mix=0.5 seed=0 validation loss=4.695 seconds=133
mix=0.5 seed=1 validation loss=4.706 seconds=89
mix=1.0 seed=0 validation loss=4.832 seconds=64
mix=1.0 seed=1 validation loss=4.872 seconds=64
```

## Common mistakes

- **Forgetting to multiply by $T^2$.** The distillation loss becomes tiny next to the ordinary loss.
- **A teacher that is not frozen.** It changes during training and the computation is lost. Put it under `no_grad`.
- **A teacher with a different vocabulary.** The two distributions can only be compared over the same vocabulary.
- **Judging distillation with a weak teacher.** It may not help here yet help with a stronger one.
- **Ignoring the cost.** Distillation slows every step by the teacher's size.

## Exercises

**1.** Compute the probabilities for the teacher $[4, 2, 0]$ at $T = 4$.

<details>
<summary>Solution</summary>

The logits are $[1, 0.5, 0]$, the exponentials $[2.72, 1.65, 1]$, summing to 5.37, so the probabilities are $[0.51, 0.31, 0.19]$.

</details>

**2.** Why not raise $T$ to 100?

<details>
<summary>Solution</summary>

The distribution becomes nearly uniform, the difference between right and wrong tokens disappears, and nothing is left for the student to learn.

</details>

**3.** The teacher is ten times larger than the student. Why did training become only a few times slower and not eleven?

<details>
<summary>Solution</summary>

The teacher only runs forward, without gradients, and a forward pass is about a third of a training step. $10 / 3 \approx 3.3$ plus the student's own step, then fixed costs such as the vocabulary matrix.

</details>

## Summary

- Distillation trains the student on the teacher's whole distribution.
- Temperature softens the distribution to reveal dark knowledge, and we multiply by $T^2$.
- In our experiment a half mix gave the best result, and distillation alone did not win with a weak teacher.
- The price is a teacher pass on every step.

## References

1. Hinton et al. (2015), [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
2. Sanh et al. (2019), [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108)
3. Gu et al. (2023), [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/07-distillation.md) · [Previous: DPO: tuning on preferences](../17-fine-tuning/06-dpo.md) · [Next: Forgetting and continual learning](../17-fine-tuning/08-continual-learning.md)
<!-- /nav -->
