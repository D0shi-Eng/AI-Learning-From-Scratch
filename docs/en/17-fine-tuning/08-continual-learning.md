<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/08-continual-learning.md) · [Previous: Distillation](../17-fine-tuning/07-distillation.md) · [Next: Merging and publishing a model](../17-fine-tuning/09-merge-and-publish.md)
<!-- /nav -->

# Forgetting and continual learning

## What you will learn

- Catastrophic forgetting: why a model forgets what it learned when it learns something new.
- Measuring forgetting with the pre-training loss.
- Replay: mixing old data with the new, and its price.

## The problem

Every tuning method we have seen improves the new task. But a network has no separate place for each skill: the same weights hold everything. When we change them for a task, we also change what they knew. In our earlier experiments the model's loss on Wikipedia rose after every tuning run. This lesson measures that and treats it.

## An everyday example

Someone learns a second language intensively for a year without using their first. They return and find some words have drifted away. Had they spent an hour a day on their first language while learning, it would have stayed fresh, but the new learning would have been a little slower.

## The idea in a picture

```mermaid
flowchart TB
    B["Model that knows language"] -->|"Tune on the task alone"| F["Task ✓, language ✗"]
    B -->|"Tune with old text replayed"| R["Task ✓, language ✓"]
```

## Explanation

**Why does it happen?** The gradient pushes the weights in whatever direction lowers the loss of the current batch only. Nothing in the loss says "do not break what was right". If the new task does not need an old skill, training does not guard it, and the weights that carry it drift.

**Measuring.** We measure the loss on the Arabic and English validation files from pre-training, before and after tuning. In lesson four full tuning raised it from 3.94 to 4.11 in Arabic. We also saw something unexpected: LoRA at a rate of 0.001 raised it more, to about 4.4, so training fewer parameters does not necessarily mean forgetting less. What sets forgetting is how much the model's behaviour changes, not how many parameters changed. LoRA at 0.0003 forgot far less, but its task accuracy fell.

**Replay.** The simplest and strongest remedy: add to every step a batch of pre-training text, adding its loss to the task loss with a weight. The model learns the task while it keeps training on language. Large labs do this when they mix pre-training data into tuning.

**Other remedies.** EWC estimates each weight's importance to the old task and penalises changing it. A smaller learning rate and fewer steps reduce all change, but they also reduce learning. LoRA at a moderate rate with a detachable update lets you return to the original model at any time.

## Work it out by hand

The Arabic loss is 3.94 before tuning and 4.11 after. The difference is 0.17. It means the probability of the correct token in Arabic text became smaller by a factor of $e^{0.17} = 1.19$: the model got about 19% worse at predicting Arabic. After tuning with replay at weight 1 it is 3.94, a factor of $e^{0.0} = 1$: no measured forgetting.

## Try it in code

We first see forgetting in a very small network. Task A lives in the left half of the plane and task B in the right, and their rules are opposite. One network can solve both, but does it keep the first if it learns the second afterwards?

```python
import torch
from torch import nn

torch.manual_seed(0)
def task(side, flip, n=400):
    x = torch.randn(n, 2) + torch.tensor([1.5 * side, 0.0])
    return x, ((x[:, 1] > 0) ^ flip).long()

a, b = task(-1, False), task(1, True)
def accuracy(net, data):
    return f"{(net(data[0]).argmax(1) == data[1]).float().mean().item():.0%}"

def train(net, batches, steps=300):
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(steps):
        loss = sum(nn.functional.cross_entropy(net(x), y) for x, y in batches)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

for name, second in (("B alone", [b]), ("B with A replayed", [b, a])):
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))
    train(net, [a])
    before = accuracy(net, a)
    train(net, second)
    print(f"{name:18} A before={before} A after={accuracy(net, a)} B={accuracy(net, b)}")
```

```text
B alone            A before=100% A after=13% B=100%
B with A replayed  A before=100% A after=91% B=92%
```

Without replay the network forgot most of task A, now answering its opposite. With replay it kept both above 90%, but task B itself fell a little: the two regions are close, and the network splits its capacity between them. Now our real model: we tune it on the instruction tasks while replaying Wikipedia text at three weights.

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from torch.nn import functional as F
from labs.llm.finetune import accuracy, batch, masked_loss, task_data
from labs.llm.report import load, language_losses, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
text = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
base, _ = load("runs/10m/best.pt", "cuda")
print("before tuning:", language_losses(base, data, "cuda"))
for replay in (0.0, 0.5, 1.0):
    torch.manual_seed(0)
    model = copy.deepcopy(base).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(0)
    for step in range(600):
        x, y, m = batch([train[i] for i in rng.integers(0, len(train), 32)], tok, 256, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = masked_loss(model, x, y, m)
            if replay:
                chunk = torch.from_numpy(np.stack([text[s:s + 257] for s in rng.integers(0, len(text) - 257, 16)]).astype(np.int64)).cuda()
                loss = loss + replay * F.cross_entropy(model(chunk[:, :-1]).float().transpose(1, 2), chunk[:, 1:])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    print(f"replay={replay}: accuracy={accuracy(model, tok, test, 'cuda'):.3f} pre-training loss={language_losses(model, data, 'cuda')}")
```

```text
before tuning: {'ar': 3.941, 'en': 3.064}
replay=0.0: accuracy=0.837 pre-training loss={'ar': 4.114, 'en': 3.235}
replay=0.5: accuracy=0.790 pre-training loss={'ar': 3.95, 'en': 3.064}
replay=1.0: accuracy=0.773 pre-training loss={'ar': 3.945, 'en': 3.061}
```

Replay brought the Wikipedia loss back to about where it was before tuning. The price is a few points of task accuracy, in one run per weight. The trade-off is real: you decide how much you care about what the model knew against the new task.

## Common mistakes

- **Measuring only the new task.** Forgetting does not show unless you measure it.
- **Assuming LoRA does not forget.** We measured the opposite with a large learning rate.
- **Replaying data different from pre-training.** The model learns a third distribution instead of keeping the first.
- **A replay weight that is too large.** It slows learning of the new task for no reason.
- **Tuning on many tasks in sequence without measuring every old task after each stage.**

## Exercises

**1.** An English loss goes from 3.06 to 3.24. By what factor did the correct token's probability shrink?

<details>
<summary>Solution</summary>

$e^{0.18} \approx 1.20$, about 20% smaller.

</details>

**2.** Why did LoRA at 0.001 forget more than full tuning at 0.0001?

<details>
<summary>Solution</summary>

Because the size of the change in the model's behaviour is what matters. The large rate made the low-rank update change the attention outputs a lot, even with few parameters.

</details>

**3.** How would you add replay to LoRA tuning?

<details>
<summary>Solution</summary>

The same way: a batch of pre-training text each step, its loss added with a weight. The gradients go to the LoRA parameters alone.

</details>

## Summary

- Tuning changes shared weights, so the model forgets what the loss does not guard.
- Measure the pre-training loss before and after tuning.
- The number of trained parameters does not set forgetting; the size of the change does.
- Replay brought the Wikipedia loss back to its original value for a few points of task accuracy.

## References

1. McCloskey & Cohen (1989), [Catastrophic Interference in Connectionist Networks](https://doi.org/10.1016/S0079-7421%2808%2960536-8)
2. Kirkpatrick et al. (2017), [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796)
3. Biderman et al. (2024), [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/08-continual-learning.md) · [Previous: Distillation](../17-fine-tuning/07-distillation.md) · [Next: Merging and publishing a model](../17-fine-tuning/09-merge-and-publish.md)
<!-- /nav -->
