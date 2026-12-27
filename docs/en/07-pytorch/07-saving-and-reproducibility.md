<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/07-saving-and-reproducibility.md) · [Previous: GPUs and mixed precision](../07-pytorch/06-gpu-and-mixed-precision.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# Saving models and reproducing results

## What you will learn

- Saving a model safely so that you can open it in a year.
- Resuming an interrupted training as if nothing had happened.
- What you can reproduce exactly and what you cannot.

## The problem

The power went out in hour nine of a ten-hour training. You had saved the weights every hour, so you continued from them, but the loss suddenly jumped. You forgot Adam's state, the position in the schedule and the random number generator. A month later you wanted to repeat your best result and did not know which settings produced it. Proper saving is more than a file of weights.

## An everyday example

You stopped reading a novel. With only a bookmark at the page, you may forget who the suspect is. An organised reader writes along with the mark: who the characters are, what happened, and what they expected. A complete checkpoint is the bookmark and the notes together: you continue as if you had never stopped.

## The idea in a picture

```mermaid
flowchart TD
    C["A complete checkpoint"] --> M["Model weights and buffers"]
    C --> O["Optimizer state"]
    C --> S["Schedule position and step"]
    C --> R["Random generator"]
    C --> G["Settings, data hash, commit"]
```

## Explanation

**Save the `state_dict` and not the whole object.** `torch.save(model)` stores the path of the class in your code, so renaming a file makes it impossible to open. `model.state_dict()` is a dictionary of names and numbers that opens in any code that builds the same shape.

**Safety.** `torch.save` relies on the pickle format, which can run code when opened. A weights file from a stranger may be a malicious program. Protection: always load with `weights_only=True`, the default in recent versions, and do not turn it off for a file whose source you do not trust. For publishing use the **safetensors** format, which contains only numbers.

**Write the file safely.** If the power fails during writing, both the old and the new file are lost. Write to a temporary name first and then rename, since renaming happens all at once. Keep the last two or three checkpoints and the best one.

**Reproducing results.** There are three levels:

1. **On the same machine and version:** fix the seeds and you will usually get the same numbers on the processor. On the card you may also need `torch.use_deterministic_algorithms(True)`, at some cost in speed.
2. **On another machine or version:** PyTorch does not promise identical numbers, even with the same seed.
3. **Scientifically:** a good result repeats in its **meaning** with different seeds. This matters more than matching digits. Run at least three seeds and report the mean and spread.

**Record with every experiment:** the settings, the seed, the data hash, the commit, library versions and the type of machine. A small JSON file is enough.

## Try it in code

We train 20 steps in one go, then compare: 10 steps, save, open in a new model, then 10 more.

```python
import os
from pathlib import Path
import torch
from torch import nn

def new():
    model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    return model, optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

def train(model, optimizer, scheduler, steps):
    for _ in range(steps):
        x = torch.randn(16, 8)
        loss = ((model(x) - x.sum(dim=1, keepdim=True)) ** 2).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()
    return loss.item()

def save(path, model, optimizer, scheduler):
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "random": torch.get_rng_state()}, temporary)
    os.replace(temporary, path)

def load(path, model, optimizer, scheduler, everything=True):
    c = torch.load(path, weights_only=True)
    model.load_state_dict(c["model"])
    if everything:
        optimizer.load_state_dict(c["optimizer"]); scheduler.load_state_dict(c["scheduler"]); torch.set_rng_state(c["random"])

torch.manual_seed(0); parts = new(); straight = train(*parts, 20)

path = Path("checkpoint.pt")
torch.manual_seed(0); parts = new(); train(*parts, 10); save(path, *parts)

torch.manual_seed(99); parts = new(); load(path, *parts); resumed = train(*parts, 10)
torch.manual_seed(99); parts = new(); load(path, *parts, everything=False); careless = train(*parts, 10)
print(f"straight={straight:.4f} resumed={resumed:.4f} identical: {straight == resumed}")
print(f"weights only={careless:.4f} identical: {straight == careless}")
```

```text
straight=9.6492 resumed=9.6492 identical: True
weights only=5.5844 identical: False
```

The full resume matched the uninterrupted training to the last digit, and resuming from weights alone took a different road. Its loss happens to be lower here, because the learning rate went back to its high starting value. The point is that it is no longer the same experiment. Now protection against a malicious file:

```python
class Trap:
    def __reduce__(self):
        return print, ("!! code from the file is running !!",)

torch.save({"weights": Trap()}, "stranger.pt")
try:
    torch.load("stranger.pt", weights_only=True)
except Exception as error:
    print("refused:", type(error).__name__)

def score(seed):
    torch.manual_seed(seed)
    return train(*new(), 200)
runs = torch.tensor([score(seed) for seed in range(5)])
print(f"5 seeds: {runs.mean():.2f} ± {runs.std():.2f}")
```

```text
refused: UnpicklingError
5 seeds: 0.11 ± 0.04
```

PyTorch refused the file before running the code inside it. Our example only prints a sentence, while an attacker's file could do anything your account can do on the machine.

## Common mistakes

- **Saving weights alone and expecting a smooth resume.**
- **Opening a file from the internet with `weights_only=False`.**
- **Saving directly over the same file** during training.
- **Settling for one seed** and calling the result "reproducible".

## Exercises

**1.** What do you need from the checkpoint if you only want to use the model without training it?

<details>
<summary>Solution</summary>

The model's weights and buffers and the settings that built its shape. For text you also need the tokenizer. The optimizer state is not needed.

</details>

**2.** A model has 100 million parameters. How large is the weights file in `float32`, and a full checkpoint with Adam?

<details>
<summary>Solution</summary>

400 megabytes, and about 1.2 gigabytes, because Adam keeps two numbers per parameter.

</details>

**3.** Seed 7 reached 92% accuracy, and the other four 88%, 89%, 87% and 89%. What do you report?

<details>
<summary>Solution</summary>

A mean of 89.0% with a deviation of 1.9% over five seeds. Publishing 92% alone is choosing luck.

</details>

## Summary

- Save the model, optimizer, schedule and randomness together.
- Write to a temporary file and then rename it.
- Open strangers' files only with `weights_only=True`.
- Repeating the meaning across seeds matters more than matching digits.

## References

1. PyTorch, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
2. PyTorch, [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
3. Hugging Face, [Safetensors](https://huggingface.co/docs/safetensors/index)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/07-saving-and-reproducibility.md) · [Previous: GPUs and mixed precision](../07-pytorch/06-gpu-and-mixed-precision.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
