<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/04-training-loop.md) · [Previous: Building models with nn.Module](../07-pytorch/03-modules.md) · [Next: Dataset and DataLoader](../07-pytorch/05-datasets-and-loaders.md)
<!-- /nav -->

# The complete training loop

## What you will learn

- Writing the training loop you will use in every project.
- Adding validation, a schedule, gradient clipping and early stopping.
- Comparing the result with the NumPy network you wrote.

## The problem

You have a model and automatic gradients. What is missing is the engine that joins them. PyTorch does not give you a ready `fit` function, on purpose: the loop is yours, and you may change anything in it. But freedom means the order of four lines is your responsibility, and a wrong order gives no message.

## An everyday example

A cook follows a fixed rhythm: clean the board, chop, taste, adjust the salt. Tasting before cooking or forgetting to clean the board between dishes would spoil the food without anyone shouting. The training loop is the same kind of rhythm: zero, compute, go back, update. Know it like your own name.

## The idea in a picture

```mermaid
flowchart LR
    Z["zero_grad()"] --> F["loss = f(model(x), y)"]
    F --> B["loss.backward()"]
    B --> C["clip_grad_norm_"]
    C --> S["optimizer.step()"]
    S --> L["scheduler.step()"]
    L --> Z
```

## Explanation

**The four lines:**

```text
optimizer.zero_grad()              clear the previous step's gradients
loss = loss_function(model(x), y)  forward pass
loss.backward()                    backward pass
optimizer.step()                   update the weights
```

**Additions that earn their place:**

- **Validation every epoch** inside `eval()` and `no_grad()`, then back to `train()`.
- **Gradient clipping:** if the length of the whole gradient exceeds a limit such as 1.0, shrink it to the limit while keeping its direction. It protects against a single wild step that ruins everything, and is usual in language models.
- **A learning rate schedule:** warmup and then decay, as you know.
- **Keeping the best version** by validation, not the last.

**What do you log?** Training and validation loss, the metric you care about, the learning rate, the gradient's length and the time. The gradient's length is the best early warning: it usually rises before the loss explodes.

**Where does everything go?** Make the loop a function that takes its settings as arguments, as in the code below. Then every experiment is one line, and you do not copy and edit the loop in ten files.

**The right average.** The last batch is often smaller. The average of batch averages is not the average over examples. Multiply each batch's loss by its size, add up, then divide by the number of examples.

## Work it out by hand

Gradient clipping: the gradient $(3, 4)$ has length 5, and the limit is 1. We multiply by $1/5$ to get $(0.6, 0.8)$: length 1 and the same direction. If it were $(0.3, 0.4)$, its length is 0.5 and it stays as it is.

## Try it in code

```python
import copy
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

v = torch.zeros(2, requires_grad=True)
v.grad = torch.tensor([3.0, 4.0])
length = nn.utils.clip_grad_norm_([v], 1.0)
print("by hand: length", length.item(), "clipped", [round(g, 2) for g in v.grad.tolist()])

X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
rest, test = train_test_split(range(len(y)), test_size=300, random_state=0, stratify=y)
train, valid = train_test_split(rest, test_size=200, random_state=0, stratify=y[rest])

@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    z = model(X[rows])
    model.train()
    return nn.functional.cross_entropy(z, y[rows]).item(), (z.argmax(1) == y[rows]).float().mean().item()

def fit(epochs=40, batch=32, top=0.003, patience=8):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimizer = torch.optim.AdamW(model.parameters(), lr=top)
    order = torch.tensor(train)
    steps = epochs * -(-len(order) // batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=top, total_steps=steps)
    best, state, waited = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        total = 0.0
        for rows in order[torch.randperm(len(order))].split(batch):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(X[rows]), y[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(rows)
        valid_loss, accuracy = evaluate(model, valid)
        if epoch in (1, 5, 10, 20, 40):
            print(f"epoch={epoch:2} train={total / len(order):.3f} valid={valid_loss:.3f} accuracy={accuracy:.3f}")
        if valid_loss < best:
            best, state, waited = valid_loss, copy.deepcopy(model.state_dict()), 0
        elif (waited := waited + 1) == patience:
            print("stopped early at epoch", epoch)
            break
    model.load_state_dict(state)
    return model

model = fit()
print("test, once: loss={:.3f} accuracy={:.3f}".format(*evaluate(model, test)))
```

```text
by hand: length 5.0 clipped [0.6, 0.8]
epoch= 1 train=2.299 valid=2.275 accuracy=0.130
epoch= 5 train=1.548 valid=1.256 accuracy=0.865
epoch=10 train=0.226 valid=0.184 accuracy=0.955
epoch=20 train=0.073 valid=0.091 accuracy=0.965
stopped early at epoch 37
test, once: loss=0.127 accuracy=0.973
```

We reached the same level as the NumPy network on the same split, as we should: the computation is the same, and the tool is more comfortable. Keep this loop, since you will return to it in every coming module.

## Common mistakes

- **`zero_grad()` between `backward()` and `step()`.** It deletes the gradients before use, and nothing learns.
- **Forgetting to return to `train()`** after evaluation. Dropout stays off.
- **Keeping the best version without copying:** `state = model.state_dict()` points at live weights that will change. Use `deepcopy`.
- **Calling `scheduler.step()` every epoch** for a schedule counted in steps.

## Exercises

**1.** Two batches: the first has 32 examples with loss 1.0 and the second 8 examples with loss 2.0. What is the correct average?

<details>
<summary>Solution</summary>

$(32 \times 1 + 8 \times 2)/40 = 1.2$, not 1.5.

</details>

**2.** How do you change the loop to accumulate gradients over 4 batches?

<details>
<summary>Solution</summary>

Divide the loss by 4, run `backward()` on every batch, and `step()` followed by `zero_grad()` only every four.

</details>

**3.** The training loss printed in the first epoch is higher than the validation loss. Why?

<details>
<summary>Solution</summary>

The training loss is gathered during the epoch while the model improves, so it includes the poor beginning. Validation is measured at the end.

</details>

## Summary

- Zero, compute, go back, update: in this order.
- Evaluate in evaluation mode without gradients, then return to training.
- Gradient clipping protects against wild steps.
- Keep a real copy of the best model.

## References

1. PyTorch, [Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
2. PyTorch, [clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
3. Pascanu et al. (2012), [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/04-training-loop.md) · [Previous: Building models with nn.Module](../07-pytorch/03-modules.md) · [Next: Dataset and DataLoader](../07-pytorch/05-datasets-and-loaders.md)
<!-- /nav -->
