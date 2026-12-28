<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/03-modules.md) · [Previous: Autograd](../07-pytorch/02-autograd.md) · [Next: The complete training loop](../07-pytorch/04-training-loop.md)
<!-- /nav -->

# Building models with nn.Module

## What you will learn

- Building a model as a class that inherits from `nn.Module`.
- What PyTorch registers automatically and what gets lost.
- Assembling small pieces into large models.

## The problem

Your network has six tensors that you pass to every function. In a hundred-layer model there would be hundreds. You must collect them for the optimizer, move them to the card, save them, and switch some between training and evaluation. Forget one and it will not train, and nobody will tell you. We need a container that knows everything inside it.

## An everyday example

Building bricks. Several bricks make a wheel, four wheels and a body make a car, and several cars make a train. Every assembly is treated as one piece. Tell the train "paint all your bricks red" and the order reaches every brick inside. `nn.Module` is this idea, and the orders are `.to(device)`, `.parameters()` and `.eval()`.

## The idea in a picture

```mermaid
flowchart LR
    M["Classifier (nn.Module)"] --> B1["Block 1"]
    M --> B2["Block 2"]
    M --> H["head: Linear"]
    B1 --> L1["Linear"]
    B1 --> N1["LayerNorm"]
    B2 --> L2["Linear"]
    B2 --> N2["LayerNorm"]
```

## Explanation

**The fixed shape.** Every model is a class with two functions: `__init__` creates the pieces, and `forward` says how data passes through them. You then call the model like a function: `model(x)`. Do not call `forward` directly, because the normal call also runs any hooks attached to the model.

**What is registered automatically:** every `nn.Module` or `nn.Parameter` you put in `self.something`. A plain list `[...]` is not looked into! Use `nn.ModuleList`. This is a dangerous silent mistake that we will see in the code.

**Parameters and buffers:** an `nn.Parameter` learns. `register_buffer` is for values that must be saved and moved with the model but do not learn, such as BatchNorm's averages and an attention mask.

**Two modes:** `model.train()` and `model.eval()` change only the behaviour of layers such as dropout and BatchNorm. They have nothing to do with computing gradients, which is the job of `no_grad`. You need both when evaluating.

**Orders that reach every piece.** Because the model knows everything inside it, one line does each job: `model.to(device)` moves all of it, `model.parameters()` gives the optimizer everything that learns, `model.state_dict()` gathers weights and buffers in a dictionary you can save, and `print(model)` shows the tree of pieces. Make a habit of printing the model and its parameter count before the first training: many mistakes show up there.

**Layers have names too.** Every parameter has a name that tells you where it lives, such as `blocks.0.norm.weight`. The name helps when you want to freeze a part or give it a different learning rate.

**Divide the model into blocks.** If you write the same layers twice, make them into a named block. The code gets shorter, you can test the block alone, and you change the design in one place. This is how transformers are built: one block repeated dozens of times.

**When is `nn.Sequential` enough?** When data flows in a straight line. If you need a branch or a residual connection, write a class.

## Try it in code

```python
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, width, p=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.inner = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width), nn.Dropout(p))

    def forward(self, x):
        return x + self.inner(self.norm(x))            # a residual connection

class Classifier(nn.Module):
    def __init__(self, inputs, width, classes, depth):
        super().__init__()
        self.enter = nn.Linear(inputs, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.head = nn.Linear(width, classes)
        self.register_buffer("scale", torch.tensor(1 / 16))

    def forward(self, x):
        x = self.enter(x * self.scale)
        for block in self.blocks:
            x = block(x)
        return self.head(x)

torch.manual_seed(0)
model = Classifier(64, 32, 10, depth=2)
x = torch.randint(0, 17, (5, 64)).float()
print("output", tuple(model(x).shape), "parameters", sum(p.numel() for p in model.parameters()))
for name, child in model.named_children():
    print(f"  {name:7} {sum(p.numel() for p in child.parameters())}")
print("buffers", [name for name, _ in model.named_buffers()])
```

```text
output (5, 10) parameters 10922
  enter   2080
  blocks  8512
  head    330
buffers ['scale']
```

Compute the parameter count by hand and compare. Then look at the silent mistake and at the effect of the two modes:

```python
class Broken(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(8, 8) for _ in range(3)]          # a plain list
        self.head = nn.Linear(8, 2)

print("registered in the broken model:", [n for n, _ in Broken().named_parameters()])

model.train()
print("train mode, same answer twice:", torch.equal(model(x), model(x)))
model.eval()
print("eval mode, same answer twice:", torch.equal(model(x), model(x)))
print("eval still records gradients:", model(x).requires_grad)
```

```text
registered in the broken model: ['head.weight', 'head.bias']
train mode, same answer twice: False
eval mode, same answer twice: True
eval still records gradients: True
```

Three layers vanished from the model: the optimizer will not see them, they will not move to the card, and they will not be saved.

## Common mistakes

- **Forgetting `super().__init__()`.** An error appears when the first layer is assigned.
- **Putting layers in a plain list or dictionary.** Use `ModuleList` or `ModuleDict`.
- **Creating a layer inside `forward`.** It is made with new random weights on every call and never learns.
- **Thinking `eval()` turns off gradients.**

## Exercises

**1.** Compute by hand the parameters of `Block` with width 32.

<details>
<summary>Solution</summary>

LayerNorm: 64. The first layer $32 \times 64 + 64 = 2112$ and the second $64 \times 32 + 32 = 2080$. The total is 4,256, and 8,512 for two blocks, as printed.

</details>

**2.** How do you freeze the `enter` layer so that it does not train?

<details>
<summary>Solution</summary>

`model.enter.requires_grad_(False)`. This is useful when fine-tuning a pretrained model.

</details>

**3.** Write the network from the NumPy lesson (64 → 64 → 10) in one line.

<details>
<summary>Solution</summary>

`nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))`, with 4,810 parameters.

</details>

## Summary

- A model is a class: `__init__` for the pieces and `forward` for the path.
- Only pieces placed on `self` are registered, not those in a plain list.
- Parameters learn, and buffers are saved without learning.
- `eval()` and `no_grad()` are different things, and you need both.

## References

1. PyTorch, [Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)
2. PyTorch, [torch.nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)
3. PyTorch, [Modules notes](https://docs.pytorch.org/docs/stable/notes/modules.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/03-modules.md) · [Previous: Autograd](../07-pytorch/02-autograd.md) · [Next: The complete training loop](../07-pytorch/04-training-loop.md)
<!-- /nav -->
