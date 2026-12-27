<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/01-tensors.md) · [Previous: Debugging training that does not work](../06-neural-networks/10-debugging-training.md) · [Next: Autograd](../07-pytorch/02-autograd.md)
<!-- /nav -->

# Tensors

## What you will learn

- Working with tensors: shape, type and device.
- Carrying what you know from NumPy over to PyTorch.
- The three traps: shared memory, type and device.

## The problem

You built a complete network in NumPy, derived the gradients by hand, and it ran only on the processor. Add a layer and you must derive everything again. Want the graphics card and you must rewrite everything. PyTorch solves both problems, and the first thing to learn is its basic unit of data: the **tensor**.

## An everyday example

A shipping crate carries a label with three things: its dimensions, the kind of contents, and the warehouse it is in. You cannot combine two crates in different warehouses without moving one first, nor mix liquids with books. A tensor is a crate of numbers with a similar label: `shape`, `dtype` and `device`. Most beginner errors are a mismatch in one of the three.

## The idea in a picture

```mermaid
flowchart LR
    N["NumPy array"] -->|"from_numpy"| T["Tensor<br/>shape · dtype · device"]
    T -->|".to('cuda')"| G["On the graphics card"]
    G -->|".cpu()"| T
    T -->|".numpy()"| N
```

## Explanation

**What is a tensor?** An array with any number of dimensions, like a NumPy array, with two additions: it can live on the graphics card, and it can remember how it was computed so that its gradient can be found. Most of what you learned carries over: slicing, `@`, broadcasting, and `sum` and `mean` with `dim` instead of `axis`.

**Types you will meet:**

| dtype | Use | Bytes per number |
|---|---|---|
| `float32` | weights and computation, the default | 4 |
| `bfloat16`, `float16` | faster training with less memory | 2 |
| `int64` | class and word numbers | 8 |
| `bool` | masks | 1 |

**The type trap.** NumPy uses `float64` by default and PyTorch uses `float32`. Convert a NumPy array directly, multiply it by a model's weights, and you get a type mismatch error. Convert it with `.float()`. Class numbers must be `int64`, that is `.long()`.

**The shared memory trap.** `torch.from_numpy(a)` does not copy: both look at the same numbers, and changing one changes the other. `torch.tensor(a)` always copies. Slicing and `view` do not copy either.

**Changing shape:** `reshape` changes the shape, `unsqueeze` adds a dimension of size 1, `squeeze` removes it, and `permute` reorders the dimensions. Note that `reshape` and `permute` are completely different: the first regroups the numbers in the same order, and the second swaps axes.

**When does `view` fail?** `view` needs the numbers to be laid out consecutively in memory. After `permute` they are not, so an error appears suggesting `reshape`. The difference is that `reshape` copies the data when it has to. Use `reshape` at first, and think of `view` only when you want to guarantee that nothing is copied.

**Random numbers** have a seed separate from NumPy's: write `torch.manual_seed(0)` at the top of the program. If you use both libraries, fix both seeds.

**The device.** Every tensor starts on the processor. Write one line at the top of your program that chooses the device, then move the model and the data to it. The same code then runs on any machine.

## Try it in code

```python
import numpy as np
import torch

x = torch.tensor([[1.0, 2, 3], [4, 5, 6]])
print(x.shape, x.dtype, x.device)
print("column means", x.mean(dim=0), " product", x @ torch.ones(3))

print("reshape", x.reshape(3, 2).tolist())
print("permute", x.permute(1, 0).tolist())
print("add a batch dimension", x.unsqueeze(0).shape)

a = np.zeros(3)
shared, copied = torch.from_numpy(a), torch.tensor(a)
a[0] = 7
print("shared", shared.tolist(), "copied", copied.tolist(), shared.dtype)
```

```text
torch.Size([2, 3]) torch.float32 cpu
column means tensor([2.5000, 3.5000, 4.5000])  product tensor([ 6., 15.])
reshape [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
permute [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
add a batch dimension torch.Size([1, 2, 3])
shared [7.0, 0.0, 0.0] copied [0.0, 0.0, 0.0] torch.float64
```

Now the traps you will meet in your first week, with their cures:

```python
weights = torch.ones(3)
try:
    shared @ weights
except RuntimeError as error:
    print("RuntimeError:", str(error)[:70])
print("fixed:", shared.float() @ weights)

device = "cuda" if torch.cuda.is_available() else "cpu"
y = x.to(device)
print("same numbers after moving:", torch.equal(y.cpu(), x))

big = torch.zeros(1000, 1000)
print("float32:", big.numel() * big.element_size() / 1e6, "MB  bfloat16:", big.bfloat16().element_size() * big.numel() / 1e6, "MB")
print("one number out:", x.sum().item(), type(x.sum().item()).__name__)
```

```text
RuntimeError: dot : expected both vectors to have same dtype, but found Double and F
fixed: tensor(7.)
same numbers after moving: True
float32: 4.0 MB  bfloat16: 2.0 MB
one number out: 21.0 float
```

## Common mistakes

- **Combining a tensor on the processor with one on the card.** The message: `Expected all tensors to be on the same device`.
- **Using `reshape` instead of `permute`** to swap axes. No error appears, and the data is scrambled.
- **Calling `.item()` at every step on the card.** The processor waits for the card each time, which slows training.
- **Forgetting `.float()`** when coming from NumPy.

## Exercises

**1.** You have an image shaped (28, 28) and the model expects (batch, channel, height, width). How do you convert it?

<details>
<summary>Solution</summary>

`image[None, None]` or `image.unsqueeze(0).unsqueeze(0)`, giving (1, 1, 28, 28).

</details>

**2.** An image library stores data as (height, width, channel). How do you convert it to PyTorch's order?

<details>
<summary>Solution</summary>

`image.permute(2, 0, 1)`, and not `reshape`.

</details>

**3.** How many megabytes does a batch of 64 colour images of 224×224 take in `float32`?

<details>
<summary>Solution</summary>

$64 \times 3 \times 224 \times 224 \times 4 \approx 38.5$ million bytes, or 38.5 megabytes.

</details>

## Summary

- Every tensor has a shape, a type and a device, and most errors are a mismatch in one.
- `from_numpy` shares memory, and `torch.tensor` copies.
- Weights are `float32`, and class numbers are `int64`.
- Choose the device in one line at the top of the program.

## References

1. PyTorch, [Tensors tutorial](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)
2. PyTorch, [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html)
3. PyTorch, [Broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/01-tensors.md) · [Previous: Debugging training that does not work](../06-neural-networks/10-debugging-training.md) · [Next: Autograd](../07-pytorch/02-autograd.md)
<!-- /nav -->
