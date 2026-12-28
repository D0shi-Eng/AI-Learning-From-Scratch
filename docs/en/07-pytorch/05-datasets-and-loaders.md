<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/05-datasets-and-loaders.md) · [Previous: The complete training loop](../07-pytorch/04-training-loop.md) · [Next: GPUs and mixed precision](../07-pytorch/06-gpu-and-mixed-precision.md)
<!-- /nav -->

# Dataset and DataLoader

## What you will learn

- Separating "how do I read an example" from "how do I form a batch".
- Writing your own dataset and batching examples of different lengths.
- Finding out whether data is what slows your training.

## The problem

In the previous lessons all the data sat in one tensor in memory. Now you have 100,000 images on disk, larger than your memory. You have sentences of different lengths that do not line up in an array. And a fast graphics card waits for a slow processor that opens files one at a time. We need an organised supply line between the disk and the model.

## An everyday example

A busy restaurant. The **storekeeper** knows where everything is and fetches one item when given its number: that is the dataset. The **waiter** gathers orders on a tray, changes their order, and sends helpers so that the next tray is ready before anyone asks: that is the data loader. The chef (the graphics card) never waits if both do their work well.

## The idea in a picture

```mermaid
flowchart TB
    D["Disk"] --> S["Dataset<br/>__getitem__(i)"]
    S --> W1["worker 1"]
    S --> W2["worker 2"]
    W1 --> C["collate_fn<br/>forms the batch"]
    W2 --> C
    C --> G["Graphics card"]
```

## Explanation

**A Dataset** is a class with two functions: `__len__` gives the count and `__getitem__(i)` gives example number `i`. It knows nothing about batches or shuffling. Read the list of files in `__init__` and open each file only in `__getitem__`, so memory does not fill up.

**A DataLoader** does the rest:

| Setting | Meaning |
|---|---|
| `batch_size` | examples per batch |
| `shuffle=True` | a new shuffle each epoch, for training only |
| `num_workers` | helper processes that prepare batches ahead |
| `pin_memory=True` | faster transfer to the graphics card |
| `drop_last=True` | ignore an incomplete last batch |
| `collate_fn` | how a list of examples becomes a batch |

**Different lengths.** Sentences are not equal. We fill short ones with a padding value until they match the longest in **their batch**, and keep a mask that says which places are real. The loss must ignore padding, which is why cross-entropy has `ignore_index`. Grouping sentences of similar length reduces wasted computation.

**Is data the bottleneck?** Time a pass over the data loader alone, without a model, and compare it with a full epoch. If they are close, the card is waiting. The cures, in order: prepare data in advance and save it in a fast format, then raise `num_workers`, then move transformations to the card.

**A note for Windows and macOS users.** Each worker starts a new copy of the program, so put the main code under `if __name__ == "__main__":`, or every worker will start the training again. Begin with `num_workers=0` until everything works, because its error messages are much clearer.

## Try it in code

```python
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

class Reviews(Dataset):
    def __init__(self, rows):
        self.rows = rows
        words = sorted({w for text, _ in rows for w in text.split()})
        self.numbers = {w: i for i, w in enumerate(words, start=1)}       # zero is reserved for padding

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text, label = self.rows[i]
        return torch.tensor([self.numbers[w] for w in text.split()]), label

def collate(examples):
    texts, labels = zip(*examples)
    padded = pad_sequence(texts, batch_first=True, padding_value=0)
    return padded, padded != 0, torch.tensor(labels)

data = Reviews([("good food", 1), ("very bad service", 0), ("good", 1), ("bad food and very bad service", 0), ("very good", 1)])
print("one example:", data[1])
for tokens, mask, labels in DataLoader(data, batch_size=2, collate_fn=collate):
    print(tuple(tokens.shape), "real words", int(mask.sum()), "of", mask.numel(), "labels", labels.tolist())
```

```text
one example: (tensor([6, 2, 5]), 0)
(2, 3) real words 5 of 6 labels [1, 0]
(2, 6) real words 7 of 12 labels [1, 0]
(1, 2) real words 2 of 2 labels [1]
```

Each batch has its own width, set by its longest sentence. Now we check the shuffling, and that padding does not spoil the average:

```python
torch.manual_seed(0)
loader = DataLoader(range(6), batch_size=2, shuffle=True)
for epoch in (1, 2):
    print("epoch", epoch, [b.tolist() for b in loader])

vectors = torch.tensor([[1.0], [3.0], [0.0], [0.0]])                      # two real words and two padding places
mask = torch.tensor([True, True, False, False])
print("wrong mean", vectors.mean().item(), " right mean", (vectors[:, 0] * mask).sum().item() / mask.sum().item())

logits, target = torch.zeros(4, 5), torch.tensor([2, 3, 0, 0])
logits[2:, 1] = 9.0                                                       # the model babbles on the padding
f = torch.nn.functional.cross_entropy
print(f"loss with padding {f(logits, target):.2f}  ignoring it {f(logits, target, ignore_index=0):.2f}")
```

```text
epoch 1 [[0, 4], [3, 5], [2, 1]]
epoch 2 [[2, 3], [1, 5], [4, 0]]
wrong mean 1.0  right mean 2.0
loss with padding 5.30  ignoring it 1.61
```

## Common mistakes

- **Shuffling validation data.** It does not spoil the average, but it makes comparing examples between experiments harder.
- **Including padding in the mean or the loss.**
- **Opening all files in `__init__`.** Memory fills before the first step.
- **Random augmentation with one NumPy seed shared by all workers.** In some setups every worker repeats the same changes. Check by printing samples.

## Exercises

**1.** With 1,000 examples and a batch size of 64, how many batches are there with `drop_last=False` and with `True`?

<details>
<summary>Solution</summary>

16 (the last has 40), then 15.

</details>

**2.** A batch of 32 sentences: 31 of length 10 and one of length 500. What share is padding, and what is the solution?

<details>
<summary>Solution</summary>

There are $32 \times 500 = 16000$ places and 810 real ones, so 95% is padding. Group sentences of similar length, truncate the long ones, or split them.

</details>

**3.** Write a dataset for a folder of images named like `cat_001.png`, taking the label from the name.

<details>
<summary>Solution</summary>

In `__init__`: `self.files = sorted(Path(folder).glob("*.png"))`. In `__getitem__` open `self.files[i]`, with the label `self.files[i].name.split("_")[0]` mapped to a class number. `sorted` makes the result the same on every machine.

</details>

## Summary

- A dataset gives one example, and a data loader forms batches.
- Different lengths need padding and a mask.
- Losses and means must ignore padding.
- Time the data alone to learn whether it causes the slowness.

## References

1. PyTorch, [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)
2. PyTorch, [torch.utils.data](https://docs.pytorch.org/docs/stable/data.html)
3. PyTorch, [Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/07-pytorch/05-datasets-and-loaders.md) · [Previous: The complete training loop](../07-pytorch/04-training-loop.md) · [Next: GPUs and mixed precision](../07-pytorch/06-gpu-and-mixed-precision.md)
<!-- /nav -->
