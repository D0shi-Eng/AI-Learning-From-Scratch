<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/04-reproducibility.md) · [Previous: Experiment design and ablation](../26-research/03-experiment-design.md) · [Next: How to invent an architecture](../26-research/05-new-architectures.md)
<!-- /nav -->

# Reproducibility

## What you will learn

- The sources of randomness in a machine learning experiment, and how to pin them all.
- Why fixing the seed is not enough: floating-point summation order changes results across machines.
- What to publish so others can reproduce your result: code, environment, data, seeds and outputs.

## The problem

You published a paper with a 94.3% result. Another researcher ran your code and got 92.1%. Did you cheat? Did they err? Perhaps neither: a different seed, a different library version, a different graphics card, or a different data order. The "reproducibility crisis" is real across science, and in machine learning especially. And in this very course, we discovered that a lesson printed "−0.00" on Linux and "0.00" on Windows.

## An everyday example

A bread recipe from your grandmother: "a little flour, and a hot oven". You try to repeat it and fail. A reproducible recipe says: "250 grams of flour of type such-and-such, and 180 degrees for 35 minutes in a fan oven". And even then, your oven differs a little from hers, so the recipe also says what you should see: "until golden and a skewer comes out clean". A good recipe states the quantities, accepts a small difference, and defines what counts as success.

## The idea in a picture

```mermaid
flowchart TB
    R["A reproducible result"] --> C["Code: a specific version (commit)"]
    R --> E["Environment: library versions"]
    R --> D["Data: fingerprint"]
    R --> S["Seeds: every source of randomness"]
    R --> T["Tolerance: how much difference is acceptable?"]
```

## Explanation

**Sources of randomness.** Weight initialisation, data shuffling order, Dropout, data splitting and augmentation. And each library has its generator: Python's `random`, `numpy`, and `torch`. Pin them all with a recorded seed. After that, the same code with the same seed on the same machine usually gives the same result bit for bit. But on another machine or another card, it may not.

**Floating-point addition is not associative.** In a computer, $(a + b) + c$ does not always equal $a + (b + c)$, because each operation rounds the result. And libraries add in different orders depending on the processor, the number of threads and the available SIMD instructions. The difference is very small, in the seventh digit for float32, but it grows: in long training it accumulates, and around a decision threshold (the sign of a near-zero gradient, or a value near a rounding boundary) it flips the result. That is why, in this course, every value that varies across machines is printed as a judgement ("above 0.9: True"), not a number.

**What to publish.** The code at a specific version, a file with pinned library versions (`requirements.txt` with exact numbers), the data or how to get it with its fingerprint, the seeds, the run commands as they are, and the raw outputs, not just the summary. And better than all of that: a result with its spread over several seeds (lesson 03), so whoever repeats it knows whether their difference is within expectation. The CI system that reruns every piece of code in this course on Linux and Windows is a practical example: every difference between machines is caught automatically.

## Work it out by hand

float32 has about 7 significant digits. $10^8 + 1 - 10^8$: if we first add $10^8 + 1$, the result rounds to $10^8$ (the number has no room for the 1), then we subtract and get 0. If we order it $10^8 - 10^8 + 1$, we get 1. The same expression, two orders, two results. And with millions of numbers, each order gives a different small difference.

## Try it in code

```python
import hashlib
import json
import platform
import random
import numpy as np
import torch

big, one = np.float32(1e8), np.float32(1)
print(f"by hand: (1e8 + 1) - 1e8 = {(big + one) - big}, (1e8 - 1e8) + 1 = {(big - big) + one}")

values = np.random.default_rng(0).normal(0, 1, 1_000_000).astype(np.float32)
forward = np.float32(0)
for chunk in values.reshape(1000, 1000):
    forward += chunk.sum(dtype=np.float32)                            # one order: blocks in sequence
pairwise = values.sum(dtype=np.float32)                               # another order: pairwise summation inside numpy
exact = values.astype(np.float64).sum()
print("same numbers, different order, identical float32 sums:", forward == pairwise)
print("both within 1e-3 of the float64 sum:", abs(forward - exact) < 1e-3 and abs(pairwise - exact) < 1e-3)

def set_seed(seed):
    """pin every random generator in use"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def train(seed):
    set_seed(seed)
    torch.set_num_threads(1)
    x = torch.randn(256, 10)
    y = (x[:, 0] - x[:, 1] > 0).long()
    model = torch.nn.Sequential(torch.nn.Linear(10, 16), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(16, 2))
    optimiser = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(50):
        order = torch.randperm(256)                                   # data shuffling: another source of randomness
        for batch in order.split(32):
            optimiser.zero_grad()
            torch.nn.functional.cross_entropy(model(x[batch]), y[batch]).backward()
            optimiser.step()
    return torch.cat([p.flatten() for p in model.parameters()])

first, again, other = train(0), train(0), train(1)
print("same seed, same machine: bit-identical weights:", torch.equal(first, again))
print("different seed: weights differ:", not torch.equal(first, other))

record = {"seed": 0, "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
          "weights_sha256": hashlib.sha256(first.detach().numpy().tobytes()).hexdigest()[:12]}
print("record to publish with the result:", sorted(record))
```

```text
by hand: (1e8 + 1) - 1e8 = 0.0, (1e8 - 1e8) + 1 = 1.0
same numbers, different order, identical float32 sums: False
both within 1e-3 of the float64 sum: True
same seed, same machine: bit-identical weights: True
different seed: weights differ: True
record to publish with the result: ['numpy', 'python', 'seed', 'torch', 'weights_sha256']
```

The hand calculation appeared exactly: the order alone decides whether the one is lost. With a million numbers, the two orders gave different float32 sums, both close to the exact sum: neither is "wrong", but they are not identical. Pinning all the seeds made two training runs on the same machine bit-identical, despite Dropout and data shuffling. And a different seed gave different weights. Then we recorded what is published with the result: the seed, the environment versions, and the weights' fingerprint, so whoever repeats the experiment knows whether they got exactly the same model. We did not print the versions or the fingerprint itself here, because they differ across machines, and that is exactly the lesson.

## Common mistakes

- **Pinning one seed and forgetting another.** `torch` is fixed and `numpy` is not.
- **Expecting bitwise equality across machines.** Floating-point addition differs; define a tolerance.
- **Libraries without version numbers.** A new version silently changes results.
- **Publishing only the summary.** Raw outputs reveal what the average hides.
- **One number from one seed.** Publish the spread.

## Exercises

**1.** In float32, is $(10^8 + 1) + 1 = 10^8 + (1 + 1)$?

<details>
<summary>Solution</summary>

Usually not: the first loses each 1 to rounding, giving $10^8$, while the second adds 2 at once, which may round to $10^8 + 8$ or $10^8$ depending on the spacing of representable numbers.

</details>

**2.** A researcher repeated your experiment and got 93.8% instead of 94.3%, and your spread over 5 seeds is 0.4. Did they reproduce the result?

<details>
<summary>Solution</summary>

Roughly yes: the 0.5 difference is close to one deviation, within what randomness explains.

</details>

**3.** Name three things to put in an experiment's README.

<details>
<summary>Solution</summary>

For example: the exact run command, the pinned versions file, and how to get the data with its fingerprint; also the seeds, the expected time, and the hardware.

</details>

## Summary

- Pin every source of randomness, and record the seed.
- Floating-point addition depends on order; we measured: two different sums for the same million numbers.
- Bitwise equality is possible only on the same machine; across machines define a tolerance.
- Publish the code, the versions, the data, the seeds, and the spread.

## References

1. Goldberg (1991), [What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://doi.org/10.1145/103162.103163)
2. PyTorch, [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
3. Gundersen & Kjensmo (2018), [State of the Art: Reproducibility in Artificial Intelligence](https://doi.org/10.1609/aaai.v32i1.11503)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/26-research/04-reproducibility.md) · [Previous: Experiment design and ablation](../26-research/03-experiment-design.md) · [Next: How to invent an architecture](../26-research/05-new-architectures.md)
<!-- /nav -->
