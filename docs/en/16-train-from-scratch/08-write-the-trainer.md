<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/08-write-the-trainer.md) · [Previous: Write the transformer line by line](../16-train-from-scratch/07-write-the-model.md) · [Next: Train a 1M model](../16-train-from-scratch/09-train-1m.md)
<!-- /nav -->

# Write the trainer

## What you will learn

- How the trainer picks batches, updates the weights, evaluates and saves.
- The learning-rate schedule: a warm-up then a cosine decay.
- How training resumes after an interruption and reaches exactly the same result.

## The problem

You wrote a training loop in the PyTorch module. But training a real language model adds demands: the data is a file of tens of millions of tokens that does not load into memory, training takes hours and can be interrupted, the learning rate must change over time, and a `nan` can appear suddenly. The trainer in `labs/llm/train.py` handles all of this in about a hundred lines.

## An everyday example

A runner training for a marathon does not start the first day at full speed but warms up. Then they train hard, then ease off before the race. They write down their progress every week, so if they fall ill for a week they continue from the last page, not from the beginning. The warm-up and easing off are the learning-rate schedule, and the notebook is the checkpoint.

## The idea in a picture

```mermaid
flowchart TB
    S["Learning rate for this step"] --> B["Random batch from the file"]
    B --> F["Forward in bfloat16, then loss"]
    F --> G["Backward → clip → AdamW step"]
    G -->|"every 250 steps"| E["Evaluate, save, then log"]
    G --> S
    E --> S
```

## Explanation

**The data.** We store the tokens in a `uint16` file and open it with `np.memmap`, so the operating system reads only the parts needed. For each example in the batch we pick a random start and take `context + 1` tokens: the first up to the one before last are the input, and the second up to the last are the targets. The random starts come from a seeded generator whose state we save, which matters for resuming.

**The learning rate.** In the first 100 steps it rises linearly from zero to the peak, because Adam at the start does not yet know the size of the gradients, and large steps can spoil the initialisation. After that it falls along half a cosine wave to 10% of the peak. Why not to zero? Because the last steps would be almost useless.

**AdamW with two groups.** We apply weight decay to matrices only, not to biases or normalisation weights. Those are few numbers that do not cause memorisation, and pulling them towards zero does harm. We use $\beta_2 = 0.95$ instead of 0.999, because language models sometimes produce sudden large gradients, and the smaller value lets Adam adapt to them faster.

**Protection.** We clip the total gradient length to 1 before every step, so one strange batch cannot ruin the model. We check that the loss is finite: if a `nan` appears the program stops at once with a clear message, instead of continuing for hours while saving broken weights.

**Saving and resuming.** Every 250 steps we evaluate and save a complete checkpoint: weights, optimiser, the batch generator's state, the step and the history. We first write to a temporary file, then replace the old one in a single operation, so if the power fails while writing, the old checkpoint stays intact. We save the best model on validation in a separate file. On start, if the trainer finds a previous checkpoint, it continues from it. We write the log after saving, so every line you see in the log has a saved checkpoint.

## Work it out by hand

The peak is 0.003, the warm-up 100 steps and the total 3000. At step 49: $0.003 \times 50/100 = 0.0015$. At step 1550, halfway through the decay: progress is $1450/2900 = 0.5$, $\cos(\pi/2) = 0$, so the rate is $0.003 \times (0.1 + 0.9 \times 0.5) = 0.00165$. At the last step: $\cos(\pi) = -1$, so the rate is $0.003 \times 0.1 = 0.0003$.

## Try it in code

```python
import json, tempfile
from pathlib import Path
import numpy as np
from labs.llm.model import Config
from labs.llm.train import Plan, fit, rate

plan = Plan(steps=3000, warmup=100, top=3e-3)
print("rates:", [round(rate(s, plan), 5) for s in (0, 49, 99, 1550, 3000)])

rng = np.random.default_rng(0)
words = rng.integers(0, 50, 2000)                                # random "words"
tokens = np.stack([words, (words * 7 + 3) % 50], 1).reshape(-1).astype(np.uint16)   # each word followed by something predictable
config = Config(vocab=50, context=32, width=48, layers=2, heads=4)
plan = Plan(steps=300, batch=16, top=3e-3, warmup=30, every=100)
quiet = lambda line: None

_, straight = fit(tokens, tokens[:1000], config, plan, log=quiet)

class PowerCut(Exception): pass
def cut_at_200(line):
    if json.loads(line)["step"] == 200: raise PowerCut

with tempfile.TemporaryDirectory() as folder:
    try:
        fit(tokens, tokens[:1000], config, plan, out=Path(folder), log=cut_at_200)
    except PowerCut:
        print("interrupted after step 200, files:", sorted(p.name for p in Path(folder).iterdir()))
    _, resumed = fit(tokens, tokens[:1000], config, plan, out=Path(folder), log=lambda line: print(line if line.startswith("resumed") else f"logged step {json.loads(line)['step']}"))

for a, b in zip(straight, resumed):
    print(f"step {a['step']}: straight valid={a['valid']:.3f} resumed valid={b['valid']:.3f}")
print("identical:", [r["valid"] for r in straight] == [r["valid"] for r in resumed])
print(f"lower bound: half the tokens are predictable, so about ln(50) / 2 = {np.log(50) / 2:.2f}")
```

```text
rates: [3e-05, 0.0015, 0.003, 0.00165, 0.0003]
interrupted after step 200, files: ['best.pt', 'last.pt']
resumed at step 200
logged step 300
step 100: straight valid=2.426 resumed valid=2.426
step 200: straight valid=2.133 resumed valid=2.133
step 300: straight valid=2.012 resumed valid=2.012
identical: True
lower bound: half the tokens are predictable, so about ln(50) / 2 = 1.96
```

The run resumed after the interruption reached the same numbers as the uninterrupted one, because the checkpoint saved everything: weights, optimiser and the batch generator's state. The loss approached the theoretical floor: half the tokens are random and cannot be predicted, and half can be predicted exactly from the previous token.

## Common mistakes

- **Saving only the weights.** Resuming restarts Adam from zero and changes the batches, so it is no longer the same experiment.
- **Writing over the checkpoint directly.** An interruption while writing destroys the only checkpoint.
- **Weight decay on every parameter.** It harms normalisation weights and biases.
- **Not checking for `nan`.** Training continues for hours and saves broken weights.
- **Evaluating on the first windows only.** This happened in our first version: the validation file started with Arabic, so we measured Arabic alone. Now the windows are spread over the whole file.

## Exercises

**1.** Compute the learning rate at steps 100 and 2275 with the same plan.

<details>
<summary>Solution</summary>

At 100 the decay starts with progress zero, so the rate is 0.003. At 2275 progress is $2175/2900 = 0.75$, $\cos(0.75\pi) = -0.707$, so the rate is $0.003 \times (0.1 + 0.9 \times 0.146) = 0.00069$.

</details>

**2.** Why do we write the log after saving and not before?

<details>
<summary>Solution</summary>

If we wrote it before saving and the program stopped, the log would show progress with no saved checkpoint, and you would think you are resuming from step 200 when you are resuming from 100.

</details>

**3.** After 1000 steps the training loss was 3.1 and validation 3.3, then it suddenly became `nan`. What do you try?

<details>
<summary>Solution</summary>

Resume from the last good checkpoint with a lower learning rate, make sure gradient clipping works, inspect the batch that caused it, and check that the loss is computed in `float32`.

</details>

## Summary

- Data from `memmap`, random starts from a generator whose state is saved.
- A linear warm-up then a cosine decay to 10%.
- AdamW with decay on matrices only, gradient clipping and a stop on `nan`.
- A complete checkpoint written safely, so resuming repeats exactly the same experiment.

## References

1. Loshchilov & Hutter (2019), [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
2. Loshchilov & Hutter (2017), [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983)
3. Goyal et al. (2017), [Accurate, Large Minibatch SGD](https://arxiv.org/abs/1706.02677)
4. NumPy, [numpy.memmap](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/08-write-the-trainer.md) · [Previous: Write the transformer line by line](../16-train-from-scratch/07-write-the-model.md) · [Next: Train a 1M model](../16-train-from-scratch/09-train-1m.md)
<!-- /nav -->
