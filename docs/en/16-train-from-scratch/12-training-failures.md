<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/12-training-failures.md) · [Previous: Planning a 100M model](../16-train-from-scratch/11-train-100m.md) · [Next: When should you fine-tune?](../17-fine-tuning/01-when-to-fine-tune.md)
<!-- /nav -->

# When training fails

## What you will learn

- Recognising the most common forms of training failure from the curves.
- Telling memorisation, leakage and a wrong learning rate apart.
- A checklist to go through when nothing works.

## The problem

Training does not usually fail with an error message. The program runs to the end and saves a model, then you discover the model learned nothing, or learned too much in a useless way. The difference between a beginner and an expert is that the expert knows the shape of each failure in the loss curve and knows which check separates the causes.

## An everyday example

A doctor does not treat "illness" but reads the symptoms: fever with a cough is one thing, fever with stomach pain another. Then they order one test that separates the two possibilities instead of trying medicines one after another. Do the same with a model: read both curves together, then choose the check.

## The idea in a picture

```mermaid
flowchart TB
    A["Validation loss does not fall"] --> B{"Training loss?"}
    B -->|"does not fall either"| C["Learning rate, data or code"]
    B -->|"falls a lot"| D["Memorising: more data or a smaller model"]
    E["Validation suspiciously good"] --> F["Leak: data or mask"]
```

## Explanation

**A learning rate that is too large.** The loss jumps, then settles near the guessing level, or becomes `nan`. The steps jump over the valley. Gradient clipping prevents a full explosion, but it does not make a large rate good: the model remains unable to learn. Divide the rate by 3 or 10, and lengthen the warm-up.

**A learning rate that is too small.** The loss falls very slowly and steadily. It looks as if everything works, but you will need a hundred times the time. Its sign is that the ratio of update size to weight size is very small, far below one in a thousand.

**Memorising.** The training loss falls close to zero and the validation loss rises. The model is bigger than the data, or you repeated the data many times. The fix is more data, a smaller model, or stopping at the best validation loss, which is what the `best.pt` file does.

**Leakage.** The validation loss is excellent, better than you expect, then the model generates poor text. The three causes: validation pages are in training, the causal mask is missing so the model sees the answer, or the targets are not shifted. The check: compute the loss on a text you wrote just now by hand. If it is much worse than the validation loss, there is a leak.

**Sudden spikes.** A good curve, then a big jump in one step, then a slow recovery. Usually a strange batch with a rare token or a long repeated text. Gradient clipping and $\beta_2 = 0.95$ soften their effect. If they repeat, inspect the data around those steps, and resume from a checkpoint before them while skipping the batch.

**The checklist.** Before any big change: is the first loss close to $\ln V$? Can the model memorise one small batch down to a loss near zero? If not, there is a bug in the code. Does decoding a batch give readable text with targets shifted by one token? Is the loss on fresh text close to the validation loss? These four questions solve most problems in minutes.

## Work it out by hand

The vocabulary has 50 tokens. The expected first loss is $\ln 50 = 3.91$. After good training the validation loss reaches about 2.8. A model with a learning rate far too large stays near 3.9, meaning it learned nothing. A model memorising 300 tokens gets a training loss of 0.1 and a validation loss above 5, worse than guessing, because it is confident in wrong memorised answers.

## Try it in code

```python
import numpy as np
from labs.llm.model import Config
from labs.llm.train import Plan, fit, evaluate

rng = np.random.default_rng(0)
words = rng.integers(0, 50, 2000)
tokens = np.stack([words, (words * 7 + 3) % 50], 1).reshape(-1).astype(np.uint16)
train, valid = tokens[:3000], tokens[3000:]
config = Config(vocab=50, context=32, width=48, layers=2, heads=4)

def run(data=train, check=valid, **changes):
    settings = dict(steps=300, batch=16, top=3e-3, warmup=30, every=300) | changes
    model, history = fit(data, check, config, Plan(**settings), log=lambda line: None)
    return evaluate(model, data, 32, "cpu"), history[-1]["valid"]

train_loss, valid_loss = run()
print(f"good:          train={train_loss:.1f} valid={valid_loss:.1f}")
train_loss, valid_loss = run(top=0.3)
print(f"rate x100:     learned={valid_loss < 3.2}")
train_loss, valid_loss = run(top=3e-5)
print(f"rate /100:     train={train_loss:.1f} valid={valid_loss:.1f}")
train_loss, valid_loss = run(data=train[:300], steps=600)
print(f"memorising:    train={train_loss:.1f} valid={valid_loss:.1f}")
train_loss, valid_loss = run(check=train)
print(f"leak:          train={train_loss:.1f} valid={valid_loss:.1f}  fresh text={evaluate(fit(train, train, config, Plan(steps=300, batch=16, top=3e-3, warmup=30, every=300), log=lambda line: None)[0], valid, 32, 'cpu'):.1f}")
```

```text
good:          train=1.9 valid=2.8
rate x100:     learned=False
rate /100:     train=3.7 valid=3.7
memorising:    train=0.1 valid=5.8
leak:          train=1.9 valid=1.9  fresh text=2.8
```

Each failure has a fingerprint. The large rate learned nothing. The small rate did not get below 3.7 in the same time. Memorising: training 0.1 and validation worse than guessing. Leakage: a "validation" loss of 1.9 looks excellent, but the loss on fresh text is 2.8, so the first number lied. We do not print the numbers of the large-rate case, because they change between machines, as chaotic computation is sensitive to the smallest rounding difference, so we keep only the verdict.

## Common mistakes

- **Changing five things at once.** You will not know which fixed the problem.
- **Judging from training loss alone.** Memorising looks like success.
- **Celebrating an amazing validation loss.** Check for leaks first.
- **Training from scratch again after every spike.** Resume from a checkpoint before it.
- **Skipping the one-batch memorisation test.** The fastest way to catch code bugs.

## Exercises

**1.** Training and validation loss are both 4.0 and have not moved for a thousand steps, with a vocabulary of 8192. What are the possibilities?

<details>
<summary>Solution</summary>

The model learned something (below 9.0), then stopped. The learning rate became very small at the end of the schedule, or the model is too small for the data. Try a slightly larger model, or a higher rate during the decay.

</details>

**2.** The validation loss is 0.3 for a 1M model on Wikipedia. What do you do first?

<details>
<summary>Solution</summary>

Suspect a leak. Compute the loss on a paragraph you wrote by hand, and check that the split is by page, the causal mask is present and the targets are shifted.

</details>

**3.** The model cannot memorise a single batch of 4 sentences even after 500 steps. Where is the bug most likely?

<details>
<summary>Solution</summary>

In the code, not the data: the optimiser does not see the parameters, `zero_grad` is in the wrong place, `optimizer.step()` is missing, or the learning rate is zero.

</details>

## Summary

- Read the training and validation curves together.
- A large rate stays near guessing, a small one falls slowly.
- Memorising: very low training loss and rising validation. Leakage: suspiciously good validation.
- Always start with the four-question checklist.

## References

1. Karpathy (2019), [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
2. Google, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)
3. Zhang et al. (2022), [OPT: Open Pre-trained Transformer Language Models](https://arxiv.org/abs/2205.01068)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/12-training-failures.md) · [Previous: Planning a 100M model](../16-train-from-scratch/11-train-100m.md) · [Next: When should you fine-tune?](../17-fine-tuning/01-when-to-fine-tune.md)
<!-- /nav -->
