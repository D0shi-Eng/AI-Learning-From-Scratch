<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/06-dpo.md) · [Previous: QLoRA](../17-fine-tuning/05-qlora.md) · [Next: Distillation](../17-fine-tuning/07-distillation.md)
<!-- /nav -->

# DPO: tuning on preferences

## What you will learn

- How a model learns from preference pairs: a preferred answer and a rejected one.
- The DPO loss, and why it needs a reference model.
- A real failure we measured: likelihood displacement, and how an SFT term softens it.

## The problem

Instruction tuning needs the correct answer. But in many tasks it is hard to write the ideal answer and easy to say which of two answers is better. Learning from preferences uses those judgements. The older method, RLHF, trains a reward model and then uses reinforcement learning. DPO reaches the same goal with one simple loss. But the simplicity hides a trap we fell into, and we show it in numbers.

## An everyday example

Learning to cook from a taster who does not cook: they taste two dishes and say "the first is better". Over time you learn what they like. But if you focus only on making the second dish worse, you may ruin the first too, so the first stays "better" relatively while both are bad.

## The idea in a picture

```mermaid
flowchart TB
    P["Question"] --> C["Preferred"]
    P --> R["Rejected"]
    C --> M["Margin: how much each changed against the reference"]
    R --> M
    M --> L["-log σ(β · margin)"]
```

## Explanation

**The loss.** For each pair we compute the log probability of the preferred and the rejected answer under the model we train, and under a frozen reference model, a copy of the model before DPO. The margin is how much the preferred answer's probability rose against the reference, minus how much the rejected one's rose. The loss is $-\log \sigma(\beta \cdot \text{margin})$. The bigger the margin, the smaller the loss.

**Why the reference?** It measures change, not absolute probability, and acts as a rope that keeps the model from moving far from its starting point. The factor $\beta$ sets the strength of that rope: the smaller it is, the further the model may move. We used 0.1, the common value.

**Our experiment.** We took the model after LoRA tuning and asked it counting questions from new training examples. Every wrong answer it produced became a rejected answer, and the correct count a preferred one. This is a common setup today: preferences built from the model's own mistakes.

**The failure.** DPO alone raised the share of pairs where the model prefers the correct answer above 90%, but actual counting accuracy collapsed to near zero. The cause shows in one number: the log probability of the preferred answer itself fell a lot. The loss does not ask to raise the preferred answer's probability, only the difference. The easiest route to the difference is for both to fall, the rejected one faster. The probability went to other answers absent from the pairs, including meaningless ones. Researchers call this likelihood displacement.

**The fix.** We add to the loss an SFT term on the preferred answer: the mean negative log probability. This forces the model to keep the preferred answer likely. With this term the preferred answer's probability rose instead of collapsing, and the model stayed intact. But counting accuracy did not improve; it fell from about 0.69 to 0.50. The deeper lesson: preferences change what the model chooses among what it can do, and do not teach a skill it lacks. For counting, more correct SFT examples help more.

## Work it out by hand

One pair. The preferred answer's log probability is $-2.0$ under the model and $-1.5$ under the reference; the rejected one's is $-6.0$ and $-1.0$. The margin is $(-2.0 + 1.5) - (-6.0 + 1.0) = -0.5 + 5.0 = 4.5$. The loss with $\beta = 0.1$: $-\log \sigma(0.45) = 0.49$. Note that the preferred answer itself became less likely than under the reference, yet the margin is large and the loss fell. That is displacement in a single pair.

## Try it in code

```python
import torch
from labs.llm.finetune import dpo_loss

policy_chosen, ref_chosen = torch.tensor([-2.0]), torch.tensor([-1.5])
policy_rejected, ref_rejected = torch.tensor([-6.0]), torch.tensor([-1.0])
loss, win = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1)
print(f"loss={loss.item():.2f} preferred wins={win.item():.0f}")

print("both answers fall, rejected faster:")
for drop in (0.0, 2.0, 5.0, 10.0):
    loss, _ = dpo_loss(ref_chosen - drop, ref_rejected - 2 * drop, ref_chosen, ref_rejected)
    print(f"  chosen logprob={(ref_chosen - drop).item():6.1f} probability={torch.exp(ref_chosen - drop).item():.5f} loss={loss.item():.3f}")
```

```text
loss=0.49 preferred wins=1
both answers fall, rejected faster:
  chosen logprob=  -1.5 probability=0.22313 loss=0.693
  chosen logprob=  -3.5 probability=0.03020 loss=0.598
  chosen logprob=  -6.5 probability=0.00150 loss=0.474
  chosen logprob= -11.5 probability=0.00001 loss=0.313
```

The loss keeps falling while the preferred answer's probability collapses from 0.22 to 0.00001. The loss alone cannot see the problem. Now the real experiment:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from labs.llm.finetune import accuracy, add_lora, answer, batch, dpo_loss, make_tasks, merge_lora, sentences, sequence_logprob, task_data, tune
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
base, _ = load("runs/10m/best.pt", "cuda")
torch.manual_seed(0)
tune(base, add_lora(base), train, tok, lr=1e-3, device="cuda")
reference = merge_lora(base).eval()

counting = [e for e in make_tasks(sentences(tok, data)[0], 6000, 2) if e[0].startswith(("كم", "How"))][:1500]
pairs = [(q, a, got) for q, a in counting if (got := answer(reference, tok, q, device="cuda")) != a]
count_test = [e for e in test if e[0].startswith(("كم", "How"))]
print(f"pairs from mistakes: {len(pairs)} of {len(counting)}  counting accuracy before: {accuracy(reference, tok, count_test, 'cuda'):.3f}")

for name, sft_weight in (("DPO", 0.0), ("DPO + SFT term", 1.0)):
    torch.manual_seed(0)
    policy = copy.deepcopy(reference)
    optimizer = torch.optim.AdamW(add_lora(policy), lr=1e-4)
    rng = np.random.default_rng(0)
    for step in range(300):
        chosen = [pairs[i] for i in rng.integers(0, len(pairs), 16)]
        xc, yc, mc = batch([(q, a) for q, a, _ in chosen], tok, 256, "cuda")
        xr, yr, mr = batch([(q, r) for q, _, r in chosen], tok, 256, "cuda")
        with torch.no_grad():
            ref_c, ref_r = sequence_logprob(reference, xc, yc, mc), sequence_logprob(reference, xr, yr, mr)
        pol_c = sequence_logprob(policy, xc, yc, mc)
        loss, win = dpo_loss(pol_c, sequence_logprob(policy, xr, yr, mr), ref_c, ref_r)
        loss = loss - sft_weight * (pol_c / mc.sum(1)).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    change = (pol_c - ref_c).mean().item()
    print(f"{name}: preferred wins={win.item():.2f} preferred logprob change={change:+.2f} "
          f"counting accuracy={accuracy(policy, tok, count_test, 'cuda'):.3f} all tasks={accuracy(policy, tok, test, 'cuda'):.3f}")
```

```text
pairs from mistakes: 407 of 1500  counting accuracy before: 0.692
DPO: preferred wins=0.81 preferred logprob change=-8.29 counting accuracy=0.006 all tasks=0.430
DPO + SFT term: preferred wins=0.81 preferred logprob change=+0.73 counting accuracy=0.503 all tasks=0.737
```

DPO alone: the preferred answer wins most pairs, but its own probability fell a lot, and counting collapsed along with the other tasks. With the SFT term: the preferred answer's probability rose and the model did not collapse, but counting did not improve; it fell. This is an honest and important result: do not use DPO to teach a skill, use it to choose a style or behaviour the model can already produce, and always watch the preferred answer's probability, not the loss alone.

## Common mistakes

- **Watching only the loss and win rate.** Both can rise while the model collapses.
- **DPO to teach a missing skill.** Preferences choose, they do not teach.
- **A reference different from the starting point.** The margin measures an unreal change.
- **The tuning learning rate with DPO.** DPO is sensitive, so start with a smaller rate.
- **Pairs where preferred and rejected are identical.** Remove them before training.

## Exercises

**1.** Compute the loss in the worked example with $\beta = 0.5$.

<details>
<summary>Solution</summary>

$-\log \sigma(2.25) = 0.10$. A larger factor makes the same margin give a lower loss, so less pressure to move further.

</details>

**2.** Which number reveals displacement during training?

<details>
<summary>Solution</summary>

The change in the preferred answer's log probability against the reference. If it turns negative and keeps growing, the model is lowering the preferred answer together with the rejected one.

</details>

**3.** Suggest a task better suited to DPO in our model than counting.

<details>
<summary>Solution</summary>

For example, preferring an answer in the question's language over the other language, such as "العربية" over "Arabic" for an Arabic question. The model knows both forms, and the preference chooses between them.

</details>

## Summary

- DPO raises the margin of the preferred over the rejected answer, relative to a frozen reference.
- The margin can grow while both probabilities fall: that is likelihood displacement.
- An SFT term on the preferred answer prevents the collapse.
- Preferences choose among what the model can do, and do not teach a new skill.

## References

1. Rafailov et al. (2023), [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
2. Pal et al. (2024), [Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive](https://arxiv.org/abs/2402.13228)
3. Pang et al. (2024), [Iterative Reasoning Preference Optimization](https://arxiv.org/abs/2404.19733)
4. Razin et al. (2024), [Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization](https://arxiv.org/abs/2410.08847)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/06-dpo.md) · [Previous: QLoRA](../17-fine-tuning/05-qlora.md) · [Next: Distillation](../17-fine-tuning/07-distillation.md)
<!-- /nav -->
