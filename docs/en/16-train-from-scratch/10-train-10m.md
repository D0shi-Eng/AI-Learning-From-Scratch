<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/10-train-10m.md) · [Previous: Train a 1M model](../16-train-from-scratch/09-train-1m.md) · [Next: Planning a 100M model](../16-train-from-scratch/11-train-100m.md)
<!-- /nav -->

# Train a 10M model

## What you will learn

- Training the ten-million-parameter model on the graphics card.
- Comparing the two sizes by numbers and by samples.
- Reading the first signs of memorising when the data repeats.

## The problem

The million-parameter model worked, but its samples have no meaning. The next step is ten times the parameters. But our data is only 29 million tokens, and the Chinchilla rule asks for 200 million at this size. We will repeat the data about four times, the limit beyond which research found repetition loses its value. The questions: how much does the model improve, and does memorising begin?

## An everyday example

A student prepares for an exam with one book. The first reading teaches the most, the second fills the gaps, and the third and fourth help less. After that they start memorising pages by number instead of understanding them, improving on the book's own questions but not on new ones. That is what we watch in the gap between training and validation loss.

## The idea in a picture

```mermaid
flowchart LR
    D["29M tokens"] -->|"≈ ×4"| R["115M training tokens"]
    R --> M["10M model on the card"]
    M --> V["Validation: 3.31"]
    M --> T["Training: falls faster"]
```

## Explanation

**The settings.** 14000 steps with batches of 32 sentences of 256 tokens, 115 million tokens. A peak learning rate of 0.0015, half of what we used for the million, because wider models need smaller steps. Training in `bfloat16` on the card:

```bash
python -m labs.llm.train --data D:/AI-LEARNING/datasets/tokens --size 10m --steps 14000 --batch 32 --top 1.5e-3 --out D:/AI-LEARNING/runs/10m
```

**The time.** In the memory lesson we estimated about 6 minutes at 300 thousand tokens per second. The real run took 9 minutes, because evaluating and saving every 250 steps takes time, and because another model was running on the same card. A 50% gap between estimate and measurement is normal, and it is why we keep a margin.

**Reading the curve.** The training loss in the log is one batch's loss, so it fluctuates, and its gap to validation moves between 0.0 and 0.3. So we judge from the trend, not from one line. In the first thousand steps validation was below training. In the last three thousand steps the gap settled between 0.2 and 0.3, so training loss stayed consistently lower. This is the first sign of memorising: the model has seen each page about four times. The validation loss still falls until the end of training, so repetition has not hurt yet, but it is approaching its limit. With twice the steps, improvement would probably stop.

**The best checkpoint.** The `best.pt` file keeps the model at the lowest validation loss, here at step 13750, not the last one. The difference is tiny, but it shows why we keep the best one separately: if memorising continued, the last checkpoint would get worse while the best stays intact.

## Work it out by hand

Validation loss fell from 4.48 to 3.31 with ten times the parameters. The average probability of the correct token became $e^{-3.31} = 0.037$ instead of $e^{-4.48} = 0.011$, about 3.2 times larger. Compute grew a lot: $6ND$ for the million is $6 \times 0.98 \times 10^6 \times 2.46 \times 10^7 = 1.4 \times 10^{14}$, and for ten million $6 \times 1.01 \times 10^7 \times 1.15 \times 10^8 = 7.0 \times 10^{15}$, 50 times as much.

## Try it in code

We compute from the measured results: how much each language improved, and how much compute it cost. The numbers are written in the code because they are training results from our machine, and the next block measures them again from the saved checkpoints.

```python
import math

runs = {"1m": dict(n=977_120, tokens=3000 * 64 * 128, ar=5.104, en=4.230, seconds=85),
        "10m": dict(n=10_101_760, tokens=14000 * 32 * 256, ar=3.941, en=3.064, seconds=538)}
bigram = dict(ar=5.428, en=4.742)
for name, r in runs.items():
    flops = 6 * r["n"] * r["tokens"]
    print(f"{name:>3}: compute={flops:.1e} epochs={r['tokens'] / 28.77e6:.1f} "
          f"ar={r['ar']:.2f} (bigram -{bigram['ar'] - r['ar']:.2f}) en={r['en']:.2f} (bigram -{bigram['en'] - r['en']:.2f})")
for lang in ("ar", "en"):
    drop = runs["1m"][lang] - runs["10m"][lang]
    print(f"{lang}: loss fell {drop:.2f}, correct-token probability x{math.exp(drop):.1f}")
```

```text
 1m: compute=1.4e+14 epochs=0.9 ar=5.10 (bigram -0.32) en=4.23 (bigram -0.51)
10m: compute=7.0e+15 epochs=4.0 ar=3.94 (bigram -1.49) en=3.06 (bigram -1.68)
ar: loss fell 1.16, correct-token probability x3.2
en: loss fell 1.17, correct-token probability x3.2
```

<!-- skip: needs the prepared data and the trained checkpoint -->
```python
import json, torch
from pathlib import Path
from labs.llm.report import load, language_losses, samples, tokenizer_of

data = Path("D:/AI-LEARNING/datasets/tokens")
history = json.loads(torch.load("D:/AI-LEARNING/runs/10m/last.pt", weights_only=True, map_location="cpu")["history"])
for row in history[3::8] + [history[-1]]:
    print(f"step={row['step']:5} train={row['train']:.2f} valid={row['valid']:.2f} gap={row['valid'] - row['train']:+.2f}")
model, step = load("D:/AI-LEARNING/runs/10m/best.pt")
print("best step:", step, language_losses(model, data))
for text in samples(model, tokenizer_of(data), ["كانت مدينة بغداد", "The city of London"]):
    print(repr(text))
```

```text
step= 1000 train=4.72 valid=4.62 gap=-0.11
step= 3000 train=3.62 valid=3.88 gap=+0.27
step= 5000 train=3.51 valid=3.68 gap=+0.17
step= 7000 train=3.54 valid=3.56 gap=+0.02
step= 9000 train=3.25 valid=3.45 gap=+0.20
step=11000 train=3.18 valid=3.37 gap=+0.19
step=13000 train=3.08 valid=3.32 gap=+0.24
step=14000 train=2.98 valid=3.31 gap=+0.33
best step: 13750 {'ar': 3.941, 'en': 3.064}
'كانت مدينة بغداد لتصبح أول منطقة حرة حرة في سنة 832م، وقد أدت إلى الاستقلال الكاثوليك في العام 637م-84م، وتنتقل في العام'
'The city of London is on the banks of the Oberhard Railway and is in the south of the town of Kunston and south of St. Paul and the Railway is'
```

Both languages improved by about the same amount, so the average probability of the correct token more than tripled in each. The samples are clearly better: sentences are longer and more grammatical, and phrases like "on the banks of" and "in the south of" are in the right place. But the meaning is still invented: there is no Oberhard Railway, and Baghdad did not become a "free zone" in 832. The model learned how Wikipedia writes, not what it knows.

## Common mistakes

- **The same learning rate for every size.** Wider models need a smaller rate.
- **Always taking the last checkpoint.** Take the best one on validation.
- **Repeating data more than four times without watching the gap.**
- **Comparing the two sizes with one sample each.** Fix the seed and compare several samples, and above all compare the numbers.
- **Crediting the improvement to size alone.** The larger model also saw five times the data and 50 times the compute.

## Exercises

**1.** How do you find out how much of the improvement came from size and how much from the extra data?

<details>
<summary>Solution</summary>

Two more runs: a 1M model on 115 million tokens, and a 10M model on 25 million. Each run changes one factor.

</details>

**2.** At step 14000 the training loss was 2.98 and validation 3.31. Why do we not treat the gap of 0.33 as full memorising?

<details>
<summary>Solution</summary>

Because the logged training loss is one batch's loss and it fluctuates, and because validation is still falling. Harmful memorising shows when validation rises or stops.

</details>

**3.** If we add three more Arabic Wikipedia files, how do you expect the numbers to change?

<details>
<summary>Solution</summary>

Arabic improves more than English because its share grows, and repetition drops, so the gap between training and validation shrinks. Then we measure to be sure.

</details>

## Summary

- A 10M model in 9 minutes on a shared card, with a validation loss of 3.31.
- Both languages improved, and the correct token became more than three times as likely.
- Repeating four times started opening a gap between training and validation.
- The samples write like Wikipedia and invent facts.

## References

1. Muennighoff et al. (2023), [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)
2. Hoffmann et al. (2022), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
3. Biderman et al. (2023), [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://arxiv.org/abs/2304.01373)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/10-train-10m.md) · [Previous: Train a 1M model](../16-train-from-scratch/09-train-1m.md) · [Next: Planning a 100M model](../16-train-from-scratch/11-train-100m.md)
<!-- /nav -->
