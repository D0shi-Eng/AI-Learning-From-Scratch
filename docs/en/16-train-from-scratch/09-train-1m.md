<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/09-train-1m.md) · [Previous: Write the trainer](../16-train-from-scratch/08-write-the-trainer.md) · [Next: Train a 10M model](../16-train-from-scratch/10-train-10m.md)
<!-- /nav -->

# Train a 1M model

## What you will learn

- Running the whole project from text to a model that generates.
- Training the one-million-parameter model on the real data and reading its log.
- Judging the result by numbers: against the bigram, and for each language alone.

## The problem

Every part is ready: the cleaned data, the tokenizer, the model and the trainer. Time for the first run. We start with the smaller size for two reasons: it trains in under two minutes, so you find mistakes quickly, and it gives you the first point on the size curve. The question this lesson answers: did the model learn something real, or does it only look that way?

## An everyday example

Before flying a new aircraft on a long journey, a pilot makes a short flight around the airport. The aim is not to get anywhere but to check that every instrument behaves as expected. After landing they read the flight log, not their impression of it. Training the 1M model is that short flight.

## The idea in a picture

```mermaid
flowchart TB
    W["Wikipedia"] -->|"prepare"| T["29M tokens"]
    T -->|"train --size 1m"| C["best.pt"]
    C --> E["Loss per language"]
    C --> G["Samples"]
    B["Bigram"] --> E
```

## Explanation

**Just two commands.** Prepare, then train. Run them from the course folder after [downloading the data](02-collect-a-corpus.md). Training at this speed needs an NVIDIA card and [PyTorch with CUDA](../20-infrastructure/03-cuda-setup.md):

```bash
python -m labs.llm.prepare datasets/wikipedia datasets/tokens
python -m labs.llm.train --data datasets/tokens --size 1m --steps 3000 --batch 64 --out runs/1m
```

Preparing took about a minute and produced 28.8 million training tokens and 290 thousand for validation. Training is 3000 steps with batches of 64 sentences of 128 tokens, 24.6 million tokens, close to the Chinchilla rule for a one-million-parameter model (20 million). The data is in `datasets/` and the checkpoints in `runs/`, and Git ignores both folders. If training stops, run the same command again to continue from the last checkpoint. To start from zero, use a new `--out` folder.

**Read the log.** Every 250 steps the trainer writes a line: the step, the loss of the last batch, the validation loss, the gradient length, the learning rate and the seconds. Signs of healthy training: validation loss falls together with training loss, the gap between them is small, and the gradient length is stable, not jumping.

**Compare with the bigram.** A bigram model counts in the training data how often each token followed each token, and predicts from that alone. It is a fairly strong baseline, and building it takes seconds. If the transformer does not beat it, it learned nothing from the longer context. We measure each language alone, because the average hides a weak language behind a strong one.

**Then read the samples.** After the numbers, not before. We generate with temperature 0.8 and the top 50 tokens, with a fixed seed so the samples repeat.

## Work it out by hand

A loss of 4.23 on English means the model gives the correct token an average probability of $e^{-4.23} \approx 0.015$. That looks small, but compare it with guessing: $1/8192 \approx 0.00012$, so the model is about 120 times better. The bigram, at a loss of 4.74, gives $e^{-4.74} \approx 0.0087$, so the transformer is about 1.7 times better.

## Try it in code

First, the whole project on a small text that runs for any reader in seconds: tokenizer, then encoding, then training, then generation. The text is repeated, so here we want the model to memorise it, which is the first question on the checklist from the last lesson: if the model cannot memorise a small text, there is a bug in the code.

```python
import numpy as np
import torch
from labs.llm.tokenizer import Tokenizer
from labs.llm.model import Config
from labs.llm.train import Plan, fit

text = ("الشمس نجم في مركز المجموعة الشمسية. تدور الأرض حول الشمس مرة كل سنة. القمر يدور حول الأرض.\n"
        "The Sun is a star at the centre of the Solar System. The Earth goes around the Sun once a year. The Moon goes around the Earth.\n") * 40
tok = Tokenizer.train(text, 400)
ids = np.array(tok.encode(text), dtype=np.uint16)
config = Config(vocab=tok.size, context=48, width=64, layers=2, heads=4)
model, history = fit(ids, ids[:600], config, Plan(steps=200, batch=16, top=3e-3, warmup=20, every=50), log=lambda line: None)
print("tokens:", len(ids), " loss by step:", [round(h["valid"], 2) for h in history])
model.eval()
for prompt in ("تدور الأرض", "The Moon"):
    out = model.generate(torch.tensor([tok.encode(prompt)]), 15, temperature=0)
    print(repr(tok.decode(out[0].tolist())))
```

```text
tokens: 2080  loss by step: [0.28, 0.04, 0.02, 0.02]
'تدور الأرض حول الشمس مرة كل سنة. القمر يدور حول الأرض.\nThe Sun is'
'The Moon goes around the Earth.\nالشمس نجم في مركز المجموعة الشمسية. تدور الأرض'
```

The model completed both sentences exactly as they are in the text. The code is sound. Now the real results. The next blocks need the data and the checkpoints saved on your machine.

<!-- skip: needs the trained checkpoint -->
```python
import json, torch
history = json.loads(torch.load("runs/1m/last.pt", weights_only=True, map_location="cpu")["history"])
for row in history[::2] + [history[-1]]:
    print({k: row[k] for k in ("step", "train", "valid", "norm", "lr")})
print(f"seconds={history[-1]['seconds']} tokens={3000 * 64 * 128 / 1e6:.1f}M")
```

```text
{'step': 250, 'train': 5.8623, 'valid': 5.7992, 'norm': 0.409, 'lr': 0.002982}
{'step': 750, 'train': 5.0069, 'valid': 5.0873, 'norm': 0.539, 'lr': 0.00268}
{'step': 1250, 'train': 4.8044, 'valid': 4.8154, 'norm': 0.624, 'lr': 0.002082}
{'step': 1750, 'train': 4.5732, 'valid': 4.6662, 'norm': 0.695, 'lr': 0.001361}
{'step': 2250, 'train': 4.5054, 'valid': 4.5605, 'norm': 0.708, 'lr': 0.000723}
{'step': 2750, 'train': 4.4403, 'valid': 4.4932, 'norm': 0.762, 'lr': 0.00035}
{'step': 3000, 'train': 4.4248, 'valid': 4.4792, 'norm': 0.808, 'lr': 0.0003}
seconds=85.4 tokens=24.6M
```

<!-- skip: needs the prepared data and the trained checkpoint -->
```python
import numpy as np
from pathlib import Path
from labs.llm.report import bigram_loss, load, language_losses, samples, tokenizer_of

data = Path("datasets/tokens")
train = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
model, step = load("runs/1m/best.pt")
print("parameters:", model.count(), " best step:", step)
print("bigram:", {lang: round(bigram_loss(train, np.fromfile(data / f"valid_{lang}.bin", dtype=np.uint16), 8192), 3) for lang in ("ar", "en")})
print("model: ", language_losses(model, data))
for text in samples(model, tokenizer_of(data), ["كانت مدينة بغداد", "The city of London"]):
    print(repr(text))
```

```text
parameters: 977120  best step: 3000
bigram: {'ar': 5.428, 'en': 4.742}
model:  {'ar': 5.104, 'en': 4.23}
'كانت مدينة بغداد لتاريخ عام 1854.\nتوفي ماريا في عام 1824 قبل الميلاد في عام 1916.\nالمطالب في عام 1846، عين جيل وثيقا في جامعة كولومب'
"The city of London's Singrian Squan. The town was built on June 29, 1796.\nThe city is on the Mainte. The districts in the area of the"
```

The model beat the bigram in both languages: 5.10 against 5.43 in Arabic, and 4.23 against 4.74 in English. The gap between training and validation loss is small, so there is no memorising. Arabic is harder: Arabic text is only a quarter of the data, and Arabic word forms vary more. The samples look like Wikipedia in shape: dates, place names and phrases like "died in the year". But they have no coherent meaning: a person dies in a year before the common era and then in 1916. This is what we expected in the first lesson from a one-million-parameter model: it learns the shape of a language, not its knowledge.

## Common mistakes

- **Reading samples before numbers.** One nice sentence convinces you of a bad model.
- **The average alone.** It hides that Arabic lags far behind English.
- **Comparing models with different tokenizers.** Loss per token cannot be compared if the tokens differ. Compare loss per character or per byte.
- **The long run before the short one.** Two minutes on 1M reveal what an hour of waiting does not.
- **Not fixing the generation seed.** You cannot compare samples between two models.

## Exercises

**1.** Convert the Arabic loss of 5.10 to loss per character, given that an Arabic token holds 2.88 characters on average.

<details>
<summary>Solution</summary>

$5.10 / 2.88 = 1.77$ per character. For English $4.23 / 3.18 = 1.33$. The gap is smaller than it looks per token, but Arabic is still harder.

</details>

**2.** Why do we not expect the 1M model to complete "the capital of France is" correctly?

<details>
<summary>Solution</summary>

Because facts need capacity to store them. A million parameters, two thirds of them in the token table, barely suffice to learn spelling and common phrases.

</details>

**3.** Suggest one change to the data that improves Arabic without changing the model.

<details>
<summary>Solution</summary>

Increase the share of Arabic, for example by taking more Arabic Wikipedia files, or by reducing English until both languages are equal. Then measure both again, because English may get worse.

</details>

## Summary

- Two commands are enough: prepare, then train, with results in two folders that Git ignores.
- Test the code by memorising a small text before real training.
- The 1M model beat the bigram in both languages, and Arabic is harder.
- The samples imitate Wikipedia's shape without coherent meaning.

## References

1. Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT)
2. Eldan & Li (2023), [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)
3. Holtzman et al. (2020), [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/16-train-from-scratch/09-train-1m.md) · [Previous: Write the trainer](../16-train-from-scratch/08-write-the-trainer.md) · [Next: Train a 10M model](../16-train-from-scratch/10-train-10m.md)
<!-- /nav -->
