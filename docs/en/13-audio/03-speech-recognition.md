<!-- nav -->
[Contents](README.md) · [العربية](../../ar/13-audio/03-speech-recognition.md) · [Previous: Spectrograms](../13-audio/02-spectrograms.md) · [Next: Text to speech](../13-audio/04-text-to-speech.md)
<!-- /nav -->

# Speech recognition

## What you will learn

- The speech recognition problem: long audio against short text, with no alignment between them.
- The CTC loss: how the network learns without being told when each character was said.
- Building a complete recogniser for phone-keypad tone sequences, and measuring its error rate.

## The problem

Two seconds of speech give 200 spectrogram columns, and the matching sentence may be 20 characters. Which columns correspond to which character? We do not know: speakers stretch some sounds and shorten others, and pause. Labelling millions of hours by hand with each character's position is impossible. We want to give the model only the audio and the text, and have it find the alignment itself.

## An everyday example

You hear someone dictating a phone number: "five... three three... seven". Some digits came quickly, some slowly, with pauses between some. You write "5337" without caring about timing. But notice "three three": you must know they are two digits, not one long one. CTC solves exactly this problem.

## The idea in a picture

```mermaid
flowchart TB
    A["Audio"] --> S["Spectrogram: T columns"]
    S --> N["Network: a distribution over symbols + blank per column"]
    N --> G["Best symbol per column: 5 5 _ 3 _ 3 3 _ 7"]
    G --> C["Merge repeats, drop blanks: 5337"]
```

## Explanation

**The idea.** The network outputs, for each spectrogram column, a distribution over characters plus an extra symbol called "blank". To turn the output into text: merge adjacent repeated symbols, then remove the blanks. So `55_3_337_` becomes `5337`. The blank between the two threes is what makes them two digits; without it they merge.

**The loss.** Very many paths give the same text: `5_337`, `55_3__37`, `_5_33_37` and others. The CTC loss sums the probabilities of all these paths and tells the network: raise that sum. We do not specify a particular path, so the network picks the most suitable alignment itself. Summing over an enormous number of paths is done efficiently with dynamic programming, as in the edit distance algorithm.

**Measurement.** We measure systems by word error rate (WER) or character error rate (CER): the number of substitutions, deletions and insertions needed to turn the output into the correct text, divided by the length of the correct text. Today's systems reach under 5% WER on clear English speech, and much higher on dialects and noise.

**Modern systems.** wav2vec 2.0 learns speech representations from many hours without text, then is tuned with CTC on a little transcribed text. Whisper is an encoder-decoder transformer (module 10) trained on 680 thousand hours, generating text token by token instead of CTC, and it supports Arabic and many languages. Our experiment uses CTC on a small task that trains on a CPU in seconds: phone-keypad tones.

**Our task.** Each phone key produces two tones together (the DTMF system): one of four low and one of three high. We generate key sequences with random lengths, pauses and strong noise, and ask the network to write the keys. This is very simplified speech, but it carries the whole problem: long audio, short text, unknown alignment, and repeated consecutive keys.

## Work it out by hand

The network chose for seven columns: `4 4 _ _ 4 1 1`. Merge repeats: `4 _ 4 1`. Remove blanks: `441`. The correct text is `4411`. The distance: one deleted character, so CER $= 1 / 4 = 25\%$. Had it chosen `4 _ 4 1 _ 1 _` it would have given exactly `4411`.

## Try it in code

```python
import numpy as np
import torch
from torch import nn

RATE, KEYS, BLANK = 8000, "123456789*0#", 12
LOW, HIGH = (697, 770, 852, 941), (1209, 1336, 1477)          # the phone keypad frequencies

def utterance(rng, length):
    keys = "".join(rng.choice(list(KEYS), length))
    parts = []
    for key in keys:
        i, t = KEYS.index(key), np.arange(int(rng.integers(400, 1200))) / RATE
        parts += [np.zeros(int(rng.integers(160, 480))),
                  (np.sin(2 * np.pi * LOW[i // 3] * t) + np.sin(2 * np.pi * HIGH[i % 3] * t)) * rng.uniform(0.3, 1.0)]
    audio = np.concatenate(parts + [np.zeros(240)])
    return audio + rng.normal(0, 0.3, len(audio)), keys

def features(audio, window=256, hop=128):
    frames = np.lib.stride_tricks.sliding_window_view(audio, window)[::hop] * np.hanning(window)
    spec = np.log(np.abs(np.fft.rfft(frames, axis=1))[:, 10:100] ** 2 + 1e-3)       # 312 to 3125 Hz
    return torch.tensor((spec - spec.mean()) / spec.std(), dtype=torch.float32)

def greedy(logits):
    out, previous = [], None
    for symbol in logits.argmax(-1).tolist():
        if symbol != previous and symbol != BLANK:            # merge repeats, drop blanks
            out.append(KEYS[symbol])
        previous = symbol
    return "".join(out)

def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return row[-1]

print("collapse rule: '44__411' ->", repr(greedy(torch.eye(13)[[3, 3, 12, 12, 3, 0, 0]])), "| '4_41_1_' ->", repr(greedy(torch.eye(13)[[3, 12, 3, 0, 12, 0, 12]])))
torch.manual_seed(0)
model = nn.Sequential(nn.Conv1d(90, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 13, 1))
run = lambda x: model(x.transpose(1, 2)).transpose(1, 2)
test = [utterance(np.random.default_rng(100 + i), 5) for i in range(100)]

def error_rate():
    with torch.no_grad():
        errors = sum(edit_distance(greedy(run(features(a)[None])[0]), k) for a, k in test)
    return errors / sum(len(k) for _, k in test)

print(f"untrained: character error rate above 90%: {error_rate() > 0.9}")
optimizer, ctc, rng = torch.optim.Adam(model.parameters(), 3e-3), nn.CTCLoss(blank=BLANK), np.random.default_rng(0)
for step in range(800):
    audios, texts = zip(*(utterance(rng, int(rng.integers(3, 8))) for _ in range(32)))
    feats = [features(a) for a in audios]
    lengths = torch.tensor([len(f) for f in feats])
    log_probs = run(nn.utils.rnn.pad_sequence(feats, batch_first=True)).log_softmax(-1).transpose(0, 1)
    targets = torch.tensor([KEYS.index(c) for text in texts for c in text])
    loss = ctc(log_probs, targets, lengths, torch.tensor([len(t) for t in texts]))   # no alignment: only audio and text
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
audio, keys = test[0]
print(f"one test clip: {len(audio)} samples, {len(features(audio))} columns, {len(keys)} keys")
print(f"after 800 steps: character error rate below 2%: {error_rate() < 0.02}")
print("first test clip decoded correctly:", greedy(run(features(audio)[None])[0]) == keys)
```

```text
collapse rule: '44__411' -> '441' | '4_41_1_' -> '4411'
untrained: character error rate above 90%: True
one test clip: 5849 samples, 44 columns, 5 keys
after 800 steps: character error rate below 2%: True
first test clip decoded correctly: True
```

The collapse rule works as in the hand calculation: without a blank between the ones they merge, with the blank they stay two digits. One clip has 5,849 samples and 44 columns against only 5 keys, without telling the model where each key is. Before training the error is near total, and after 800 steps it fell below 2% despite noise and random lengths. This is what CTC does in real speech systems, but on spectrograms with eighty filters and millions of examples.

## Common mistakes

- **Forgetting the blank symbol.** Consecutive repeated characters cannot be represented.
- **Outputs shorter than the text.** CTC needs at least one column per character, more with repeats.
- **Measuring accuracy by exact sentence match.** Use WER or CER.
- **Training on clean speech only.** The model fails in noise and dialects.
- **Trusting the transcript in sensitive fields.** Medical and legal records need human review.

## Exercises

**1.** Apply the collapse rule to `_ 7 7 _ 7 _ 0 0`.

<details>
<summary>Solution</summary>

`770`.

</details>

**2.** The output is `1234` and the correct one `1334`. What is the CER?

<details>
<summary>Solution</summary>

One substitution in 4 characters: 25%.

</details>

**3.** Why do we not need each character's timing to train a CTC model?

<details>
<summary>Solution</summary>

Because the loss sums the probabilities of every possible alignment that gives the text, so the network learns the alignment itself.

</details>

## Summary

- Speech recognition: long audio and short text with no known alignment.
- CTC adds a blank symbol and sums every possible alignment in the loss.
- We measure with WER and CER.
- We measured: the error fell from about 100% to under 2% in 800 steps on a CPU.

## References

1. Graves et al. (2006), [Connectionist Temporal Classification](https://doi.org/10.1145/1143844.1143891)
2. Hannun (2017), [Sequence Modeling with CTC](https://distill.pub/2017/ctc/)
3. Radford et al. (2022), [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/13-audio/03-speech-recognition.md) · [Previous: Spectrograms](../13-audio/02-spectrograms.md) · [Next: Text to speech](../13-audio/04-text-to-speech.md)
<!-- /nav -->
