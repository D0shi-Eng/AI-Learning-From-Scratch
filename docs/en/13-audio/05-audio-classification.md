<!-- nav -->
[Contents](README.md) · [العربية](../../ar/13-audio/05-audio-classification.md) · [Previous: Text to speech](../13-audio/04-text-to-speech.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# Audio classification

## What you will learn

- Classifying sounds: from an alarm siren to a bird species.
- Two approaches: hand-made features with a simple model, or a convolutional network on the spectrogram.
- Why a classifier fails in noise, and how noise augmentation fixes it.

## The problem

Many audio applications are not speech: detecting breaking glass in a security system, spotting a cough in a health app, classifying bird species, recognising an engine fault from its sound. The goal is to turn an audio clip into a class. The real difficulty is not the quiet lab but the real world: street noise, wind and cheap microphones.

## An everyday example

A doctor who trained to listen to hearts only in a quiet room, then works in a noisy emergency department: they miss what they used to hear easily. Had they trained to listen in varied conditions, they would have learned to pick out the heart's sound whatever surrounds it. This is exactly what we will measure.

## The idea in a picture

```mermaid
flowchart LR
    A["A one-second clip"] --> M["Log-mel: 30 × 32"]
    M --> S["Mean and spread per filter → logistic regression"]
    M --> C["A CNN on the spectrogram as an image"]
    S --> Y["Class"]
    C --> Y
```

## Explanation

**Features.** The classic approach: compute the mel spectrogram, summarise it with a few numbers, such as each filter's mean and spread over time, and give them to a simple model. Fast, and works well when the classes differ in their overall spectral "colour".

**Convolutional networks.** The spectrogram is an image, so we pass it to a CNN as in module 08. The network learns local patterns in time and frequency: a horizontal line for a steady tone, a sloped line for a rising one, a wide patch for noise. On large datasets such as AudioSet (over two million YouTube clips in 527 classes), networks and transformers clearly beat hand-made features.

**Distribution shift.** The model learns only from the data it saw. If every training example is clean, it never saw what noise looks like on a spectrogram, and may read any noise as the "hiss" class, for example. This is the "distribution shift" problem we saw in module 18, and audio is among the fields most exposed to it.

**Data augmentation.** The simplest and strongest fix: add noise at random levels to training examples, so the model learns the classes "under" the noise. Other methods: slightly changing speed and pitch, mixing two clips, and "SpecAugment", which hides random bands of time and frequency in the spectrogram. We measure noise strength by the signal-to-noise ratio (SNR) in decibels: 0 dB means the noise is as strong as the sound itself.

## Work it out by hand

SNR in decibels $= 20 \log_{10}(\sigma_s / \sigma_n)$. A signal with deviation 1 and noise with deviation 0.316: $20 \log_{10}(3.16) = 10$ dB. Noise with deviation 1: zero dB. Noise with deviation 3.16: $-10$ dB, and the noise is ten times stronger than the signal in power. To make noise at a given SNR: $\sigma_n = \sigma_s / 10^{\text{SNR}/20}$.

## Try it in code

```python
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression

RATE, CLASSES = 8000, ("whistle", "buzz", "hiss", "siren")

def sound(kind, rng):
    t, f = np.arange(RATE) / RATE, rng.uniform(300, 1500)
    if kind == 0:
        x = np.sin(2 * np.pi * f * t)                                       # whistle: a steady tone
    elif kind == 1:
        x = np.sign(np.sin(2 * np.pi * rng.uniform(80, 250) * t))           # buzz: a low square wave
    elif kind == 2:
        x = rng.normal(0, 1, RATE)                                          # hiss: noise
    else:
        rate = rng.uniform(0.5, 3)
        x = np.sin(2 * np.pi * (f * t + 300 / (2 * np.pi * rate) * np.sin(2 * np.pi * rate * t)))   # a wailing siren
    return x / x.std() * rng.uniform(0.2, 1)

def mel_filters(n_fft=512, n_mels=32):
    mel, inverse = lambda f: 2595 * np.log10(1 + f / 700), lambda m: 700 * (10 ** (m / 2595) - 1)
    bins = np.floor((n_fft + 1) * inverse(np.linspace(0, mel(RATE / 2), n_mels + 2)) / RATE).astype(int)
    bank = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        a, b, c = bins[i:i + 3]
        bank[i, a:b] = (np.arange(a, b) - a) / max(b - a, 1)
        bank[i, b:c] = (c - np.arange(b, c)) / max(c - b, 1)
    return bank

BANK = mel_filters()
def log_mel(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::256] * np.hanning(512)
    return np.log(np.abs(np.fft.rfft(frames, axis=1)) ** 2 @ BANK.T + 1e-6).astype(np.float32)

def dataset(n, seed, snr=None):
    rng = np.random.default_rng(seed)
    labels, clips = rng.integers(0, 4, n), []
    for kind in labels:
        x = sound(kind, rng)
        level = snr if snr is not None else rng.uniform(-5, 15)              # no fixed value: random noise (augmentation)
        clips.append(log_mel(x + rng.normal(0, x.std() / 10 ** (level / 20), RATE)))
    return np.stack(clips), labels

summary = lambda X: np.concatenate([X.mean(1), X.std(1)], 1)
def train_both(X, y):
    logistic = LogisticRegression(max_iter=3000).fit(summary(X), y)
    torch.manual_seed(0)
    cnn = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 4))
    optimizer = torch.optim.Adam(cnn.parameters(), 3e-3)
    images, targets = torch.tensor((X - X.mean()) / X.std())[:, None], torch.tensor(y)
    for epoch in range(15):
        for batch in torch.randperm(len(y)).split(64):
            loss = nn.functional.cross_entropy(cnn(images[batch]), targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    def accuracy(Xs, ys):
        with torch.no_grad():
            cnn_pred = cnn(torch.tensor((Xs - X.mean()) / X.std())[:, None]).argmax(1).numpy()
        return (logistic.predict(summary(Xs)) == ys).mean(), (cnn_pred == ys).mean()
    return accuracy

clean_X, clean_y = dataset(800, 0, snr=10)
print("spectrogram per clip (moments x mel filters):", clean_X.shape[1:])
tests = {snr: dataset(400, 51 + snr, snr) for snr in (10, 0, -10)}
for name, accuracy in (("trained at 10 dB only", train_both(clean_X, clean_y)), ("trained with random noise", train_both(*dataset(800, 7)))):
    for snr, (Xs, ys) in tests.items():
        logistic, cnn = accuracy(Xs, ys)
        print(f"{name:26} test at {snr:3} dB: logistic over 90%: {logistic > 0.9!s:5}  CNN over 90%: {cnn > 0.9!s:5}  both under 60%: {max(logistic, cnn) < 0.6}")
```

```text
spectrogram per clip (moments x mel filters): (30, 32)
trained at 10 dB only      test at  10 dB: logistic over 90%: True   CNN over 90%: True   both under 60%: False
trained at 10 dB only      test at   0 dB: logistic over 90%: False  CNN over 90%: False  both under 60%: True
trained at 10 dB only      test at -10 dB: logistic over 90%: False  CNN over 90%: False  both under 60%: True
trained with random noise  test at  10 dB: logistic over 90%: True   CNN over 90%: True   both under 60%: False
trained with random noise  test at   0 dB: logistic over 90%: True   CNN over 90%: True   both under 60%: False
trained with random noise  test at -10 dB: logistic over 90%: False  CNN over 90%: False  both under 60%: True
```

The four classes are easy in light noise: both models exceed 90%. But both models trained at 10 dB only collapse at zero dB to under 60%, where random guessing gives 25%, although the sounds themselves did not change. After training with random noise between $-5$ and 15 dB, both exceed 90% at zero dB. At $-10$ dB, outside the noise range they trained on, they fail again: augmentation covers only what the model saw, so choose its range according to the expected real conditions.

## Common mistakes

- **Training on clean recordings only.** Collapse in real conditions, as we measured.
- **Splitting clips from the same recording between training and test.** The model recognises the recording, not the class.
- **Normalising the test set with its own statistics.** Use the training statistics.
- **Clips of different lengths with no handling.** Crop, pad or pool over time.
- **Relying on overall accuracy with unbalanced classes.** Alarm sounds are rare; measure recall per class.

## Exercises

**1.** A signal with deviation 2. What noise deviation gives an SNR of 20 dB?

<details>
<summary>Solution</summary>

$2 / 10^{20/20} = 2 / 10 = 0.2$.

</details>

**2.** Why did the classifier trained at 10 dB collapse at zero dB?

<details>
<summary>Solution</summary>

Because the stronger noise changed the spectrogram into something it never saw in training, so the distribution shifted.

</details>

**3.** Name two audio augmentation methods other than adding noise.

<details>
<summary>Solution</summary>

Slightly changing speed or pitch, and SpecAugment, which hides bands of time and frequency.

</details>

## Summary

- Audio classification: a mel spectrogram, then features and a simple model, or a CNN.
- Models collapse when the noise differs from what they trained on.
- Noise augmentation fixed the collapse at zero dB in our measurement.
- Augmentation covers only the range the training included.

## References

1. Hershey et al. (2016), [CNN Architectures for Large-Scale Audio Classification](https://arxiv.org/abs/1609.09430)
2. Gemmeke et al. (2017), [Audio Set: An ontology and human-labeled dataset for audio events](https://research.google/pubs/audio-set-an-ontology-and-human-labeled-dataset-for-audio-events/)
3. Piczak (2015), [ESC: Dataset for Environmental Sound Classification](https://doi.org/10.1145/2733373.2806390)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/13-audio/05-audio-classification.md) · [Previous: Text to speech](../13-audio/04-text-to-speech.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
