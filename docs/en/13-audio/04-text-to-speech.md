<!-- nav -->
[Contents](README.md) · [العربية](../../ar/13-audio/04-text-to-speech.md) · [Previous: Speech recognition](../13-audio/03-speech-recognition.md) · [Next: Audio classification](../13-audio/05-audio-classification.md)
<!-- /nav -->

# Text to speech

## What you will learn

- How humans make speech sounds: the source and the filter.
- Generating synthetic vowels from scratch, and extracting their properties from the sound again.
- How modern text-to-speech systems work, and the risks of voice cloning.

## The problem

Text-to-speech is the reverse of recognition: short text must become thousands of samples a second, with a natural voice and fitting intonation. The difficulty is that sound carries two different kinds of information: "what is said" (the sound) and "who says it and how" (pitch and intonation). To understand how systems do this, we start from how humans do it.

## An everyday example

A flute: blowing makes a raw sound, and your fingers on the holes change the tube's shape and so the note. The throat is similar: the vocal folds vibrate and make a raw buzz (the source), and the mouth, tongue and lips shape that buzz (the filter). When you say "ah" then "ee" at the same pitch, the source did not change; the shape of your mouth did.

## The idea in a picture

```mermaid
flowchart LR
    S["Source: vocal-fold pulses f0"] --> F["Filter: mouth resonances F1 F2 F3"]
    F --> V["A vowel"]
    V --> L["LPC analysis: recover F1 F2 F3"]
```

## Explanation

**The source.** The vocal folds open and close at a frequency $f_0$ (about 120 Hz for men and 220 for women), making a train of pulses. This frequency is the "pitch" we hear, and changing it across the sentence makes intonation: a question rises at the end.

**The filter.** The mouth is a tube with resonance frequencies called "formants": $F_1$, $F_2$ and $F_3$. The position of the tongue and lips changes them. "ah" has a high $F_1$ (mouth open), "ee" a very high $F_2$ (tongue forward), and "oo" a low $F_1$ and $F_2$ (lips rounded). Peterson and Barney measured these values in 1952, and we use them here.

**Analysis.** "Linear prediction" (LPC) estimates the filter from the sound: it assumes each sample is a weighted sum of a few preceding samples, solves linear equations for the weights, and the roots of the resulting polynomial give the resonance frequencies. This is how we recover the formants and know which vowel was said, regardless of pitch.

**Modern systems.** No one makes speech from rules any more. Tacotron 2 turns text into a mel spectrogram with an encoder-decoder network, then a neural "vocoder" such as HiFi-GAN turns the spectrogram into samples. Newer models generate audio as discrete tokens with a transformer, as language models generate text, and can imitate a person's voice from a few seconds of it. But the old idea remains: the models internally separate "what is said" from "who says it".

**The risks.** Voice cloning is used in fraud: a call "from your son" asking for urgent money. Never clone anyone's voice without their explicit consent, and read the generated-content ethics lesson in module 12.

## Work it out by hand

Pulses at 120 Hz at a 16,000 rate: one pulse every $16000 / 120 = 133$ samples. One resonance at 730 Hz with an 80 Hz bandwidth: $r = e^{-\pi \times 80 / 16000} = 0.984$, and $\theta = 2\pi \times 730 / 16000 = 0.287$ radians. The filter is $y_n = x_n + 2r\cos\theta \, y_{n-1} - r^2 y_{n-2} = x_n + 1.89\, y_{n-1} - 0.969\, y_{n-2}$.

## Try it in code

```python
import numpy as np

RATE = 16000
VOWELS = {"ah": (730, 1090, 2440), "ee": (270, 2290, 3010), "oo": (300, 870, 2240)}   # Peterson and Barney 1952

def speak(formants, pitch=120, seconds=0.4, bandwidth=80):
    n = int(RATE * seconds)
    signal = np.zeros(n)
    signal[::RATE // pitch] = 1.0                              # source: vocal-fold pulses
    for f in formants:                                         # filter: one resonance per formant
        r, theta = np.exp(-np.pi * bandwidth / RATE), 2 * np.pi * f / RATE
        a1, a2 = 2 * r * np.cos(theta), -r * r
        out = np.zeros(n)
        for i in range(n):
            out[i] = signal[i] + a1 * (out[i - 1] if i > 0 else 0) + a2 * (out[i - 2] if i > 1 else 0)
        signal = out
    return signal / np.abs(signal).max()

def formants(sound, order=10):
    x = sound[2000:2000 + 2048] * np.hamming(2048)
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + order]
    R = np.array([[r[abs(i - j)] for j in range(order)] for i in range(order)])
    a = np.linalg.solve(R, r[1:order + 1])                     # linear-prediction weights
    roots = np.roots(np.concatenate([[1], -a]))
    found = sorted(np.angle(roots[roots.imag > 0]) * RATE / (2 * np.pi))
    return [f for f in found if 150 < f < 4000]

def recognise(sound):
    measured = np.array(formants(sound)[:3])
    return min(VOWELS, key=lambda v: np.abs(np.log(measured / np.array(VOWELS[v]))).sum())

for name, target in VOWELS.items():
    recovered = formants(speak(target))[:3]
    print(f"{name}: formants recovered within 40 Hz of {target}: {all(abs(a - b) < 40 for a, b in zip(recovered, target))}")

for pitch in (110, 220):
    print(f"pitch {pitch} Hz: recognised vowels", [recognise(speak(VOWELS[v], pitch=pitch)) for v in VOWELS])
print("pulse spacing at 120 Hz:", RATE // 120, "samples")
```

```text
ah: formants recovered within 40 Hz of (730, 1090, 2440): True
ee: formants recovered within 40 Hz of (270, 2290, 3010): True
oo: formants recovered within 40 Hz of (300, 870, 2240): True
pitch 110 Hz: recognised vowels ['ah', 'ee', 'oo']
pitch 220 Hz: recognised vowels ['ah', 'ee', 'oo']
pulse spacing at 120 Hz: 133 samples
```

We made three vowels from scratch: pulses and a filter of three resonances, then extracted the formants from the sound itself with linear prediction, and they came out very close to the values we used. More importantly: when we changed the pitch from a man's voice (110 Hz) to a woman's (220 Hz), we recognised all three vowels correctly in both cases. "What is said" is in the filter, "who says it" is in the source, and they can be separated.

## Common mistakes

- **Imitating a real person's voice without consent.** Real harm, possibly a crime.
- **A fixed pitch.** Speech sounds robotic; intonation carries meaning.
- **Judging synthesis by looking at the spectrogram only.** Listen, and use human rating (MOS).
- **A spectrogram with settings different from the vocoder's.** The output sound is distorted.
- **Assuming the model always reads unvocalised Arabic correctly.** The same word can be read in different ways.

## Exercises

**1.** How many samples between two pulses for a 200 Hz pitch at 16,000?

<details>
<summary>Solution</summary>

$16000 / 200 = 80$ samples.

</details>

**2.** Which formant distinguishes "ee" from "oo"?

<details>
<summary>Solution</summary>

$F_2$: about 2,290 Hz in "ee" against 870 in "oo".

</details>

**3.** What is the vocoder's job in a system such as Tacotron 2?

<details>
<summary>Solution</summary>

Turning the mel spectrogram into real audio samples.

</details>

## Summary

- Speech = source (pitch) + filter (formants).
- We made vowels and recovered their formants with linear prediction.
- We recognised the vowels at two different pitches: the sound is in the filter, not the source.
- Modern systems: text, then mel spectrogram, then a neural vocoder, or audio tokens with a transformer.

## References

1. Peterson & Barney (1952), [Control Methods Used in a Study of the Vowels](https://doi.org/10.1121/1.1906875)
2. Makhoul (1975), [Linear Prediction: A Tutorial Review](https://doi.org/10.1109/PROC.1975.9792)
3. Shen et al. (2017), [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions](https://arxiv.org/abs/1712.05884)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/13-audio/04-text-to-speech.md) · [Previous: Speech recognition](../13-audio/03-speech-recognition.md) · [Next: Audio classification](../13-audio/05-audio-classification.md)
<!-- /nav -->
