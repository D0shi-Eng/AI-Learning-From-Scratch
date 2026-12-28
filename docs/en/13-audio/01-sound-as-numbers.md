<!-- nav -->
[Contents](README.md) · [العربية](../../ar/13-audio/01-sound-as-numbers.md) · [Previous: Generated content and detecting it](../12-generative-ai/07-generated-content-ethics.md) · [Next: Spectrograms](../13-audio/02-spectrograms.md)
<!-- /nav -->

# Sound is numbers

## What you will learn

- How sound, a vibration in the air, becomes a list of numbers.
- The sampling rate and the Nyquist limit, and why "aliasing" fools us.
- Quantisation and bit depth, and the Fourier transform that reveals the frequencies hidden in a signal.

## The problem

An image is a grid of pixels, text a sequence of tokens. And sound? A microphone turns changing air pressure into a continuously changing voltage, and a computer stores nothing continuous. We must measure the voltage many times a second and store each measurement as a number. How often do we measure? With what precision? The wrong answer loses or distorts the sound in ways that cannot be repaired afterwards.

## An everyday example

A film of a fast car: sometimes the wheels seem to turn slowly or backwards. The camera captures 24 frames a second, the wheel spins faster than that, so each frame catches the wheel in a position that suggests a motion that is not real. This is aliasing itself, and it happens to sound if we take fewer samples than we should.

## The idea in a picture

```mermaid
flowchart LR
    A["Air pressure: a continuous wave"] --> M["Microphone: voltage"]
    M --> S["Sampling: 16000 measurements a second"]
    S --> Q["Quantisation: each measurement 16 bits"]
    Q --> X["An array of numbers"]
    X --> F["Fourier: which frequencies are in it?"]
```

## Explanation

**Sampling.** We measure the signal every $1/f_s$ seconds, where $f_s$ is the sampling rate. CDs use 44,100 samples a second, phone calls 8,000, and speech models such as Whisper use 16,000. One second at 16,000 means an array of 16,000 numbers.

**The Nyquist limit.** The sampling theorem says: a signal can be fully recovered if the sampling rate is more than twice its highest frequency. Half the sampling rate, $f_s / 2$, is called the "Nyquist frequency". The human ear hears up to about 20,000 Hz, which is why 44,100 was chosen for music. Speech carries most of its information below 4,000 Hz, so 8,000 or 16,000 is enough.

**Aliasing.** What happens to a frequency above the Nyquist limit? It does not vanish; it appears disguised as a lower frequency. A 7,000 Hz tone at 8,000 samples a second gives exactly the same samples (with the sign flipped) as a 1,000 Hz tone. After sampling the two can never be told apart. This is why recorders put a filter that removes high frequencies before sampling.

**Quantisation.** Each measurement is stored with a limited number of bits. With 16 bits we have 65,536 levels. The difference between the true value and the nearest level is "quantisation noise", and the signal-to-noise ratio is about $6.02 b + 1.76$ decibels for $b$ bits: each extra bit improves it by about 6 dB.

**The Fourier transform.** Any signal can be written as a sum of sine waves of different frequencies. The Fourier transform takes the array and gives the "amount" of each frequency in it. The FFT algorithm computes it very quickly. Almost all audio processing is built on this, including the spectrograms in the next lesson.

## Work it out by hand

A 1,000 Hz tone at 8,000: sample $n$ is $\sin(2\pi \times 1000 \times n / 8000) = \sin(\pi n / 4)$. And a 7,000 Hz tone: $\sin(2\pi \times 7000 n / 8000) = \sin(7\pi n / 4) = \sin(2\pi n - \pi n / 4) = -\sin(\pi n / 4)$. The same samples with the sign flipped. Quantisation: 8 bits gives $6.02 \times 8 + 1.76 = 49.9$ dB, and 16 bits gives $98.1$.

## Try it in code

```python
import numpy as np

rate = 8000
n = np.arange(rate)                                           # one second of samples
low = np.sin(2 * np.pi * 1000 * n / rate)
high = np.sin(2 * np.pi * 7000 * n / rate)
print(f"one second at {rate} Hz = {len(n)} numbers; Nyquist frequency {rate // 2} Hz")
print("a 7000 Hz tone gives the same samples as a 1000 Hz tone, flipped:", np.allclose(high, -low, atol=1e-9))

def quantise(signal, bits):
    levels = 2 ** (bits - 1)
    return np.round(signal * (levels - 1)) / (levels - 1)

t = np.arange(48000) / 48000
sine = np.sin(2 * np.pi * 997 * t)
for bits in (4, 8, 16):
    noise = sine - quantise(sine, bits)
    snr = 10 * np.log10(np.mean(sine ** 2) / np.mean(noise ** 2))
    print(f"{bits:2} bits: {2 ** bits:6} levels, measured SNR within 1 dB of 6.02*b + 1.76 = {6.02 * bits + 1.76:5.1f} dB: {abs(snr - (6.02 * bits + 1.76)) < 1}")

chord_rate = 16000
t = np.arange(chord_rate) / chord_rate
chord = sum(np.sin(2 * np.pi * f * t) * amp for f, amp in ((262, 1.0), (330, 0.7), (392, 0.5)))   # C, E, G
chord = chord + np.random.default_rng(0).normal(0, 0.3, len(t))
spectrum = np.abs(np.fft.rfft(chord))
frequencies = np.fft.rfftfreq(len(chord), 1 / chord_rate)
top = frequencies[np.argsort(spectrum)[-3:]]
print("the three strongest frequencies in the noisy chord:", sorted(int(f) for f in top))
```

```text
one second at 8000 Hz = 8000 numbers; Nyquist frequency 4000 Hz
a 7000 Hz tone gives the same samples as a 1000 Hz tone, flipped: True
 4 bits:     16 levels, measured SNR within 1 dB of 6.02*b + 1.76 =  25.8 dB: True
 8 bits:    256 levels, measured SNR within 1 dB of 6.02*b + 1.76 =  49.9 dB: True
16 bits:  65536 levels, measured SNR within 1 dB of 6.02*b + 1.76 =  98.1 dB: True
the three strongest frequencies in the noisy chord: [262, 330, 392]
```

The results match the hand calculation: the 1,000 and 7,000 Hz tones cannot be told apart after sampling at 8,000. Quantisation follows the six-decibels-per-bit rule. And the Fourier transform found the chord's three notes exactly, despite strong noise we added: the noise is spread over all frequencies, while the notes are concentrated in only three, so they stand out clearly.

## Common mistakes

- **Mixing files with different sampling rates.** A model trained on 16,000 fails on 44,100 without resampling.
- **Lowering the sampling rate without a filter.** High frequencies come back distorted as low ones.
- **Forgetting that audio may be stereo.** Two channels mean a two-dimensional array.
- **Clipping the signal when normalising.** Values over the maximum are cut off and the sound distorts.
- **Thinking frequencies "exist" in each sample.** Frequency is a property of a group of samples over time, not of one sample.

## Exercises

**1.** A 3-second file at 16,000 samples a second, 16-bit, mono. How many numbers? How many bytes?

<details>
<summary>Solution</summary>

$3 \times 16000 = 48000$ numbers, and $48000 \times 2 = 96000$ bytes.

</details>

**2.** At 8,000, at which frequency does a 5,000 Hz tone appear?

<details>
<summary>Solution</summary>

$8000 - 5000 = 3000$ Hz.

</details>

**3.** About how many decibels do we gain going from 16 to 24 bits?

<details>
<summary>Solution</summary>

About $8 \times 6.02 = 48$ dB.

</details>

## Summary

- Digital audio = regular samples, each a number with a limited number of bits.
- The sampling rate must exceed twice the highest frequency, or aliasing appears.
- Each bit adds about 6 dB of signal purity.
- Fourier reveals frequencies, and we measured it on a chord in noise.

## References

1. Shannon (1949), [Communication in the Presence of Noise](https://doi.org/10.1109/JRPROC.1949.232969)
2. Cooley & Tukey (1965), [An Algorithm for the Machine Calculation of Complex Fourier Series](https://doi.org/10.1090/S0025-5718-1965-0178586-1)
3. Smith, [The Scientist and Engineer's Guide to Digital Signal Processing](https://www.dspguide.com/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/13-audio/01-sound-as-numbers.md) · [Previous: Generated content and detecting it](../12-generative-ai/07-generated-content-ethics.md) · [Next: Spectrograms](../13-audio/02-spectrograms.md)
<!-- /nav -->
