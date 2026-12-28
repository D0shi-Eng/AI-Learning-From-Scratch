<!-- nav -->
[Contents](README.md) · [العربية](../../ar/13-audio/02-spectrograms.md) · [Previous: Sound is numbers](../13-audio/01-sound-as-numbers.md) · [Next: Speech recognition](../13-audio/03-speech-recognition.md)
<!-- /nav -->

# Spectrograms

## What you will learn

- The spectrogram: how frequencies change over time.
- The trade-off between time and frequency precision when choosing the window length.
- The mel scale that imitates the ear, and why every speech model uses it.

## The problem

A Fourier transform over a whole clip tells us which frequencies it contains, but not when each appeared. In speech, that is everything: two words with the same sounds in a different order differ only in timing, with the same frequencies. We need a representation that combines time and frequency. This representation, the spectrogram, is what almost every modern audio model consumes.

## An everyday example

Sheet music: the horizontal axis is time, the vertical one pitch. Read it and you know which note is played and when. A spectrogram is sheet music that the computer writes from the sound itself, with the strength of every frequency at every moment.

## The idea in a picture

```mermaid
flowchart LR
    X["Signal"] --> W["Overlapping windows: 25 ms every 10 ms"]
    W --> F["Fourier per window"]
    F --> S["Table: time × frequency"]
    S --> M["Mel filters + log"]
    M --> N["Model input"]
```

## Explanation

**Windows.** We cut the signal into short overlapping pieces, for example 25 milliseconds starting every 10 milliseconds, and multiply each piece by a "window" that falls toward zero at the edges (such as the Hann window) so that no false frequency appears from the abrupt cut. Then we compute Fourier for each piece. The result is a table: each column a moment, each row a frequency, each cell a strength.

**The trade-off.** A window of $N$ samples at rate $f_s$ separates frequencies with precision $f_s / N$ Hz. A long window separates two close frequencies well, but blends what happened at different moments inside it. A short window pinpoints the moment, but blends close frequencies. You cannot have both, a mathematical principle similar to the uncertainty principle. For speech, 25 milliseconds is a good compromise.

**The mel scale.** The ear does not hear frequencies equally: the difference between 100 and 200 Hz is very clear, while 8,000 and 8,100 are barely distinguishable. The mel scale $m = 2595 \log_{10}(1 + f / 700)$ imitates this: roughly linear below 1,000 Hz and logarithmic above. We group frequencies into 40 to 128 triangular "filters" spread evenly on the mel scale, then take the logarithm because the ear hears loudness logarithmically too. The result is the "log-mel spectrogram": Whisper uses 80 such filters.

**An image for the model.** A spectrogram is a two-dimensional table, that is, an image. This is why convolutional networks and transformers work on it as they do on images, and we see how in the recognition and classification lessons.

## Work it out by hand

At 16,000 with a 256-sample window (16 ms), the frequency precision is $16000 / 256 = 62.5$ Hz: tones of 1,000 and 1,020 fall into nearly the same bin. With a 4,096-sample window (256 ms), the precision is $3.9$ Hz: they separate clearly, but one window covers a quarter of a second. And on the mel scale: 1,000 Hz corresponds to about $2595 \log_{10}(1 + 1000/700) = 1000$ mels, while 8,000 Hz corresponds to only $2840$ mels.

## Try it in code

```python
import numpy as np

rate = 16000

def spectrogram(signal, window, hop):
    frames = np.lib.stride_tricks.sliding_window_view(signal, window)[::hop] * np.hanning(window)
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2          # a row per moment, a column per frequency

def peaks(power_row, window, low=900, high=1100):
    frequencies = np.fft.rfftfreq(window, 1 / rate)
    band = (frequencies > low) & (frequencies < high)
    row, f = power_row[band], frequencies[band]
    local = (row[1:-1] > row[:-2]) & (row[1:-1] > row[2:]) & (row[1:-1] > row.max() * 0.3)
    return len(f[1:-1][local])

t = np.arange(rate) / rate
two_tones = np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 1020 * t)
for window in (256, 4096):
    power = spectrogram(two_tones, window, window // 2).mean(0)
    print(f"window {window:4} samples ({1000 * window / rate:5.1f} ms): precision {rate / window:5.1f} Hz, peaks found between 900 and 1100 Hz: {peaks(power, window)}")

click = np.zeros(rate)
click[8000] = 1.0                                              # a click exactly mid-second
for window in (256, 4096):
    hop = 64
    energy = spectrogram(click, window, hop).sum(1)
    active = np.nonzero(energy > energy.max() * 0.1)[0]
    spread_ms = 1000 * (active[-1] - active[0]) * hop / rate
    print(f"window {window:4}: the click seems to last about {spread_ms:4.0f} ms")

mel = lambda f: 2595 * np.log10(1 + f / 700)
print("mels for 100, 200, 1000, 8000, 8100 Hz:", [round(float(mel(f))) for f in (100, 200, 1000, 8000, 8100)])

chirp = np.sin(2 * np.pi * (200 * t + 1900 * t ** 2))         # a tone rising from 200 to 4000 Hz
power = spectrogram(chirp, 400, 160)
tracked = np.fft.rfftfreq(400, 1 / rate)[power.argmax(1)]
expected = 200 + 3800 * (np.arange(len(tracked)) * 160 + 200) / rate
print(f"rising tone tracked over {len(tracked)} moments (10 ms apart), every estimate within 60 Hz:", bool(np.all(np.abs(tracked - expected) < 60)))
```

```text
window  256 samples ( 16.0 ms): precision  62.5 Hz, peaks found between 900 and 1100 Hz: 1
window 4096 samples (256.0 ms): precision   3.9 Hz, peaks found between 900 and 1100 Hz: 2
window  256: the click seems to last about    8 ms
window 4096: the click seems to last about  152 ms
mels for 100, 200, 1000, 8000, 8100 Hz: [150, 283, 1000, 2840, 2853]
rising tone tracked over 98 moments (10 ms apart), every estimate within 60 Hz: True
```

The short window saw one peak where there are two tones, and the long one separated them. The opposite happened with the click: the short window placed it within about 8 milliseconds, and the long one spread it over about 150 milliseconds. The mel scale makes the gap between 100 and 200 Hz much bigger than between 8,000 and 8,100. Finally, the spectrogram tracked the rising tone moment by moment: something Fourier over the whole clip cannot do.

## Common mistakes

- **Windows without tapering at the edges.** The abrupt cut adds frequencies that are not there.
- **Forgetting the logarithm.** Strength spans millions of times, and the model sees only loud sounds.
- **Different spectrogram settings between training and use.** A different window length or filter count breaks the model.
- **A long window for speech.** Short sounds such as "t" and "k" disappear.
- **Comparing spectrograms at different sampling rates.** Frequencies fall into different bins.

## Exercises

**1.** At 16,000, how many samples are in a 25 ms window? What is the frequency precision?

<details>
<summary>Solution</summary>

$0.025 \times 16000 = 400$ samples, and the precision is $16000 / 400 = 40$ Hz.

</details>

**2.** A 30-second clip with a window every 10 ms. How many columns does the spectrogram have?

<details>
<summary>Solution</summary>

About 3,000 columns, which is what Whisper takes in for each 30 seconds.

</details>

**3.** Why use the mel scale instead of linear frequencies?

<details>
<summary>Solution</summary>

Because it gives more precision to low frequencies where speech information is and the ear is sensitive, and uses fewer numbers for high frequencies.

</details>

## Summary

- A spectrogram = Fourier over successive windows, combining time and frequency.
- A long window improves frequency precision and worsens time precision, and vice versa; we measured both.
- The mel scale and the logarithm imitate the ear.
- The spectrogram is an image, so image networks work on it.

## References

1. Stevens, Volkmann & Newman (1937), [A Scale for the Measurement of the Psychological Magnitude Pitch](https://doi.org/10.1121/1.1915893)
2. Davis & Mermelstein (1980), [Comparison of Parametric Representations for Monosyllabic Word Recognition](https://doi.org/10.1109/TASSP.1980.1163420)
3. Park et al. (2019), [SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition](https://arxiv.org/abs/1904.08779)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/13-audio/02-spectrograms.md) · [Previous: Sound is numbers](../13-audio/01-sound-as-numbers.md) · [Next: Speech recognition](../13-audio/03-speech-recognition.md)
<!-- /nav -->
