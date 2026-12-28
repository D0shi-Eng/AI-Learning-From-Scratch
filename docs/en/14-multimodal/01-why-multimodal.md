<!-- nav -->
[Contents](README.md) · [العربية](../../ar/14-multimodal/01-why-multimodal.md) · [Previous: Audio classification](../13-audio/05-audio-classification.md) · [Next: CLIP: linking images and text](../14-multimodal/02-clip.md)
<!-- /nav -->

# Why combine modalities?

## What you will learn

- What "multimodal" means: a model that combines images, text and audio.
- Why combining is stronger than each modality alone.
- The two ways to fuse: early (combine inputs) and late (combine decisions), and measuring both.

## The problem

Everything we built so far sees one kind of data: images in module 08, text in 09, audio in 13. But the world does not come that way: a post's image with its caption, a video with its sound, an X-ray with the doctor's notes. Sometimes each source alone is ambiguous, but combining them reveals the answer. Modern models such as GPT-4o, Gemini and Claude read images and text together.

## An everyday example

A friend sends you a blurry photo of an animal in the dark and writes: "I heard it bark". The photo alone could be a cat, a dog or a fox, and the words alone say only "an animal that barks". Together: most likely a dog. Neither source is enough, but each rules out possibilities the other does not.

## The idea in a picture

```mermaid
flowchart TB
    subgraph E["Early fusion"]
        I1["Image features"] --> C["Concatenate"]
        T1["Text features"] --> C
        C --> M1["One model"]
    end
    subgraph L["Late fusion"]
        I2["Image model → probabilities"] --> P["Multiply probabilities"]
        T2["Text model → probabilities"] --> P
    end
```

## Explanation

**Modalities.** Each kind of data is a "modality": image, text, audio, video, sensor data. Each modality has a tool that turns it into a vector of numbers: a CNN or vision transformer for images, a transformer for text, a spectrogram and network for audio. The multimodal problem is: how do we combine these vectors to make one decision?

**Early fusion.** We glue the image vector and the text vector into one long vector and train one model on it. Its advantage is that the model can learn interactions between modalities: "this shape in the image with this word in the text means such-and-such". Its drawback is that it always needs examples containing both modalities.

**Late fusion.** We train a model for each modality alone, each gives class probabilities, then we combine the decisions: multiply the probabilities (or add their logarithms). This is mathematically correct if the two modalities are independent given the class. Its advantages are simplicity, the ability to train each model on different data, and working even if one modality is missing.

**Modern models.** The strongest models today fuse deeply: they turn the image into "tokens" that enter the same transformer alongside text tokens, so every part of the image interacts with every word through attention in every layer. We see this in the vision-language models lesson. But the core idea is the same: each modality adds information the other does not carry.

## Work it out by hand

A noisy digit image: the model gives 7 with probability 0.4, 1 with 0.4, and 4 with 0.2. The text says "a large digit" (5 or more), so the text model gives each digit from 5 to 9 probability 0.2, and those under 5 nearly zero. Multiplying: $7: 0.4 \times 0.2 = 0.08$, $1: 0.4 \times 0 = 0$, $4: 0$. The decision is 7 with full confidence after normalising, while the image alone wavered between 7 and 1.

## Try it in code

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
rng = np.random.default_rng(0)
image = X / 16 + rng.normal(0, 0.7, X.shape)                     # a heavily noisy image

def hint(digit):
    odd, large = digit % 2, int(digit >= 5)                      # caption: odd/even, large/small, without the digit's name
    if rng.random() < 0.1:
        odd = 1 - odd                                           # and the caption itself is sometimes wrong
    if rng.random() < 0.1:
        large = 1 - large
    return [odd, large]

text = np.array([hint(d) for d in y], dtype=float)
train, test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0)
image_model = LogisticRegression(max_iter=3000).fit(image[train], y[train])
text_model = LogisticRegression(max_iter=3000).fit(text[train], y[train])
both = np.hstack([image, text * 3])
early_model = LogisticRegression(max_iter=3000).fit(both[train], y[train])

p_image, p_text = image_model.predict_proba(image[test]), text_model.predict_proba(text[test])
truth = y[test]
scores = {
    "image only": (p_image.argmax(1) == truth).mean(),
    "text only": (p_text.argmax(1) == truth).mean(),
    "early fusion": early_model.score(both[test], truth),
    "late fusion": ((np.log(p_image) + np.log(p_text)).argmax(1) == truth).mean(),   # multiply the probabilities
}
for name, score in scores.items():
    print(f"{name:13} accuracy {score:.2f}")
best_single = max(scores["image only"], scores["text only"])
print("each fusion beats the best single modality by 10+ points:", min(scores["early fusion"], scores["late fusion"]) > best_single + 0.10)
```

```text
image only    accuracy 0.50
text only     accuracy 0.33
early fusion  accuracy 0.65
late fusion   accuracy 0.69
each fusion beats the best single modality by 10+ points: True
```

The noisy image alone is right about half the time, and the caption alone only a third, because it does not name the digit, only two of its properties, and can be wrong. But both fusions beat the best single modality by more than ten points. Late fusion, despite its simplicity, slightly beat early fusion here, because the two modalities really are independent given the digit: exactly its assumption. In real data, where modalities interact, deep fusion usually wins.

## Common mistakes

- **Assuming an extra modality always helps.** A noisy or unrelated modality can hurt; measure.
- **Very different feature scales in early fusion.** One modality dominates the other.
- **Late fusion with strongly related modalities.** The same information is counted twice, inflating confidence wrongly.
- **Training that assumes both modalities are always present.** In use one may be missing.
- **Ignoring bias in image-text pairs.** Captions on the internet reflect their writers' biases.

## Exercises

**1.** An image model gives [0.5, 0.3, 0.2] for three classes, and a text model [0.2, 0.6, 0.2]. What is the late-fusion decision?

<details>
<summary>Solution</summary>

Multiplying: [0.10, 0.18, 0.04], so the second class.

</details>

**2.** When do you prefer late fusion to early fusion?

<details>
<summary>Solution</summary>

When each modality has separate training data, when one may be missing, or when you want a simple, interpretable system.

</details>

**3.** Why did we multiply the text vector by 3 before early fusion?

<details>
<summary>Solution</summary>

Because the image vector has 64 numbers and the text only two, so we raised the text's scale so its weight is not lost in the regularised model.

</details>

## Summary

- Multimodal = a model combining different kinds of data.
- Each modality rules out possibilities the other does not.
- Early fusion combines inputs, late fusion combines decisions.
- We measured: fusion beat the best single modality by more than ten points.

## References

1. Baltrušaitis, Ahuja & Morency (2017), [Multimodal Machine Learning: A Survey and Taxonomy](https://arxiv.org/abs/1705.09406)
2. Ngiam et al. (2011), [Multimodal Deep Learning](https://icml.cc/2011/papers/399_icmlpaper.pdf)
3. Alayrac et al. (2022), [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/14-multimodal/01-why-multimodal.md) · [Previous: Audio classification](../13-audio/05-audio-classification.md) · [Next: CLIP: linking images and text](../14-multimodal/02-clip.md)
<!-- /nav -->
