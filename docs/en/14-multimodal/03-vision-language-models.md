<!-- nav -->
[Contents](README.md) · [العربية](../../ar/14-multimodal/03-vision-language-models.md) · [Previous: CLIP: linking images and text](../14-multimodal/02-clip.md) · [Next: Build a tiny multimodal model](../14-multimodal/04-build-tiny-multimodal.md)
<!-- /nav -->

# Vision-language models

## What you will learn

- How a language model "sees" images: a vision encoder, a bridge and a language model.
- Why an image turns into hundreds of tokens, and what that costs.
- Training only the bridge between a frozen encoder and a frozen model, as in LLaVA's first stage.

## The problem

We have a strong language model that understands text, and a strong image encoder such as CLIP. Training a model that combines the two from scratch costs millions. The practical question: can we "connect" the image encoder to the existing language model, so it reads the image as it reads words, with little training? This is exactly what LLaVA and many open vision-language models did.

## An everyday example

An interpreter between two delegations: each speaks its own language fluently, and neither needs to learn the other's. Only the interpreter learns to turn one side's speech into the other's language. The bridge in vision-language models is this interpreter: it turns the image encoder's "language" into the language model's "language".

## The idea in a picture

```mermaid
flowchart TB
    I["Image 336×336"] --> V["Frozen vision encoder (CLIP ViT): 576 vectors"]
    V --> P["Bridge: one or two layers (trained)"]
    P --> T["576 visual \"tokens\""]
    Q["Question tokens"] --> L["Language model"]
    T --> L
    L --> A["The answer as text"]
```

## Explanation

**The image as tokens.** The vision transformer (module 08) cuts the image into patches and outputs a vector per patch. A 336×336 image with 14×14 patches gives $24 \times 24 = 576$ vectors. The bridge turns each vector into the language model's embedding size, so they become 576 "tokens" placed before the question tokens. The language model does not know they came from an image: it sees tokens and applies attention to them as usual.

**Two training stages.** In LLaVA: the first stage freezes both the encoder and the language model and trains only the bridge on image-caption pairs, so it learns to "translate" visual vectors into what the model understands. This is very cheap because the bridge is small. The second stage unfreezes the language model and tunes it on conversation examples about images (questions and answers), so it learns to follow instructions about the image.

**The cost.** 576 tokens per image means one image takes about as much of the context window as a page of text, and every token passes through every layer of the model. Newer models split large images into tiles, reaching thousands of tokens per image, or compress the tokens. This is why services price images by their tokens.

**Limits.** Vision-language models inherit both sides' problems: the language model's hallucination (describing things not in the image), and CLIP's weakness at counting, positions and small text inside the image. Training them well needs high-quality image-instruction data, which is harder to collect than text.

**Our experiment.** We cannot run LLaVA on a CPU in seconds, but we can try the core idea of the first stage in miniature: a frozen "vision encoder" (principal component analysis of digit images, never trained), a frozen "embedding table" of a language model with a thousand words, and a linear bridge, trained alone, to place a digit image near the embedding of its name.

## Work it out by hand

A 448×448 image with 14-pixel patches: $(448 / 14)^2 = 32^2 = 1024$ tokens. A model of width 4096 and a two-layer bridge with hidden width 4096 and encoder size 1024: $1024 \times 4096 + 4096 \times 4096 \approx 21$ million parameters, about 0.3% of a seven-billion model. Training only the bridge trains a tiny part of the total.

## Try it in code

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

for side, patch in ((224, 14), (336, 14), (448, 14)):
    tokens = (side // patch) ** 2
    print(f"image {side}x{side}, patches {patch}x{patch}: {tokens:4} visual tokens")

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X / 16, y, test_size=0.3, random_state=0)
vision = PCA(20, random_state=0).fit(X_train)                  # frozen vision encoder: never trained after this
words = np.random.default_rng(0).normal(0, 1, (1000, 64))     # a frozen embedding table of a 1000-word language model
words /= np.linalg.norm(words, axis=1, keepdims=True)
digit_word = np.arange(10) * 7 + 3                             # where each digit's name sits in the vocabulary

bridge = Ridge(alpha=1.0).fit(vision.transform(X_train), words[digit_word[y_train]])   # only the bridge trains
projected = bridge.predict(vision.transform(X_test))
projected /= np.linalg.norm(projected, axis=1, keepdims=True)
nearest = (projected @ words.T).argmax(1)                      # the nearest of the thousand words
trained = bridge.coef_.size + bridge.intercept_.size
frozen = vision.components_.size + words.size
print(f"bridge parameters trained: {trained:,}; frozen parameters: {frozen:,} ({trained / (trained + frozen):.1%} of the total trained)")
print("the nearest of 1000 words is the digit's name in over 85% of test images:", (nearest == digit_word[y_test]).mean() > 0.85)
print("nearest word is a digit name (not one of the other 990 words) in over 95%:", np.isin(nearest, digit_word).mean() > 0.95)
```

```text
image 224x224, patches 14x14:  256 visual tokens
image 336x336, patches 14x14:  576 visual tokens
image 448x448, patches 14x14: 1024 visual tokens
bridge parameters trained: 1,344; frozen parameters: 65,280 (2.0% of the total trained)
the nearest of 1000 words is the digit's name in over 85% of test images: True
nearest word is a digit name (not one of the other 990 words) in over 95%: True
```

A 336×336 image gives 576 tokens, and 448×448 gives 1024: the cost grows with the square of the resolution. In our experiment we trained only 1,344 parameters, about 2% of the total, with the rest frozen. Yet after the bridge, a digit image's vector became closest to that digit's name among a thousand words in over 85% of test images. This is the core of LLaVA's first stage: neither the encoder nor the language model learns anything new; the bridge learns to translate between them.

## Common mistakes

- **Very large images without calculation.** Thousands of tokens per image consume context and memory.
- **Trusting the model's description of an image without checking.** It can hallucinate things that are not there.
- **Asking the model about small text or exact counts.** Known weaknesses.
- **Sending private images to an external service without review.** Images carry a lot of personal information.
- **Training everything from the start.** Begin by training only the bridge; cheaper and more stable.

## Exercises

**1.** How many visual tokens for a 224×224 image with 16×16 patches?

<details>
<summary>Solution</summary>

$(224 / 16)^2 = 14^2 = 196$.

</details>

**2.** Why do we freeze the language model in the first stage?

<details>
<summary>Solution</summary>

So that its language abilities are not damaged by gradients from a bridge that has not learned yet, and because training only the bridge is cheap.

</details>

**3.** A context window of 8,000 tokens. How many 576-token images fit with a 200-token question?

<details>
<summary>Solution</summary>

$(8000 - 200) / 576 = 13.5$, so 13 images.

</details>

## Summary

- A vision-language model = vision encoder + bridge + language model.
- The image becomes hundreds of tokens, and the cost grows with the square of the resolution.
- The first stage trains only the bridge, the second tunes the model on instructions.
- We measured: a 1,344-parameter bridge connected a frozen encoder to frozen embeddings with over 85% accuracy.

## References

1. Liu et al. (2023), [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)
2. Liu et al. (2023), [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744)
3. Li et al. (2023), [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/14-multimodal/03-vision-language-models.md) · [Previous: CLIP: linking images and text](../14-multimodal/02-clip.md) · [Next: Build a tiny multimodal model](../14-multimodal/04-build-tiny-multimodal.md)
<!-- /nav -->
