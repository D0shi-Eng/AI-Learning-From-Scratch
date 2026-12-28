<!-- nav -->
[Contents](README.md) · [العربية](../../ar/14-multimodal/02-clip.md) · [Previous: Why combine modalities?](../14-multimodal/01-why-multimodal.md) · [Next: Vision-language models](../14-multimodal/03-vision-language-models.md)
<!-- /nav -->

# CLIP: linking images and text

## What you will learn

- How CLIP learns to put images and texts into one space.
- The contrastive loss: pull correct pairs together and push wrong ones apart.
- Training a tiny CLIP, and zero-shot classification with queries it never saw as such.

## The problem

Ordinary classifiers learn a fixed list of classes: train a model on a thousand classes and it does not know class one thousand and one. Every new class needs new labelled examples. But the internet is full of images with texts describing them: hundreds of millions of free pairs. Can we learn from them directly, and ask the model about anything in words?

## An everyday example

A matching game: on the table are ten pictures and ten description cards, and you must connect each picture to its description. No one tells you "this is the cat class". You learn by comparison: this description fits this picture better than the others. After thousands of rounds, you can read any new description and pick the right picture.

## The idea in a picture

```mermaid
flowchart LR
    I["A batch of images"] --> EI["Image encoder"] --> VI["Image vectors"]
    T["Their texts"] --> ET["Text encoder"] --> VT["Text vectors"]
    VI --> S["N × N similarity matrix: the diagonal is correct"]
    VT --> S
```

## Explanation

**Two encoders, one space.** CLIP has two networks: an image encoder (a vision transformer or ResNet) and a text encoder (a transformer). Each outputs a vector of the same length, which we normalise to length one. The goal: the vector of a dog image should be close to the vector of the text "a photo of a dog", and far from the vector of "a photo of a car". Closeness is measured by the dot product, the cosine of the angle.

**The contrastive loss.** We take a batch of $N$ image-text pairs and compute the $N \times N$ similarity matrix between every image and every text. The diagonal holds the correct pairs, the rest are wrong. Then we apply softmax over each row (for each image: which text is its own?) and each column (for each text: which image is its own?), and the loss is cross-entropy with the diagonal. Every correct pair is pulled together, every wrong pair in the batch pushed apart. The original CLIP trained on 400 million pairs with batches of 32,768.

**Zero-shot classification.** After training, to classify an image among classes we did not fix in advance, we write a text for each class ("a photo of a dog", "a photo of a cat"...), encode them, and pick the text closest to the image vector. No extra training, no labelled examples. CLIP matched the accuracy of a ResNet-50 trained specifically on ImageNet this way, without seeing a single ImageNet training image with its labels.

**Uses.** Searching images by words, steering image generation models (module 12), and the image encoder in vision-language models (the next lesson). Its weaknesses are known: weak at counting and relative positions ("the cat left of the dog"), and it inherits the biases of the texts it trained on.

## Work it out by hand

A batch of two images and two texts. Similarities after multiplying by a temperature scale of 10: image 1 with text 1: $10 \times 0.9 = 9$, with text 2: $10 \times 0.1 = 1$. Softmax over the row: $e^9 / (e^9 + e^1) = 0.9997$, so the loss is $-\log 0.9997 = 0.0003$. If the similarities were 0.5 and 0.4: $e^5 / (e^5 + e^4) = 0.73$, and the loss $0.31$, so the gradient pushes to widen the gap.

## Try it in code

```python
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

NAMES = "zero one two three four five six seven eight nine".split()
VOCAB = NAMES + ["odd", "even", "large", "small"]
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split((X / 16).astype(np.float32), y, test_size=0.3, random_state=0)

def caption(digit, rng):
    words = [NAMES[digit], "odd" if digit % 2 else "even", "large" if digit >= 5 else "small"]
    rng.shuffle(words)                                         # "seven odd large" in random order
    return words

def encode_words(words):
    vector = torch.zeros(len(VOCAB))
    for w in words:
        vector[VOCAB.index(w)] = 1
    return vector

torch.manual_seed(0)
image_encoder = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32))
text_encoder = nn.Sequential(nn.Linear(len(VOCAB), 64), nn.ReLU(), nn.Linear(64, 32))
for p in [*image_encoder.parameters(), *text_encoder.parameters()]:
    nn.init.normal_(p, 0, 0.1) if p.dim() > 1 else nn.init.zeros_(p)
optimizer = torch.optim.Adam([*image_encoder.parameters(), *text_encoder.parameters()], 3e-3)
embed_images = lambda x: nn.functional.normalize(image_encoder(x), dim=1)
embed_texts = lambda t: nn.functional.normalize(text_encoder(t), dim=1)
rng, images = np.random.default_rng(0), torch.tensor(X_train)
for step in range(1500):
    batch = rng.choice(len(X_train), 128, replace=False)
    texts = torch.stack([encode_words(caption(y_train[j], rng)) for j in batch])
    logits = 10 * embed_images(images[batch]) @ embed_texts(texts).T          # a 128 × 128 similarity matrix
    same = torch.tensor(y_train[batch][:, None] == y_train[batch][None]).float()
    target = same / same.sum(1, keepdim=True)                  # any text of the same digit is correct too
    loss = -((target * logits.log_softmax(1)).sum(1).mean() + (target * logits.log_softmax(0)).sum(0).mean()) / 2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    test_vectors = embed_images(torch.tensor(X_test))
    prompts = embed_texts(torch.stack([encode_words([name]) for name in NAMES]))   # the name alone: never seen like this in training
    zero_shot = ((test_vectors @ prompts.T).argmax(1).numpy() == y_test).mean()
    print(f"zero-shot classification with the bare digit name, accuracy over 90%: {zero_shot > 0.9}")
    checks = {"odd": lambda d: d % 2 == 1, "even": lambda d: d % 2 == 0, "large": lambda d: d >= 5, "small": lambda d: d < 5}
    for query in (["odd"], ["large"], ["odd", "large"], ["even", "small"]):
        score = (test_vectors @ embed_texts(encode_words(query)[None]).T)[:, 0]
        top = y_test[score.argsort(descending=True)[:50].numpy()]
        precision = np.mean([all(checks[w](d) for w in query) for d in top])
        print(f"search {' + '.join(query):12}: share of the top 50 images that match, 90% or more: {precision >= 0.9}")
```

```text
zero-shot classification with the bare digit name, accuracy over 90%: True
search odd         : share of the top 50 images that match, 90% or more: True
search large       : share of the top 50 images that match, 90% or more: True
search odd + large : share of the top 50 images that match, 90% or more: True
search even + small: share of the top 50 images that match, 90% or more: False
```

The model always trained on three-word captions. Yet when we asked with a single word, the digit name alone, it classified test images with over 90% accuracy without any classifier. And when we searched for "odd", "large" or "odd large", at least 90% of the top 50 images matched the request. We never taught it an "odd large" class; it learned each word's meaning from comparing pairs, so it could combine them. But "even small" failed: on our machine images of 2 came mixed with many images of 8, which is even but large. Combining two words is not guaranteed; the model may follow one word and neglect the other. This is a known weakness of real CLIP too, which is why we measure each kind of query rather than assume.

## Common mistakes

- **Batches that are too small.** The wrong pairs in the batch are what teaches the model, and few are not enough.
- **Forgetting to normalise the vectors.** Length becomes part of the similarity, and training wobbles.
- **Poor wording of classes in zero-shot classification.** "A photo of a..." works better than the name alone in real CLIP, because it resembles the training texts.
- **Trusting CLIP on counting and positions.** Known weaknesses.
- **Treating CLIP similarity as "understanding".** It is a statistical association learned from internet pairs.

## Exercises

**1.** A batch of 4 pairs. How many wrong pairs are in the similarity matrix?

<details>
<summary>Solution</summary>

$16 - 4 = 12$.

</details>

**2.** How do you use CLIP to classify an image between "apple" and "orange" without training?

<details>
<summary>Solution</summary>

Encode the texts "a photo of an apple" and "a photo of an orange" and the image, and pick the text with the higher similarity to the image.

</details>

**3.** Why did we adjust the target to count texts of the same digit as correct?

<details>
<summary>Solution</summary>

Because the batch has many images of the same digit, and treating their texts as "wrong" pushes the model to separate what should be close.

</details>

## Summary

- CLIP puts images and texts into one space with two encoders.
- The contrastive loss pulls correct pairs together and pushes wrong ones apart in each batch.
- Zero-shot classification: pick the text closest to the image.
- We measured: classification with the bare digit name above 90%; the "odd large" search worked and "even small" failed: combination is not guaranteed.

## References

1. Radford et al. (2021), [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
2. Oord, Li & Vinyals (2018), [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)
3. Zhai et al. (2023), [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/14-multimodal/02-clip.md) · [Previous: Why combine modalities?](../14-multimodal/01-why-multimodal.md) · [Next: Vision-language models](../14-multimodal/03-vision-language-models.md)
<!-- /nav -->
