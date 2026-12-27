<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/08-vision-transformers.md) · [Previous: Image segmentation](../08-computer-vision/07-segmentation.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# Vision Transformers

## What you will learn

- How an image becomes a sequence of tokens: patches.
- Building a small Vision Transformer.
- When it beats a convolutional network and when it loses.

## The problem

Transformers changed language processing. Can they work on images? A transformer expects a sequence of tokens, and an image is a table. And any pixel in a transformer can look at any other pixel from the first layer, so it lacks the "neighbours" idea that makes convolutional networks efficient. Is that a weakness or a strength? The answer depends on how much data you have.

## An everyday example

A jigsaw puzzle cut into square pieces. Instead of looking at every dot, you look at each piece as a unit, and compare pieces with each other to understand the whole picture. ViT cuts the image into patches and treats each patch as a word in a sentence.

## The idea in a picture

```mermaid
flowchart LR
    I["8 × 8 image"] -->|"cut into 2 × 2 patches"| P["16 patches × 4 pixels"]
    P -->|"linear projection + position"| T["16 tokens + a CLS token"]
    T --> E["Transformer blocks"]
    E -->|"CLS → classifier"| O["10 digits"]
```

## Explanation

**From image to tokens.** We cut the image into equal square patches, flatten each patch into a vector, and pass it through a linear layer so it becomes a token of the transformer's width. We add positional encoding, because the transformer does not know the order of the patches. And we prepend a special learned token called CLS, which gathers information from the whole image through attention, and we classify from it.

**Inductive bias.** A convolutional network assumes in advance that neighbours matter and the same pattern can appear anywhere. These assumptions are true for images, so the network learns from little data. The transformer does not assume them, so it must learn them from data. With little data it loses. With huge data, hundreds of millions of images, it wins, because it is more flexible and can relate distant parts of the image from the first layer.

**Today.** ViT and its descendants are the basis of large vision models, and the image engine in the vision-language models we will see in module 14. The reason: the image becomes tokens like text, so the same transformer processes it.

## Work it out by hand

A 224 × 224 image with 16 × 16 patches: the number of patches is $(224/16)^2 = 14^2 = 196$ tokens, and each colour patch holds $16 \times 16 \times 3 = 768$ numbers. A digit image of 8 × 8 with 2 × 2 patches: $(8/2)^2 = 16$ tokens, each of 4 numbers, and with CLS the sequence is 17 tokens.

## Try it in code

```python
import torch
from torch import nn
from sklearn.datasets import load_digits

digits = load_digits()
X = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1) / 16
y = torch.tensor(digits.target)
order = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
train, test = order[:1400], order[1400:]

class ViT(nn.Module):
    def __init__(self, patch=2, width=32, depth=2, heads=4):
        super().__init__()
        self.patch = patch
        count = (8 // patch) ** 2
        self.embed = nn.Linear(patch * patch, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.randn(1, count + 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Linear(width, 10)
    def patches(self, x):
        p = self.patch
        return x.unfold(2, p, p).unfold(3, p, p).reshape(len(x), -1, p * p)
    def forward(self, x):
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), self.embed(self.patches(x))], dim=1) + self.position
        return self.head(self.blocks(tokens)[:, 0])           # classify from the CLS token

def cnn():
    return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64, 10))

def fit_and_test(model, examples, epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        shuffle = examples[torch.randperm(len(examples))]
        for i in range(0, len(shuffle), 64):
            batch = shuffle[i:i + 64]
            loss = nn.functional.cross_entropy(model(X[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return (model(X[test]).argmax(1) == y[test]).float().mean().item()

print("patches of one image:", tuple(ViT().patches(X[:1]).shape))
results = {}
for count, epochs in ((1400, 40), (200, 200)):
    for name, make in (("vit", ViT), ("cnn", cnn)):
        torch.manual_seed(0)
        model = make()
        results[name, count] = fit_and_test(model, train[:count], epochs)
        if count == 1400:
            print(f"{name}: {sum(p.numel() for p in model.parameters())} weights")
print("1400 examples: both above 93%:", min(results["vit", 1400], results["cnn", 1400]) > 0.93)
print("200 examples: cnn ahead of vit by more than 5 points:", results["cnn", 200] - results["vit", 200] > 0.05)
```

```text
patches of one image: (1, 16, 4)
vit: 18154 weights
cnn: 1898 weights
1400 examples: both above 93%: True
200 examples: cnn ahead of vit by more than 5 points: True
```

With all the data the two models are close: on our machine ViT 96.5% and the convolutional network 98.0%, although ViT has nine times as many weights. With only two hundred examples ViT fell to 81.9% while the convolutional network stayed at 92.7%. Inductive bias makes up for missing data. That is why real ViT models are trained on hundreds of millions of images, then transferred to small tasks as we saw in the transfer learning lesson.

## Common mistakes

- **Forgetting positional encoding.** The patch order becomes meaningless.
- **Patches that do not divide the image evenly.** A 30 × 30 image with 16-pixel patches does not work.
- **Training ViT from scratch on little data.** Start from a pretrained model.
- **Very small patches on large images.** The token count grows, and attention cost grows with its square.
- **The wrong order when cutting.** Check that each patch really holds neighbouring pixels.

## Exercises

**1.** How many tokens does a 384 × 384 image give with 16 × 16 patches?

<details>
<summary>Solution</summary>

$(384/16)^2 = 24^2 = 576$ tokens.

</details>

**2.** If you shrink the patch from 16 to 8 on the same image, how many times does attention cost grow?

<details>
<summary>Solution</summary>

The token count quadruples, and attention grows with the square of the token count: 16 times.

</details>

**3.** Why does ViT need more data than a convolutional network?

<details>
<summary>Solution</summary>

Because it does not assume that neighbours matter or that patterns repeat everywhere, so it learns these facts from data instead of having them built in.

</details>

## Summary

- ViT cuts the image into patches and treats them as tokens.
- A CLS token and positional encoding, then ordinary transformer blocks.
- Inductive bias makes convolutional networks better with little data.
- We measured: with 200 examples, the convolutional network 92.7% and ViT 81.9%.

## References

1. Dosovitskiy et al. (2020), [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
2. Touvron et al. (2020), [Training data-efficient image transformers and distillation through attention](https://arxiv.org/abs/2012.12877)
3. Liu et al. (2022), [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/08-vision-transformers.md) · [Previous: Image segmentation](../08-computer-vision/07-segmentation.md) · [Next: Define your model's goal](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
