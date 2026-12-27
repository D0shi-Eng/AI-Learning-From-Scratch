<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/03-cnn.md) · [Previous: Convolutions and filters](../08-computer-vision/02-convolutions.md) · [Next: From LeNet to ResNet](../08-computer-vision/04-famous-architectures.md)
<!-- /nav -->

# Convolutional networks

## What you will learn

- Building a convolutional network: convolution, then ReLU, then pooling, then a classification layer.
- Comparing it with an ordinary network in weight count and accuracy.
- Why it tolerates shifts better.

## The problem

We saw that a filter detects a simple pattern such as an edge. But the digit 7 is not one edge: it is a horizontal line at the top meeting a slanted one. We need layers: the first detects edges, the second combines edges into corners and strokes, and the last decides which digit this is. And the network learns all of it from examples.

## An everyday example

A detective gathering evidence: first scattered footprints, then linking them into a path, then concluding from the path where the person went. Each stage builds on the one before, and each looks at a wider picture.

## The idea in a picture

```mermaid
flowchart LR
    I["1 × 8 × 8"] -->|"conv 3×3, 8 filters"| A["8 × 8 × 8"]
    A -->|"pool 2×2"| B["8 × 4 × 4"]
    B -->|"conv 3×3, 16"| C["16 × 4 × 4"]
    C -->|"pool 2×2"| D["16 × 2 × 2"]
    D -->|"flatten and linear"| O["10 digits"]
```

## Explanation

**The layers.** A convolution layer holds several filters, and each filter outputs a channel. ReLU then removes negative values. Then max pooling takes the largest value in each 2 × 2 square, halving the size and keeping the strongest response. We repeat this twice or more, then flatten the result and pass it through a linear layer that gives a score per class.

**Receptive field.** A neuron in the first layer sees 3 × 3 pixels. After pooling and the second layer, one neuron sees a wider area of the original image. The deeper we go, the larger the parts neurons see, and the more complex the patterns they detect. This mirrors what scientists found in the visual cortex.

**The comparison.** We train on 1400 digit images and test on 397 the network never saw: an ordinary network with a hidden layer of 64 neurons, and a small convolutional network. Then we test both on the same test images shifted one pixel to the right, a test neither trained for.

## Work it out by hand

The convolutional network's weights: first layer $8 \times 1 \times 3 \times 3 + 8 = 80$, second $16 \times 8 \times 3 \times 3 + 16 = 1168$, classifier $16 \times 2 \times 2 \times 10 + 10 = 650$. Total 1898. The ordinary network: $64 \times 64 + 64 = 4160$, then $64 \times 10 + 10 = 650$, total 4810. Max pooling on the square $[1, 5; 3, 2]$ gives 5.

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

def fit(model, epochs=30):
    torch.manual_seed(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        shuffle = torch.randperm(len(train))
        for i in range(0, len(train), 64):
            batch = train[shuffle[i:i + 64]]
            loss = nn.functional.cross_entropy(model(X[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model

def accuracy(model, images):
    with torch.no_grad():
        return (model(images).argmax(1) == y[test]).float().mean().item()

torch.manual_seed(0)
dense = fit(nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)))
torch.manual_seed(0)
cnn = fit(nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(16 * 2 * 2, 10)))

shifted = torch.roll(X[test], shifts=1, dims=3)      # shift one pixel right
for name, model in (("dense", dense), ("cnn", cnn)):
    print(f"{name}: {sum(p.numel() for p in model.parameters())} weights")
print("both above 95% on the test set:", min(accuracy(dense, X[test]), accuracy(cnn, X[test])) > 0.95)
print("cnn more accurate with fewer weights:", accuracy(cnn, X[test]) > accuracy(dense, X[test]))
print("cnn keeps more accuracy on shifted digits:", accuracy(cnn, shifted) > accuracy(dense, shifted) + 0.1)
print("max pool of [[1, 5], [3, 2]]:", nn.functional.max_pool2d(torch.tensor([[[[1., 5.], [3., 2.]]]]), 2).item())
```

```text
dense: 4810 weights
cnn: 1898 weights
both above 95% on the test set: True
cnn more accurate with fewer weights: True
cnn keeps more accuracy on shifted digits: True
max pool of [[1, 5], [3, 2]]: 5.0
```

The convolutional network is more accurate with under half the weights. On our machine: dense 97.0% and convolutional 98.7% on the test set. With a one-pixel shift, the dense network fell to 52.6% and the convolutional to only 71.5%. Shifting still hurts at 8 × 8, because one pixel here is 12% of the image, but the convolutional network holds up far better. Exact figures vary slightly between processors, so the code prints verdicts.

## Common mistakes

- **Getting the linear layer size wrong.** Compute the size after each pooling, or pass a test image and print the shape.
- **Too much pooling on small images.** An 8 × 8 image tolerates only two poolings.
- **Forgetting ReLU between layers.** Stacked linear layers equal one layer.
- **Judging accuracy on training data.** Both networks reached 100% on training.
- **Thinking convolution is fully shift-invariant.** It tolerates shifts better, not completely.

## Exercises

**1.** What is the output size after a 3 × 3 convolution with padding 1, then 2 × 2 pooling, on a 28 × 28 image?

<details>
<summary>Solution</summary>

The convolution keeps 28, and pooling halves it to 14.

</details>

**2.** You add a third convolution with 32 filters of 3 × 3 after the 16-filter layer. How many weights does it add?

<details>
<summary>Solution</summary>

$32 \times 16 \times 3 \times 3 + 32 = 4640$.

</details>

**3.** Why did the dense network drop more under the shift?

<details>
<summary>Solution</summary>

Because each of its weights is tied to a specific pixel, so a shift puts every part of the digit in front of weights that never learned it. A filter slides, so it finds the pattern in its new position.

</details>

## Summary

- A convolutional network: convolution, ReLU and pooling, repeated, then a classifier.
- Deeper layers see wider parts and more complex patterns.
- On digits: more accurate with under half the weights, and sturdier under shifts.
- Pooling shrinks the size and keeps the strongest response.

## References

1. LeCun et al. (1998), [Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791)
2. Hubel & Wiesel (1962), [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837)
3. Zeiler & Fergus (2013), [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/03-cnn.md) · [Previous: Convolutions and filters](../08-computer-vision/02-convolutions.md) · [Next: From LeNet to ResNet](../08-computer-vision/04-famous-architectures.md)
<!-- /nav -->
