<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/04-famous-architectures.md) · [Previous: Convolutional networks](../08-computer-vision/03-cnn.md) · [Next: Transfer learning](../08-computer-vision/05-transfer-learning.md)
<!-- /nav -->

# From LeNet to ResNet

## What you will learn

- The landmarks: LeNet, AlexNet, VGG and ResNet.
- The problem with deep networks: vanishing gradients.
- The residual connection and how it solved the problem, with a real experiment.

## The problem

If deeper layers see more complex patterns, why not use a hundred layers? Researchers tried before 2015 and found something strange: the deeper network got worse, even on the training data itself. The problem was not memorisation; the network did not learn at all. Solving it with a very simple idea changed all of deep learning, and we see it today in every transformer.

## An everyday example

The telephone game: a message whispered through twenty people arrives completely garbled. If each person got the original message in writing and only added their note to it, the message would arrive intact however long the chain. The residual connection is that written note.

## The idea in a picture

```mermaid
flowchart LR
    X["x"] --> F["conv then ReLU"]
    F --> P(("+"))
    X -->|"the shortcut"| P
    P --> Y["x + F(x)"]
```

## Explanation

**The landmarks.** LeNet (1998): five layers that read bank cheques. AlexNet (2012): eight layers on two graphics cards, won the ImageNet competition by a wide margin and launched the deep learning wave. VGG (2014): a simple idea, only 3 × 3 filters stacked up to 19 layers. ResNet (2015): 152 layers thanks to the residual connection, surpassing human performance on ImageNet classification.

**Vanishing gradients.** In backpropagation, the gradient is multiplied by each layer's derivative on its way back. If these derivatives are below one, the gradient shrinks exponentially: after twenty layers, $0.5^{20}$ is under one in a million. The first layers do not move, stay random, and the network does not learn.

**The residual connection.** Instead of computing $F(x)$, a layer computes $x + F(x)$: it adds an adjustment to its input. In backpropagation, the derivative of $x + F(x)$ is $1 + F'(x)$, so the one passes the gradient in full through the shortcut however small $F'$ is. A layer that is not useful learns $F(x) \approx 0$ and becomes a pass-through. This idea is in almost every transformer block.

**The experiment.** We build four networks on digits: depth 2 and depth 20, each plain and residual, with the same size and training. We measure the strength of the gradient reaching the first layer before training, and the accuracy after it.

## Work it out by hand

Twenty layers, each multiplying the gradient by 0.4: what reaches the first layer is $0.4^{20} = 1.1 \times 10^{-8}$ of the original. With residual connections, the shortcut alone passes $1^{20} = 1$, so the gradient cannot vanish however small each layer's own derivative is.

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

class Block(nn.Module):
    def __init__(self, channels, residual):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.residual = residual
    def forward(self, x):
        h = torch.relu(self.conv(x))
        return x + h if self.residual else h          # the only difference between the two networks

def network(depth, residual):
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), *[Block(16, residual) for _ in range(depth)],
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10))

def fit(model, epochs=15):
    torch.manual_seed(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        shuffle = torch.randperm(len(train))
        for i in range(0, len(train), 64):
            batch = train[shuffle[i:i + 64]]
            loss = nn.functional.cross_entropy(model(X[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

results = {}
for depth in (2, 20):
    for residual in (False, True):
        torch.manual_seed(0)
        model = network(depth, residual)
        nn.functional.cross_entropy(model(X[train[:256]]), y[train[:256]]).backward()
        gradient = model[0].weight.grad.norm().item()
        fit(model)
        with torch.no_grad():
            accuracy = (model(X[test]).argmax(1) == y[test]).float().mean().item()
        results[depth, residual] = (gradient, accuracy)

print("plain depth 20: first-layer gradient below 1e-6:", results[20, False][0] < 1e-6)
print("plain depth 20: accuracy below 20% (does not learn):", results[20, False][1] < 0.2)
print("residual depth 20: first-layer gradient above 0.1:", results[20, True][0] > 0.1)
print("residual depth 20: accuracy above 85%:", results[20, True][1] > 0.85)
print("residual depth 20 beats both depth-2 networks:", results[20, True][1] > max(results[2, False][1], results[2, True][1]))
```

```text
plain depth 20: first-layer gradient below 1e-6: True
plain depth 20: accuracy below 20% (does not learn): True
residual depth 20: first-layer gradient above 0.1: True
residual depth 20: accuracy above 85%: True
residual depth 20 beats both depth-2 networks: True
```

On our machine: the plain depth-20 network received a gradient of only $7.7 \times 10^{-11}$ and stayed at 7.8% accuracy, worse than random guessing (10%). The residual network at the same depth received a gradient of 9.0 and reached 93.7%, beating both depth-2 networks (74.1% and 72.8%). The only difference is one line: `x + h`.

## Common mistakes

- **Deepening a plain network and expecting improvement.** It may stop learning entirely.
- **A residual connection with mismatched shapes.** $x$ and $F(x)$ must match, or use a 1 × 1 convolution on the shortcut.
- **Confusing vanishing gradients with overfitting.** The first is failure on the training data itself.
- **Copying AlexNet or VGG for a new project.** Start with ResNet or newer.
- **Ignoring batch normalisation in real deep networks.** ResNet uses it in every block.

## Exercises

**1.** What is the derivative of $y = x + F(x)$ with respect to $x$ when $F'(x) = 0.01$?

<details>
<summary>Solution</summary>

$1 + 0.01 = 1.01$: the gradient passes almost in full.

</details>

**2.** Why was the deep plain network's accuracy below random guessing?

<details>
<summary>Solution</summary>

Because it did not learn and predicted roughly one class for all images, and that class makes up about 8% of the test set.

</details>

**3.** Where in the transformer do you find the residual connection?

<details>
<summary>Solution</summary>

Around attention and around the feed-forward network in every block: $x + \text{Attention}(x)$, then $x + \text{MLP}(x)$.

</details>

## Summary

- LeNet, then AlexNet, then VGG, then ResNet: each landmark deeper.
- Gradients vanish exponentially in deep plain networks.
- The residual connection $x + F(x)$ passes the gradient in full.
- We measured: depth 20 plain 7.8%, residual 93.7%.

## References

1. Krizhevsky, Sutskever & Hinton (2012), [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
2. Simonyan & Zisserman (2014), [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556)
3. He et al. (2015), [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
4. Ioffe & Szegedy (2015), [Batch Normalization](https://arxiv.org/abs/1502.03167)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/04-famous-architectures.md) · [Previous: Convolutional networks](../08-computer-vision/03-cnn.md) · [Next: Transfer learning](../08-computer-vision/05-transfer-learning.md)
<!-- /nav -->
