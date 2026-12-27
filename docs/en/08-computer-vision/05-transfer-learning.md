<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/05-transfer-learning.md) · [Previous: From LeNet to ResNet](../08-computer-vision/04-famous-architectures.md) · [Next: Object detection](../08-computer-vision/06-object-detection.md)
<!-- /nav -->

# Transfer learning

## What you will learn

- Transfer learning: starting from a model that learned another task.
- Freezing versus full fine-tuning, and when each helps.
- Measuring the benefit fairly: several seeds, a mean and a deviation.

## The problem

You have twenty images per class in your project, and networks need thousands. Collecting thousands is costly. But many models were trained on millions of images, and their early layers learned general things: edges, corners, textures. Can we borrow what they learned and build on it instead of starting from random weights? And how much does it really help?

## An everyday example

A professional chef learning a new cuisine. They do not start from zero: they know cutting, frying and controlling heat, and need only learn the new spices and dishes. But if they moved to carpentry, their skills would help little. Transfer helps as much as the two tasks are alike.

## The idea in a picture

```mermaid
flowchart LR
    S["Source task: lots of data"] --> F["Feature layers"]
    F --> H1["Source head"]
    F -.->|"copy them"| F2["Feature layers"]
    F2 --> H2["New head for the target task"]
```

## Explanation

**The idea.** We train a model on a task with plenty of data, then copy its layers except the last, and put a new layer on top for the new task. Two ways: **freezing**, where we fix the transferred layers and train only the new layer, which is fast and needs very few examples. And **full fine-tuning**, where we train everything with a small learning rate, so the features adapt to the new task.

**In practice.** Libraries provide models trained on ImageNet with millions of images and a thousand classes, such as ResNet, ViT and ConvNeXt. You load one in a line, replace the last layer, and train on your images. That requires downloading weights of tens of megabytes, so here we simulate the idea with a small model that runs in seconds:

```python
# the usual way with a pretrained model (needs torchvision and a weight download)
# from torchvision.models import resnet18, ResNet18_Weights
# model = resnet18(weights=ResNet18_Weights.DEFAULT)
# model.fc = torch.nn.Linear(model.fc.in_features, number_of_classes)
```

**Our experiment.** The source: classifying the ten digits on half the images. The target: a new task on the other half, the digit's remainder when divided by 3, three classes that group digits that do not look alike. The task needs knowing the digit first, which is what the source learned. We compare three methods with few labelled examples, repeating each experiment with ten seeds, because one seed with few examples fluctuates a lot.

## Work it out by hand

With three examples per digit, 30 examples, and ten seeds, we measured these means: from scratch 0.798, frozen 0.782, full fine-tuning 0.832. The seed standard deviation was about 0.03, so the standard error of a mean is $0.03 / \sqrt{10} \approx 0.009$. Fine-tuning's gain over scratch was 0.034, about three times that error: a real but modest difference.

## Try it in code

```python
import copy, statistics
import torch
from torch import nn
from sklearn.datasets import load_digits

digits = load_digits()
X = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1) / 16
y = torch.tensor(digits.target)
order = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
source, target = order[:900], order[900:]

def features():
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())

def fit(model, images, labels, epochs, lr=1e-3):
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(epochs):
        shuffle = torch.randperm(len(images))
        for i in range(0, len(images), 32):
            batch = shuffle[i:i + 32]
            loss = nn.functional.cross_entropy(model(images[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

torch.manual_seed(0)
pretrained = nn.Sequential(features(), nn.Linear(64, 10))
fit(pretrained, X[source], y[source], 30)
remainder = y % 3                                   # the new task: remainder modulo 3

for shots in (3, 10):
    scores = {"scratch": [], "frozen": [], "fine-tuned": []}
    for seed in range(10):
        g = torch.Generator().manual_seed(seed)
        picked = torch.cat([target[y[target] == d][torch.randperm(int((y[target] == d).sum()), generator=g)[:shots]] for d in range(10)])
        held_out = target[~torch.isin(target, picked)]
        for method in scores:
            torch.manual_seed(seed)
            body = features() if method == "scratch" else copy.deepcopy(pretrained[0])
            if method == "frozen":
                body.requires_grad_(False)
            model = nn.Sequential(body, nn.Linear(64, 3))
            fit(model, X[picked], remainder[picked], 100)
            with torch.no_grad():
                scores[method].append((model(X[held_out]).argmax(1) == remainder[held_out]).float().mean().item())
    means = {m: statistics.mean(s) for m, s in scores.items()}
    print(f"{shots} labels per digit: fine-tuned beats scratch: {means['fine-tuned'] > means['scratch']}, "
          f"fine-tuned beats frozen: {means['fine-tuned'] > means['frozen']}")
```

```text
3 labels per digit: fine-tuned beats scratch: True, fine-tuned beats frozen: True
10 labels per digit: fine-tuned beats scratch: True, fine-tuned beats frozen: True
```

Full fine-tuning won in both cases: on our machine 0.832 against 0.798 with three examples per digit, and 0.905 against 0.882 with ten. Freezing was worse than scratch here (0.782 and 0.847), because the source features specialised in telling the ten digits apart, and the last layer alone is not enough to regroup them. The benefit here is modest because our model is small and the source only 900 images. With a model trained on millions of images the gap is much larger, especially when your examples are very few.

## Common mistakes

- **Judging from one seed.** With few examples, the gap between two seeds can exceed the gap between methods.
- **A large learning rate in full fine-tuning.** It erases what the pretrained model learned.
- **Normalisation different from the pretrained model's.** Use the same means it was trained with.
- **Transferring from a very distant domain.** Medical X-rays differ greatly from ImageNet photos.
- **Freezing batch-norm layers by mistake, or letting them learn from very few examples.**

## Exercises

**1.** When do you choose freezing over full fine-tuning?

<details>
<summary>Solution</summary>

When examples are very few and the two tasks are similar, or when compute is limited: freezing trains only one layer.

</details>

**2.** How many parameters do you train when freezing in our experiment?

<details>
<summary>Solution</summary>

Only the last layer: $64 \times 3 + 3 = 195$.

</details>

**3.** The seed deviation is 0.03 with 10 seeds. Is a 0.01 gap between two methods convincing?

<details>
<summary>Solution</summary>

No, each mean's standard error is about 0.009, so a 0.01 gap is within the noise. You need more seeds or a paired comparison.

</details>

## Summary

- Transfer learning starts from features a model learned on another task.
- Freezing trains only the head; full fine-tuning adapts everything at a small rate.
- In our experiment: full fine-tuning beat scratch by a modest margin, and freezing was worse.
- Measure with several seeds, since few examples make results noisy.

## References

1. Yosinski et al. (2014), [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792)
2. Kornblith, Shlens & Le (2019), [Do Better ImageNet Models Transfer Better?](https://arxiv.org/abs/1805.08974)
3. Deng et al. (2009), [ImageNet: A Large-Scale Hierarchical Image Database](https://doi.org/10.1109/CVPR.2009.5206848)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/08-computer-vision/05-transfer-learning.md) · [Previous: From LeNet to ResNet](../08-computer-vision/04-famous-architectures.md) · [Next: Object detection](../08-computer-vision/06-object-detection.md)
<!-- /nav -->
