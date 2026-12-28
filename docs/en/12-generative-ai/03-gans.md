<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/03-gans.md) · [Previous: Autoencoders and VAEs](../12-generative-ai/02-autoencoders.md) · [Next: Diffusion models](../12-generative-ai/04-diffusion.md)
<!-- /nav -->

# GANs

## What you will learn

- Generative adversarial networks (GANs): a generator and a discriminator competing.
- Why they are hard to train, and what mode collapse is.
- Training a GAN on a distribution with eight clusters, and watching its coverage.

## The problem

The VAE gives blurry images because its loss measures the difference pixel by pixel, and the average minimises that difference. We want a loss that says "does this image look real?" rather than "does it match a particular image?". But who judges "real"? Goodfellow's idea in 2014: train a second network to judge, and make the two networks compete.

## An everyday example

A counterfeiter and a bank expert. The counterfeiter prints a note, and the expert examines it: fake. The counterfeiter learns from the mistake and improves, and the expert learns subtler signs. After thousands of rounds, the counterfeiter becomes so skilled that the expert cannot tell, which is what we want: the counterfeiter is the generator.

## The idea in a picture

```mermaid
flowchart LR
    N["Noise z"] --> G["Generator G"]
    G --> F["Fake sample"]
    R["Real data"] --> D["Discriminator D: real or fake?"]
    F --> D
    D -->|"gradient: how to fool me more"| G
```

## Explanation

**The game.** The generator $G$ takes random noise and outputs a sample. The discriminator $D$ takes a sample and outputs the probability that it is real. We train in turns: a step for the discriminator to classify real as real and fake as fake, then a step for the generator to make the discriminator classify its fakes as real. The gradient flows from the discriminator to the generator, so the generator learns exactly what gives it away.

**The equilibrium.** In theory, the generator's best move is to match the data distribution exactly, at which point the discriminator can do no better than 50%. In practice, we are not looking for the minimum of one loss but for a balance between two players, which is much harder: the two losses oscillate, and their values say little about sample quality.

**Mode collapse.** The generator may discover one kind of sample that fools the discriminator well, and generate it always: all faces alike, or all digits 1. It gets a good loss and loses variety. This is why we measure "coverage": how many clusters of the data appear in the samples. Many fixes were developed: the Wasserstein loss, weight normalisation and different learning rates.

**Its place today.** Between 2014 and 2021, GANs were the best way to generate images, such as StyleGAN, which generates faces of people who do not exist. Diffusion models overtook them in variety and ease of training, but GANs are still much faster at generating: one step instead of dozens.

## Work it out by hand

If the generator is perfect, the discriminator gives 0.5 for every sample, and its loss is $-\log 0.5 - \log 0.5 = 2 \times 0.693 = 1.386$. If the discriminator spots fakes easily, $D(\text{real}) = 0.9$ and $D(\text{fake}) = 0.1$, its loss is $-\log 0.9 - \log 0.9 = 0.21$, and the generator's loss is $-\log 0.1 = 2.30$, large, so its gradient is strong.

## Try it in code

```python
import math
import torch
from torch import nn

def ring(n, generator):
    cluster = torch.randint(0, 8, (n,), generator=generator)
    angle = cluster * (2 * math.pi / 8)
    return torch.stack([angle.cos(), angle.sin()], 1) * 2 + 0.05 * torch.randn(n, 2, generator=generator)

def coverage(samples):
    angle = torch.atan2(samples[:, 1], samples[:, 0])
    cluster = torch.round(angle / (2 * math.pi / 8)) % 8
    centre = torch.stack([(cluster * 2 * math.pi / 8).cos(), (cluster * 2 * math.pi / 8).sin()], 1) * 2
    near = (samples - centre).norm(dim=1) < 0.3                    # close to a real cluster centre
    counts = torch.bincount(cluster[near].long(), minlength=8)
    return near.float().mean().item(), int((counts > len(samples) * 0.02).sum())

torch.manual_seed(0)
G = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
D = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
opt_g = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), 1e-3, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
real_label, fake_label = torch.ones(128, 1), torch.zeros(128, 1)
generator = torch.Generator().manual_seed(0)
print(f"before training: share near a real cluster {coverage(G(torch.randn(2000, 4)).detach())[0]:.2f}")
for step in range(1, 3001):
    real, fake = ring(128, generator), G(torch.randn(128, 4))
    loss_d = bce(D(real), real_label) + bce(D(fake.detach()), fake_label)   # discriminator: real 1, fake 0
    opt_d.zero_grad()
    loss_d.backward()
    opt_d.step()
    loss_g = bce(D(fake), real_label)                                       # generator: make the discriminator say 1
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()
    if step in (500, 1000, 3000):
        with torch.no_grad():
            near, clusters = coverage(G(torch.randn(2000, 4)))
        print(f"step {step:4}: most samples near a real cluster: {near > 0.5}, clusters covered: {clusters} of 8")
print(f"final losses near the 1.386 / 0.693 balance point: {abs(loss_d.item() - 1.386) < 0.3 and abs(loss_g.item() - 0.693) < 0.3}")
```

```text
before training: share near a real cluster 0.00
step  500: most samples near a real cluster: False, clusters covered: 1 of 8
step 1000: most samples near a real cluster: True, clusters covered: 8 of 8
step 3000: most samples near a real cluster: True, clusters covered: 8 of 8
final losses near the 1.386 / 0.693 balance point: True
```

Before training, the generator outputs points near the centre, not near the clusters. After 500 steps most of its samples are still far, after 1000 steps most are near real clusters, and at the end it covers all eight clusters. The two players' losses are near the theoretical balance point. In this setup no collapse happened; but changing the learning rate or the networks' size can cause it, so try that in the exercises.

## Common mistakes

- **Judging a GAN by its loss value.** The losses oscillate; look at samples and coverage.
- **A discriminator that is too strong from the start.** The generator's gradient saturates and it does not learn.
- **Forgetting `detach` in the discriminator step.** The generator gets updated in the wrong direction.
- **Measuring quality without variety.** Excellent samples of one mode are a failure.
- **Using GANs for everything.** Diffusion is easier to train and more varied.

## Exercises

**1.** What is the generator's loss if the discriminator gives its fakes probability 0.5?

<details>
<summary>Solution</summary>

$-\log 0.5 = 0.693$.

</details>

**2.** A generator puts all its samples in one cluster of eight. What is its coverage? Is its loss necessarily bad?

<details>
<summary>Solution</summary>

Coverage is 1 of 8. The loss may look fine if the discriminator does not catch this pattern, which is why collapse is dangerous.

</details>

**3.** Why is a GAN faster at generating than diffusion?

<details>
<summary>Solution</summary>

Because a sample is one pass through the generator, while diffusion needs dozens of passes to remove noise gradually.

</details>

## Summary

- GAN: a generator that fools and a discriminator that detects, trained in turns.
- The goal is a balance, not a minimum loss, so training is unstable.
- Mode collapse loses variety; measure coverage.
- We measured: a small GAN covered all eight clusters after 3000 steps.

## References

1. Goodfellow et al. (2014), [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661)
2. Arjovsky, Chintala & Bottou (2017), [Wasserstein GAN](https://arxiv.org/abs/1701.07875)
3. Karras, Laine & Aila (2018), [A Style-Based Generator Architecture for Generative Adversarial Networks](https://arxiv.org/abs/1812.04948)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/03-gans.md) · [Previous: Autoencoders and VAEs](../12-generative-ai/02-autoencoders.md) · [Next: Diffusion models](../12-generative-ai/04-diffusion.md)
<!-- /nav -->
