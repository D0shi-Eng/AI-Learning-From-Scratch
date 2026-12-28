<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/04-diffusion.md) · [Previous: GANs](../12-generative-ai/03-gans.md) · [Next: Text to image](../12-generative-ai/05-text-to-image.md)
<!-- /nav -->

# Diffusion models

## What you will learn

- The idea of diffusion models: corrupt data with noise gradually, and teach a network to reverse it.
- Why the network predicts the noise, and how we generate step by step.
- A complete diffusion model on two-dimensional points, watching samples take shape.

## The problem

GANs are fast but fragile to train, and VAEs are stable but blurry. Diffusion models found a third way: instead of asking a network to make an image from nothing in one go, a very hard task, we split it into a hundred easy steps, each removing a little noise. This is what Stable Diffusion, DALL-E 3 and modern video models are built on.

## An everyday example

A sculptor before a rough marble block does not make the statue in one blow. They remove a layer, then another, and each time the shape gets closer. At the start they remove big chunks to set the overall form, at the end they polish fine detail. A diffusion model is a sculptor who has learned to see, at any stage, what should be removed.

## The idea in a picture

```mermaid
flowchart LR
    X0["Data x₀"] -->|"add noise"| X1["x₁"] -->|"..."| XT["Pure noise x_T"]
    XT -->|"network removes noise"| Y1["x_{T-1}"] -->|"..."| Y0["A new sample"]
```

## Explanation

**The forward process.** We take a data point $x_0$ and add a little Gaussian noise at each step, following a schedule $\beta_t$ that grows gradually. After $T$ steps (a hundred, say) nothing of the data remains: pure noise. The mathematical trick: we can jump to any step directly: $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon$, where $\bar\alpha_t$ is the product of $1 - \beta$ up to step $t$.

**Training.** We pick a real point, a random step $t$ and noise $\epsilon$, and compute $x_t$ with the equation above. Then we ask the network to predict $\epsilon$ from $x_t$ and $t$. The loss is mean squared error, simple and very stable: no two competing players as in GANs, no fragile balance.

**Generation.** We start from pure noise $x_T$. At each step, the network predicts the noise present, we subtract part of it and add a little fresh noise, reaching $x_{t-1}$. After $T$ steps we have a new sample. Because each step is a small removal, it is an easy task, and the result is varied because each different random starting point leads to a different sample.

**The price.** Generation needs dozens or hundreds of passes through the network, much slower than a GAN. Methods such as DDIM cut the steps to twenty or fewer, and "distilled" models reach one to four steps. And in real models, diffusion works in the latent space of an autoencoder (lesson 2), not on pixels, to save compute.

## Work it out by hand

A simple schedule: $\beta = 0.1$ at every step, so $1 - \beta = 0.9$. After one step: $\bar\alpha_1 = 0.9$, so $x_1 = \sqrt{0.9}\, x_0 + \sqrt{0.1}\, \epsilon = 0.95 x_0 + 0.32 \epsilon$. After 10 steps: $\bar\alpha_{10} = 0.9^{10} = 0.35$, so $x_{10} = 0.59 x_0 + 0.81 \epsilon$. After 50: $0.9^{50} = 0.005$, so $x_{50} = 0.07 x_0 + 1.0 \epsilon$: the data has almost vanished.

## Try it in code

```python
import math
import torch
from torch import nn

def ring(n, generator):
    angle = torch.rand(n, generator=generator) * 2 * math.pi
    return torch.stack([angle.cos(), angle.sin()], 1) * 2 + 0.05 * torch.randn(n, 2, generator=generator)

on_ring = lambda x: ((x.norm(dim=1) - 2).abs() < 0.25).float().mean().item()     # share of points on the ring

T = 100
beta = torch.linspace(1e-4, 0.05, T)
alpha = 1 - beta
alpha_bar = alpha.cumprod(0)
print(f"signal left after 100 steps: sqrt(alpha_bar) = {alpha_bar[-1].sqrt():.3f}")

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Embedding(T, 32)
        self.net = nn.Sequential(nn.Linear(2 + 32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))
    def forward(self, x, t):
        return self.net(torch.cat([x, self.time(t)], 1))

torch.manual_seed(0)
model = Denoiser()
optimizer = torch.optim.Adam(model.parameters(), 2e-3)
generator = torch.Generator().manual_seed(0)
for step in range(4000):
    x0 = ring(256, generator)
    t = torch.randint(0, T, (256,), generator=generator)
    noise = torch.randn(x0.shape, generator=generator)
    xt = alpha_bar[t].sqrt()[:, None] * x0 + (1 - alpha_bar[t]).sqrt()[:, None] * noise   # jump straight to step t
    loss = ((model(xt, t) - noise) ** 2).mean()                                          # predict the noise
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.manual_seed(1)
x = torch.randn(2000, 2)
print(f"pure noise: share on the ring {on_ring(x):.2f}")
with torch.no_grad():
    for t in reversed(range(T)):
        predicted = model(x, torch.full((len(x),), t))
        x = (x - beta[t] / (1 - alpha_bar[t]).sqrt() * predicted) / alpha[t].sqrt()      # remove part of the noise
        if t > 0:
            x = x + beta[t].sqrt() * torch.randn_like(x)
        if t in (75, 50, 25, 0):
            print(f"step {t:2}: share on the ring {on_ring(x):.2f}")
angle = torch.atan2(x[:, 1], x[:, 0])
print("samples spread all round the ring (every eighth of the circle has 5%+):",
      bool((torch.histc(angle, bins=8, min=-math.pi, max=math.pi) > 100).all()))
```

```text
signal left after 100 steps: sqrt(alpha_bar) = 0.280
pure noise: share on the ring 0.14
step 75: share on the ring 0.16
step 50: share on the ring 0.25
step 25: share on the ring 0.43
step  0: share on the ring 0.99
samples spread all round the ring (every eighth of the circle has 5%+): True
```

At the start only about 14% of the random points lie on the ring by chance. During the first denoising steps little changes, then it accelerates: in the last steps most points gather on the ring, spread all round it, not in one part. The network did not learn to "make a ring"; it only learned to predict the noise in a noisy point, and repeating this a hundred times made the ring.

## Common mistakes

- **Forgetting to feed the step $t$ to the network.** The amount of noise differs between steps.
- **A noise schedule that does not reach pure noise.** Generation starts from a distribution the model never trained on.
- **Not adding fresh noise in generation steps.** Samples become less varied.
- **Adding noise at the last step.** It blurs the final sample.
- **Thinking diffusion is always slow.** Few-step methods cut the time a lot.

## Exercises

**1.** With a constant $\beta = 0.02$, how much signal $\sqrt{\bar\alpha}$ remains after 100 steps?

<details>
<summary>Solution</summary>

$\bar\alpha = 0.98^{100} = 0.133$, and $\sqrt{0.133} = 0.36$.

</details>

**2.** How many network passes does generating 1000 samples with 100 steps need if we process them as one batch?

<details>
<summary>Solution</summary>

100 passes, each on a batch of 1000 points.

</details>

**3.** Why is diffusion training more stable than GAN training?

<details>
<summary>Solution</summary>

Because it minimises a single ordinary loss (squared noise error), not a balance between competing players.

</details>

## Summary

- Diffusion corrupts data with noise and learns to reverse it step by step.
- The network predicts the noise, and the loss is simple squared error.
- Generation goes from pure noise through $T$ removal steps.
- We measured: points on the ring went from 14% to 99%, spread all round.

## References

1. Sohl-Dickstein et al. (2015), [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585)
2. Ho, Jain & Abbeel (2020), [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
3. Song, Meng & Ermon (2020), [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/04-diffusion.md) · [Previous: GANs](../12-generative-ai/03-gans.md) · [Next: Text to image](../12-generative-ai/05-text-to-image.md)
<!-- /nav -->
