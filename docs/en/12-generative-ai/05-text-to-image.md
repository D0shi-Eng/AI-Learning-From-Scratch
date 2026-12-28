<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/05-text-to-image.md) · [Previous: Diffusion models](../12-generative-ai/04-diffusion.md) · [Next: Video generation](../12-generative-ai/06-video-generation.md)
<!-- /nav -->

# Text to image

## What you will learn

- How text steers a diffusion model: conditional generation.
- Classifier-free guidance and the guidance scale.
- A conditional diffusion model that draws the digit we ask for, and a measure of its accuracy.

## The problem

The diffusion model in the previous lesson generates a random sample from the whole distribution. But in Stable Diffusion we type "a cat wearing a hat on the beach" and want exactly that. The model must see the request at every denoising step, and stick to it firmly enough. We build this on the simplest possible "text": a digit from 0 to 9 that we ask it to draw.

## An everyday example

An illustrator working for a client: if you say "draw something", they draw whatever comes to mind. If you say "draw a horse", they draw a horse, though it may be vague. If you insist "a horse! I want a very clear horse", they exaggerate the horse's features: clearer, but less varied and natural. This is exactly what the guidance scale does.

## The idea in a picture

```mermaid
flowchart TB
    P["Text: \"draw a 3\""] --> E["Text encoder (CLIP or T5)"]
    E --> N["Denoising network"]
    X["x_t"] --> N
    N --> C["ε(x_t, text)"]
    N --> U["ε(x_t, no text)"]
    C --> G["Guidance: ε_u + w·(ε_c − ε_u)"]
    U --> G
```

## Explanation

**The condition.** We give the denoising network a third input besides $x_t$ and $t$: a representation of the request. In Stable Diffusion it comes from a text encoder such as CLIP (module 14) and enters through cross-attention. In our experiment it is an embedding of a digit from 0 to 9. During training, we show the network the image with its digit, so it learns to predict the noise "knowing what the image should be".

**Classifier-free guidance.** During training, we randomly drop the condition in about 15% of examples, so the same network learns to generate with and without the condition. At generation we compute both predictions: $\epsilon_c$ with the condition and $\epsilon_u$ without, then use $\epsilon_u + (1 + w)(\epsilon_c - \epsilon_u)$. The difference $\epsilon_c - \epsilon_u$ is "the direction of the request", and we amplify it by the scale $w$.

**The trade-off.** $w = 0$ gives ordinary conditional generation. Raising $w$ makes samples more faithful to the request and clearer, but less varied, and with a very large $w$ colours saturate and images look artificial. In Stable Diffusion the common value is around 7. Generation costs two passes per step instead of one.

**In real models.** Stable Diffusion combines three parts we have seen: an autoencoder that compresses the image to a latent space 48 times smaller (lesson 2), a diffusion network working in that space (lesson 4), and a text encoder that turns the request into representations entering through cross-attention (module 10). Newer versions replace the convolutional network with a transformer.

## Work it out by hand

At one pixel: $\epsilon_u = 0.2$ and $\epsilon_c = 0.5$. With $w = 0$: $0.2 + 1 \times 0.3 = 0.5$, that is $\epsilon_c$ itself. With $w = 2$: $0.2 + 3 \times 0.3 = 1.1$: it pushes further in the request's direction. With $w = -1$: $0.2 + 0 = 0.2$, that is unconditional generation.

## Try it in code

```python
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

X, y = load_digits(return_X_y=True)
X = (X / 16 * 2 - 1).astype(np.float32)                       # pixels between -1 and 1
images, labels = torch.tensor(X), torch.tensor(y)
judge = MLPClassifier((64,), max_iter=500, random_state=0).fit(X, y)   # a judge that reads the drawn digit

T = 100
beta = torch.linspace(1e-4, 0.05, T)
alpha, alpha_bar = 1 - beta, (1 - beta).cumprod(0)
NO_LABEL = 10

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.label, self.time = nn.Embedding(11, 32), nn.Embedding(T, 32)
        self.net = nn.Sequential(nn.Linear(64 + 64, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 64))
    def forward(self, x, t, c):
        return self.net(torch.cat([x, self.time(t), self.label(c)], 1))

torch.manual_seed(0)
model = Denoiser()
optimizer = torch.optim.Adam(model.parameters(), 2e-3)
for step in range(6000):
    i = torch.randint(0, len(images), (256,))
    x0, c = images[i], labels[i].clone()
    c[torch.rand(256) < 0.15] = NO_LABEL                        # drop the condition sometimes so it learns both cases
    t = torch.randint(0, T, (256,))
    noise = torch.randn_like(x0)
    xt = alpha_bar[t].sqrt()[:, None] * x0 + (1 - alpha_bar[t]).sqrt()[:, None] * noise
    loss = ((model(xt, t, c) - noise) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

@torch.no_grad()
def draw(asked, w, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(len(asked), 64, generator=generator)
    for t in reversed(range(T)):
        step = torch.full((len(asked),), t)
        uncond = model(x, step, torch.full_like(asked, NO_LABEL))
        noise = uncond + (1 + w) * (model(x, step, asked) - uncond)      # classifier-free guidance
        x = (x - beta[t] / (1 - alpha_bar[t]).sqrt() * noise) / alpha[t].sqrt()
        if t > 0:
            x = x + beta[t].sqrt() * torch.randn(x.shape, generator=generator)
    return x.clamp(-1, 1).numpy()

asked = torch.arange(10).repeat(50)
print("the judge on real digits:", judge.score(X, y) > 0.99)
for w in (0.0, 3.0):
    accuracy = (judge.predict(draw(asked, w)) == asked.numpy()).mean()
    print(f"guidance w={w}: drawn digit matches the request over 90%: {accuracy > 0.9}, over 98%: {accuracy > 0.98}")
```

```text
the judge on real digits: True
guidance w=0.0: drawn digit matches the request over 90%: True, over 98%: False
guidance w=3.0: drawn digit matches the request over 90%: True, over 98%: True
```

Our judge is a classifier that reads real digits almost perfectly. When we asked for 500 digits, fifty of each, the model without guidance drew the requested digit more than 90% of the time (94% on our machine), and with a guidance scale of 3 it matched more than 98% of the time (99.6%). Here are the two accuracies on our machine, and a 3 the model drew with guidance:

<!-- skip: the drawing depends on floating-point details of the machine -->
```python
for w in (0.0, 3.0):
    print(f"w={w}: accuracy {(judge.predict(draw(asked, w)) == asked.numpy()).mean():.3f}")
for row in draw(torch.tensor([3]), 3.0)[0].reshape(8, 8):
    print("   " + "".join(" .:-=+*#@"[int((v + 1) / 2 * 8.99)] for v in row))
```

```text
w=0.0: accuracy 0.944
w=3.0: accuracy 0.996
     :#@*. 
    :+=*@: 
    .  #+  
      *@   
      .#@  
    .   @- 
     *=#@- 
     -@@.  
```

The drawn digit was not in the data: it is a new sample that started from random noise and was steered toward "3" at each of the hundred steps. Stable Diffusion does the same thing, but the condition is a full sentence understood by a text encoder, and the image is millions of pixels in a latent space.

## Common mistakes

- **Not dropping the condition during training.** The model never learns unconditional generation, so guidance does not work.
- **Too large a guidance scale.** Saturated, artificial, low-variety images.
- **Thinking the model "understands" the request as a human does.** It follows associations learned from image-text pairs.
- **Forgetting that guidance doubles the generation cost.** Two passes per step.
- **Judging faithfulness to the request by eye only.** Use an automatic judge on many samples.

## Exercises

**1.** Compute the guided prediction with $\epsilon_u = 1$, $\epsilon_c = 0.4$ and $w = 1$.

<details>
<summary>Solution</summary>

$1 + 2 \times (0.4 - 1) = 1 - 1.2 = -0.2$.

</details>

**2.** How many network passes to generate one image with 50 steps and guidance?

<details>
<summary>Solution</summary>

$50 \times 2 = 100$.

</details>

**3.** Why do we need a "no condition" token in the vocabulary?

<details>
<summary>Solution</summary>

Because the same network must give an unconditional prediction $\epsilon_u$, and this token is how we tell it so.

</details>

## Summary

- Conditional generation gives the network the request along with the noisy image.
- Classifier-free guidance amplifies the difference between the conditional and unconditional predictions.
- We measured: faithfulness to the request went from 94% to 99.6% with guidance.
- Stable Diffusion = autoencoder + latent diffusion + text encoder.

## References

1. Ho & Salimans (2022), [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)
2. Rombach et al. (2021), [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)
3. Peebles & Xie (2022), [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/05-text-to-image.md) · [Previous: Diffusion models](../12-generative-ai/04-diffusion.md) · [Next: Video generation](../12-generative-ai/06-video-generation.md)
<!-- /nav -->
