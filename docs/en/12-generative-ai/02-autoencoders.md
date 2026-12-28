<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/02-autoencoders.md) · [Previous: What does generating mean?](../12-generative-ai/01-what-is-generative.md) · [Next: GANs](../12-generative-ai/03-gans.md)
<!-- /nav -->

# Autoencoders and VAEs

## What you will learn

- The autoencoder: it compresses data into a few numbers and then rebuilds it.
- The variational autoencoder (VAE): a regular latent space we can sample from.
- Training both on handwritten digits, and drawing new digits.

## The problem

A digit image has 64 pixels, but what distinguishes it is much less: which digit it is, the slant of the stroke, its thickness. If we found these few "causes", we could describe the image with a few numbers, then generate new images by choosing new numbers. An autoencoder learns this compression on its own, without any labels.

## An everyday example

A caricaturist draws a face in five lines, and we recognise the person at once. They extracted the essential features and ignored the rest. Ask them for a new face, and they change a line or two: a longer nose, wider eyes, and it is still a convincing face.

## The idea in a picture

```mermaid
flowchart LR
    X["Image: 64 numbers"] --> E["Encoder"]
    E --> Z["Latent: 2 numbers"]
    Z --> D["Decoder"]
    D --> R["Reconstruction: 64 numbers"]
    N["VAE: a sample from N(0,1)"] -.-> D
```

## Explanation

**The autoencoder.** Two networks: the encoder turns the image into a small vector $z$ (the latent space), and the decoder rebuilds the image from $z$. Training: we minimise the difference between the original and the rebuilt image. Because $z$ is small, it must keep only the most important information. This is a non-linear generalisation of principal component analysis (PCA), which we saw in module 05.

**Why does it not generate well?** An ordinary autoencoder puts each image at a point, and the points may scatter in the latent space with gaps between them. If we pick a random point in a gap, the decoder never saw anything like it in training, and outputs something meaningless.

**The VAE.** The variational encoder gives not a point but a distribution: a mean and a deviation, and $z$ is a sample from it. The loss has a second term, the Kullback-Leibler (KL) divergence, which pushes all these distributions toward a standard normal $N(0, 1)$. The result is a filled latent space without gaps: any point from $N(0, 1)$ corresponds to a sensible image. To generate a new image, we draw $z$ from $N(0, 1)$ and pass it to the decoder.

**The reparameterisation trick.** Drawing a random sample does not pass a gradient. The fix: $z = \mu + \sigma \cdot \epsilon$ where $\epsilon$ is a sample from $N(0, 1)$ that depends on no weight. The gradient flows through $\mu$ and $\sigma$ normally. And the VAE underpins modern image models too: Stable Diffusion works in the latent space of an autoencoder, not directly on pixels.

## Work it out by hand

The KL term for one dimension with mean $\mu$ and log-variance $\ell$: $-\frac{1}{2}(1 + \ell - \mu^2 - e^{\ell})$. If $\mu = 0$ and $\ell = 0$ (exactly $N(0, 1)$): $-\frac{1}{2}(1 + 0 - 0 - 1) = 0$. If $\mu = 2$ and $\ell = 0$: $-\frac{1}{2}(1 - 4 - 1) = 2$. Moving away from zero costs, so images gather near the centre.

## Try it in code

```python
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X = torch.tensor(load_digits().data / 16, dtype=torch.float32)

class AutoEncoder(nn.Module):
    def __init__(self, latent=2, variational=False):
        super().__init__()
        self.variational = variational
        self.encode = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 2 * latent if variational else latent))
        self.decode = nn.Sequential(nn.Linear(latent, 128), nn.ReLU(), nn.Linear(128, 64), nn.Sigmoid())
    def forward(self, x):
        if not self.variational:
            return self.decode(self.encode(x)), torch.zeros(())
        mean, log_var = self.encode(x).chunk(2, -1)
        z = mean + torch.randn_like(mean) * (0.5 * log_var).exp()         # the reparameterisation trick
        kl = -0.5 * (1 + log_var - mean ** 2 - log_var.exp()).sum(-1).mean()
        return self.decode(z), kl

def train(model, steps=3000):
    torch.manual_seed(0)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    for step in range(steps):
        x = X[torch.randint(0, len(X), (128,))]
        rebuilt, kl = model(x)
        loss = nn.functional.binary_cross_entropy(rebuilt, x, reduction="sum") / len(x) + kl
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model

torch.manual_seed(0)
ae = train(AutoEncoder())
torch.manual_seed(0)
vae = train(AutoEncoder(variational=True))
pca = PCA(2).fit(X.numpy())
with torch.no_grad():
    ae_error = ((ae(X)[0] - X) ** 2).mean().item()
pca_error = ((pca.inverse_transform(pca.transform(X.numpy())) - X.numpy()) ** 2).mean()
print("rebuild error with 2 numbers: autoencoder below PCA:", ae_error < pca_error)

def nearest_distance(images):
    return torch.cdist(torch.as_tensor(images), X).min(1).values.mean().item()

torch.manual_seed(1)
with torch.no_grad():
    from_vae = vae.decode(torch.randn(300, 2))
    codes = ae.encode(X)
    from_ae = ae.decode(torch.randn(300, 2) * codes.std(0) * 3)        # random points over roughly the same range
noise = torch.rand(300, 64)
distances = {name: nearest_distance(images) for name, images in (("vae", from_vae), ("plain", from_ae), ("noise", noise))}
print("distance to the nearest real digit: VAE samples closer than plain-autoencoder random points:", distances["vae"] < distances["plain"])
print("VAE samples less than half the distance of random noise:", distances["vae"] < distances["noise"] / 2)
```

```text
rebuild error with 2 numbers: autoencoder below PCA: True
distance to the nearest real digit: VAE samples closer than plain-autoencoder random points: True
VAE samples less than half the distance of random noise: True
```

Now we draw three VAE samples. The drawings are affected by small floating-point differences between machines, so this is our machine's output, with the distances themselves:

<!-- skip: the drawings depend on floating-point details of the machine -->
```python
print({name: round(value, 2) for name, value in distances.items()})
for image in from_vae[:3]:
    print("\n".join("   " + "".join(" .:-=+*#@"[int(v * 8.99)] for v in row) for row in image.reshape(8, 8)))
    print()
```

```text
{'vae': 1.14, 'plain': 1.48, 'noise': 3.55}
     :#*.  
     ##+*  
    :@:.*. 
    -#. =- 
    -*  += 
    .#  *- 
     #+=#. 
     :##-  

     =##-  
    .#=+#  
    :*:=*. 
     =+#*: 
      ..#- 
        *- 
     =:-#: 
     =@@=  

     -##-  
    .#+++  
    :*:-=  
    .+*#+  
     :=+*. 
     :..*- 
     =--*- 
     -##+. 
```

```text
-
```

Compressing the image to only two numbers, the autoencoder rebuilds it better than PCA with the same count, because it is non-linear. In generation, VAE samples from $N(0, 1)$ are closer to real digits than random points in the plain autoencoder's space, and much closer than noise. The three drawings are new digits that were not in the data. Their blurriness is a known flaw of VAEs: the loss rewards the average, and the average is blurry.

## Common mistakes

- **Too large a latent space.** The encoder copies the image with no useful compression.
- **Generating from a plain autoencoder at random points.** Gaps give meaningless images.
- **Forgetting the KL term in a VAE.** It becomes a plain autoencoder.
- **Too large a KL weight.** The encoder ignores the input, and all samples look alike.
- **Judging an autoencoder by loss without looking at samples.** Look at what it draws.

## Exercises

**1.** Compute the KL term for one dimension with $\mu = 1$ and $\ell = 0$.

<details>
<summary>Solution</summary>

$-\frac{1}{2}(1 + 0 - 1 - 1) = 0.5$.

</details>

**2.** By how much does our encoder compress the image?

<details>
<summary>Solution</summary>

From 64 numbers to 2: 32 times.

</details>

**3.** Why do we need the reparameterisation trick?

<details>
<summary>Solution</summary>

Because sampling passes no gradient to the mean and deviation; writing it as $\mu + \sigma \epsilon$ makes it an ordinary computation.

</details>

## Summary

- The autoencoder compresses to a small latent space and rebuilds.
- The VAE makes the latent space regular with a KL term, so we can generate from it.
- We measured: the autoencoder beats PCA with two numbers, and VAE samples are closer to real digits.
- The VAE's flaw is blurriness, and it underpins the latent space of modern image models.

## References

1. Hinton & Salakhutdinov (2006), [Reducing the Dimensionality of Data with Neural Networks](https://doi.org/10.1126/science.1127647)
2. Kingma & Welling (2013), [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
3. Rombach et al. (2021), [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/02-autoencoders.md) · [Previous: What does generating mean?](../12-generative-ai/01-what-is-generative.md) · [Next: GANs](../12-generative-ai/03-gans.md)
<!-- /nav -->
