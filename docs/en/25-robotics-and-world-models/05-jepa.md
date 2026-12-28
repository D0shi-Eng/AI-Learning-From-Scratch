<!-- nav -->
[Contents](README.md) · [العربية](../../ar/25-robotics-and-world-models/05-jepa.md) · [Previous: World models](../25-robotics-and-world-models/04-world-models.md) · [Next: How to read a paper](../26-research/01-reading-papers.md)
<!-- /nav -->

# JEPA

## What you will learn

- The difference between a model that predicts every detail (generative) and one that predicts only the representation (JEPA).
- Why predicting in representation space ignores details that cannot be predicted.
- The collapse problem, and how a target encoder with a moving average (EMA) prevents it, measured.

## The problem

You want a model that understands the world from video: that a thrown ball falls, and that a car does not pass through a wall. A direct idea: train it to predict the next frame, pixel by pixel. But the next frame has details that cannot be predicted: the movement of tree leaves, the ripples of water, and noise. The model will spend most of its effort trying to predict these impossible details, instead of learning what matters. Can we predict only "the meaning", without the pixels?

## An everyday example

You watch a football match, then close your eyes for a second. You predict: "the ball will reach the striker, and he will shoot". You do not predict the colour of every blade of grass, or the shape of every drop of sweat. Your mind predicts the important events in a compact language, and ignores the details. This is what JEPA tries to do: predict in a compact "language" it learns itself, not in pixels.

## The idea in a picture

```mermaid
flowchart TB
    X["View A: signal + texture"] --> E["Encoder"]
    E --> P["Predictor"]
    Y["View B: same signal + other texture"] --> T["Target encoder (EMA, no gradient)"]
    P --> L(("Loss in representation space"))
    T --> L
```

## Explanation

**Generative versus joint embedding.** A generative model (such as an autoencoder, or a pixel predictor) is penalised for every error in every pixel. If the details have high variance, they dominate the loss, so the model spends its capacity on them. JEPA ("Joint-Embedding Predictive Architecture") encodes the two views into two representations, then predicts the second view's representation from the first's. Details that differ between the views without a pattern cannot be predicted, so the encoder's best move is to ignore them, keeping what is shared and predictable.

**Collapse.** But there is a cheating solution: the encoder outputs the same number for every input. Then prediction is perfect and the loss is zero, and the representation carries no information. This is "collapse", the central problem in joint-embedding learning. It happens automatically if we train both encoders together without constraints.

**Preventing collapse.** The I-JEPA and BYOL approach: the target encoder is not trained by gradient, but follows the main encoder slowly, with an exponential moving average of its weights (EMA): $\theta_t \leftarrow m\,\theta_t + (1 - m)\,\theta$. And we stop the gradient through it. This asymmetry, together with the predictor, prevents the cheating solution in practice, although its theory is still being studied. Another method (VICReg) adds an explicit term forcing the representations to vary. Yann LeCun proposes JEPA as the basis for world models that learn from video the way children learn.

## Work it out by hand

A two-dimensional input: a signal with variance 1, and a texture with variance 9 (deviation 3). An autoencoder compressed to one number must choose what to keep. If it keeps the signal, the reconstruction error left is 9 (the whole texture). If it keeps the texture, the error left is 1. So it chooses the texture: its error is smaller, although it is meaningless for the task. JEPA, with the texture differing between the views, cannot predict it at all, so it keeps the signal.

## Try it in code

```python
import copy
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)
rng = np.random.default_rng(0)
N = 3000
labels = rng.integers(0, 4, N)                                       # 4 hidden classes: what really matters
signal = rng.normal(0, 1, (4, 4))[labels] + rng.normal(0, 0.3, (N, 4))
mix = np.linalg.qr(rng.normal(size=(32, 32)))[0]                     # a rotation mixing signal and texture in every dimension

def view():
    texture = rng.normal(0, 3, (N, 28))                              # a high-variance texture, different in each view
    return torch.tensor(np.column_stack([signal, texture]) @ mix, dtype=torch.float32)

view_a, view_b = view(), view()
encoder = lambda: nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 4))   # a representation of only 4 numbers

def probe(z):
    """does the representation carry the class? a linear classifier on 2000, scored on 1000"""
    z = z.detach().numpy()
    return LogisticRegression(max_iter=2000).fit(z[:2000], labels[:2000]).score(z[2000:], labels[2000:])

def autoencoder(steps=300):
    torch.manual_seed(0)
    enc, dec = encoder(), nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 32))
    optimiser = torch.optim.Adam([*enc.parameters(), *dec.parameters()], 1e-2)
    for _ in range(steps):
        optimiser.zero_grad()
        ((dec(enc(view_a)) - view_a) ** 2).mean().backward()         # rebuild every detail
        optimiser.step()
    return enc(view_a)

def jepa(use_ema, steps=600, momentum=0.9):
    torch.manual_seed(0)
    enc = encoder()
    predictor = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 4))
    target = copy.deepcopy(enc)
    optimiser = torch.optim.Adam([*enc.parameters(), *predictor.parameters()], 3e-3)
    for _ in range(steps):
        optimiser.zero_grad()
        goal = target(view_b).detach() if use_ema else enc(view_b)    # EMA: the target has no gradient
        ((predictor(enc(view_a)) - goal) ** 2).mean().backward()      # the loss is in representation space, not pixels
        optimiser.step()
        if use_ema:
            with torch.no_grad():
                for t, e in zip(target.parameters(), enc.parameters()):
                    t.mul_(momentum).add_((1 - momentum) * e)          # the target follows the encoder slowly
    return enc(view_a)

results = {"autoencoder": autoencoder(), "JEPA, no EMA": jepa(False), "JEPA with EMA target": jepa(True)}
scores = {name: probe(z) for name, z in results.items()}
spread = {name: z.std(0).mean().item() for name, z in results.items()}
# judgements, not exact numbers: training differs slightly across machines
print("chance with 4 classes: 0.25")
print("autoencoder keeps the texture, class near chance (below 0.35):", scores["autoencoder"] < 0.35)
print("JEPA without EMA collapsed (representation spread below 0.05):", spread["JEPA, no EMA"] < 0.05)
print("JEPA with EMA did not collapse (spread above 0.5):", spread["JEPA with EMA target"] > 0.5)
print("JEPA with EMA keeps the class (above 0.6):", scores["JEPA with EMA target"] > 0.6)
```

```text
chance with 4 classes: 0.25
autoencoder keeps the texture, class near chance (below 0.35): True
JEPA without EMA collapsed (representation spread below 0.05): True
JEPA with EMA did not collapse (spread above 0.5): True
JEPA with EMA keeps the class (above 0.6): True
```

The results match the hand calculation. The autoencoder, compressed to 4 numbers, kept the high-variance texture, so the classifier could recover the class from it only about as well as chance. JEPA without EMA collapsed: its representation is almost constant for all inputs, and the loss is small and meaningless. JEPA with a moving-average target encoder did not collapse, and its representation carried the class well (about 0.76 in our run, against about 0.28 for the autoencoder), because the texture differs between the views and cannot be predicted, so the encoder ignored it. The same idea, on real images and video, is what I-JEPA and V-JEPA do.

## Common mistakes

- **Training both encoders together without a constraint.** Collapse is almost guaranteed.
- **Judging the representation by the loss.** Zero loss may mean collapse; measure the spread and a linear probe.
- **Two identical views.** Nothing forces the encoder to ignore the details.
- **Rebuilding pixels to understand meaning.** High-variance details dominate.
- **An unsuitable EMA momentum.** Too close to 1 slows learning, and too far approaches collapse.

## Exercises

**1.** EMA momentum = 0.9, the target weight is 1.0, and the encoder weight 0. What is the target weight after one step?

<details>
<summary>Solution</summary>

$0.9 \times 1.0 + 0.1 \times 0 = 0.9$.

</details>

**2.** Why is zero loss in JEPA not necessarily a sign of success?

<details>
<summary>Solution</summary>

Because a collapsed encoder (outputting a constant) gives perfect prediction with no information at all.

</details>

**3.** In the video example, what corresponds to the "texture" and what to the "signal"?

<details>
<summary>Solution</summary>

The texture: unpredictable details such as leaf movement and noise; the signal: what is predictable and matters, such as the ball's path and objects' positions.

</details>

## Summary

- Generative models predict every detail, and JEPA predicts the representation.
- JEPA ignores what cannot be predicted, so it keeps the meaning.
- Collapse is a central danger; an EMA target encoder prevents it.
- We measured: the autoencoder kept the texture, JEPA without EMA collapsed, and with EMA it kept the class.

## References

1. LeCun (2022), [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf)
2. Assran et al. (2023), [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243)
3. Grill et al. (2020), [Bootstrap your own latent: A new approach to self-supervised Learning](https://arxiv.org/abs/2006.07733)
4. Bardes, Ponce & LeCun (2021), [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/25-robotics-and-world-models/05-jepa.md) · [Previous: World models](../25-robotics-and-world-models/04-world-models.md) · [Next: How to read a paper](../26-research/01-reading-papers.md)
<!-- /nav -->
