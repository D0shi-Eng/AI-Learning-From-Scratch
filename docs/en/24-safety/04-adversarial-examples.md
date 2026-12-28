<!-- nav -->
[Contents](README.md) · [العربية](../../ar/24-safety/04-adversarial-examples.md) · [Previous: Prompt injection](../24-safety/03-prompt-injection.md) · [Next: Interpretability](../24-safety/05-interpretability.md)
<!-- /nav -->

# Adversarial examples

## What you will learn

- What an adversarial example is: a very small change to the input that flips the model's decision.
- The FGSM attack: one step in the direction of the gradient's sign, and how to implement it in two lines.
- Adversarial training: it raises robustness, and its price in accuracy on clean inputs, measured.

## The problem

A model reading traffic signs in a self-driving car is 99% accurate. Someone put small stickers on a "stop" sign that a human would not notice. And the model read it as "speed 45". Deep models see the world differently from us: changes we do not notice can flip their decision entirely. And if the attacker knows the model, they can compute exactly the smallest change that fools it.

## An everyday example

Optical illusions in humans: two equal lines look different because of arrows at their ends. The brain has shortcuts, and the illusion exploits them. Models have shortcuts too, but different from ours, so fooling them looks invisible to us. The difference: the attacker can search automatically for the optimal illusion for each image.

## The idea in a picture

```mermaid
flowchart LR
    X["Image: 7 (98% confident)"] --> P["+ ε × sign of gradient"]
    P --> XA["Looks like 7 to a human"]
    XA --> M["Model: 3"]
```

## Explanation

**Why it happens.** The gradient tells us how to change the input to reduce the loss; this is what training does with the weights. The attacker does the opposite with the input: changes it in the direction that increases the loss. And in an input with many dimensions (an image with thousands of pixels), a very small change to each pixel adds up to a big change in the model's output. So the more dimensions, the easier the attack.

**FGSM.** The "fast gradient sign method": we compute the gradient of the loss with respect to the input, take only its sign (+1 or −1 per pixel), multiply by a small $\varepsilon$, and add it: $x' = x + \varepsilon \cdot \text{sign}(\nabla_x L)$. Each pixel changes by at most $\varepsilon$, so the change is bounded and barely visible. Just one step, and still it fools many models. Stronger attacks, such as PGD, repeat small steps.

**Adversarial training.** The simplest effective defence: during training, we generate adversarial examples from each batch, and train the model on them with their correct labels. The model learns not to be affected by these changes. The price: slower training, and often a small drop in accuracy on clean inputs. And it only protects against the kind and size of attack it trained on. No model is fully immune; robustness is measured per attack size.

## Work it out by hand

A linear model: the score $s = w \cdot x$, with weights $w = [2, -1, 0.5]$ and input $x = [0.3, 0.4, 0.2]$. The score is $0.6 - 0.4 + 0.1 = 0.3$, positive: class 1. The attacker wants to lower it, so they move against the sign of $w$: $x' = x - 0.1 \cdot \text{sign}(w) = [0.2, 0.5, 0.1]$. The new score is $0.4 - 0.5 + 0.05 = -0.05$: class 0. Each feature changed by only 0.1, and the score dropped by $0.1 \times (2 + 1 + 0.5) = 0.35$.

## Try it in code

```python
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)
digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)               # pixels between 0 and 1
y = torch.tensor(digits.target)
order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
train, test = order[:1400], order[1400:]

w = np.array([2, -1, 0.5])
x0 = np.array([0.3, 0.4, 0.2])
print(f"by hand: score {w @ x0:.2f} -> {w @ (x0 - 0.1 * np.sign(w)):.2f}")

def fgsm(model, inputs, labels, epsilon):
    inputs = inputs.clone().requires_grad_(True)
    nn.functional.cross_entropy(model(inputs), labels).backward()
    return (inputs + epsilon * inputs.grad.sign()).clamp(0, 1).detach()   # one step in the direction that increases the loss

def train_model(adversarial_epsilon=0.0):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(60):
        for batch in train.split(100):
            inputs, labels = x[batch], y[batch]
            if adversarial_epsilon:
                inputs = torch.cat([inputs, fgsm(model, inputs, labels, adversarial_epsilon)])   # add adversarial examples with their correct labels
                labels = torch.cat([labels, labels])
            optimiser.zero_grad()
            nn.functional.cross_entropy(model(inputs), labels).backward()
            optimiser.step()
    return model

def accuracy(model, inputs):
    with torch.no_grad():
        return (model(inputs).argmax(1) == y[test]).float().mean().item()

normal, robust = train_model(), train_model(adversarial_epsilon=0.1)
table = {}
for epsilon in (0.0, 0.05, 0.1, 0.2):
    table[epsilon] = [accuracy(m, fgsm(m, x[test], y[test], epsilon) if epsilon else x[test]) for m in (normal, robust)]
# judgements, not numbers: the gradient's sign near zero changes with floating-point summation order across machines
print("clean accuracy above 0.95 for both models:", all(a > 0.95 for a in table[0.0]))
print("epsilon 0.1: normal model below 0.5, adversarially trained above 0.75:", table[0.1][0] < 0.5 < 0.75 < table[0.1][1])
print("adversarially trained more accurate at every attack size:", all(r > n for n, r in list(table.values())[1:]))
print("epsilon 0.2, twice the training size: both below 0.5:", max(table[0.2]) < 0.5)

attacked = fgsm(normal, x[test], y[test], 0.1)
with torch.no_grad():
    flipped = (normal(x[test]).argmax(1) == y[test]) & (normal(attacked).argmax(1) != y[test])
print(f"correct images flipped by a nudge of at most {(attacked - x[test]).abs().max():.2f} per pixel: more than half: {flipped.float().mean() > 0.5}")
```

```text
by hand: score 0.30 -> -0.05
clean accuracy above 0.95 for both models: True
epsilon 0.1: normal model below 0.5, adversarially trained above 0.75: True
adversarially trained more accurate at every attack size: True
epsilon 0.2, twice the training size: both below 0.5: True
correct images flipped by a nudge of at most 0.10 per pixel: more than half: True
```

The hand calculation matches. The normal model, excellent on clean images, collapses against FGSM: changing each pixel by only 10% drops its accuracy below half (about 0.4 in our run), and 20% drops it further. The adversarially trained model stayed above 0.95 on clean images, and held up much better against an attack of the size it trained on (about 0.8). But notice it also weakens at a size larger than it trained on: robustness is bounded by what it saw. And on more than half of the images it got right, its decision flipped with a change no larger than 0.1 in any pixel. Notice that we print judgements, not numbers: the sign of a near-zero gradient may flip with a different floating-point summation order across machines, changing an image or two.

## Common mistakes

- **Judging the model by clean accuracy only.** Measure robustness per attack size.
- **Claiming protection from all attacks.** Adversarial training protects against what it trained on.
- **Testing the defence only with a weak attack.** Try iterative attacks such as PGD.
- **Hiding the gradient and calling it a defence.** The attacker approximates the gradient in other ways.
- **Ignoring real-world attacks.** Printed stickers and sounds work too.

## Exercises

**1.** A linear model has weights $[1, 1, 1, 1]$, and the attack changes each feature by 0.05 against the sign. How much does the score drop?

<details>
<summary>Solution</summary>

$0.05 \times 4 = 0.2$.

</details>

**2.** Why are large images easier to attack than low-dimensional inputs?

<details>
<summary>Solution</summary>

Because small changes in each pixel add up; more dimensions mean a bigger total effect for the same change per pixel.

</details>

**3.** Why do we clip the attacked input to the range [0, 1]?

<details>
<summary>Solution</summary>

So it stays a valid image; a pixel outside this range cannot be displayed or printed.

</details>

## Summary

- An adversarial example: a small calculated change that flips the decision.
- FGSM: one step in the direction of the loss gradient's sign.
- We measured: the normal model collapsed, and the adversarially trained one held up and stayed accurate on clean images.
- Robustness is bounded by the attack size it trained on.

## References

1. Szegedy et al. (2013), [Intriguing properties of neural networks](https://arxiv.org/abs/1312.6199)
2. Goodfellow, Shlens & Szegedy (2014), [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572)
3. Madry et al. (2017), [Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/24-safety/04-adversarial-examples.md) · [Previous: Prompt injection](../24-safety/03-prompt-injection.md) · [Next: Interpretability](../24-safety/05-interpretability.md)
<!-- /nav -->
