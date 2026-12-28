<!-- nav -->
[Contents](README.md) · [العربية](../../ar/24-safety/05-interpretability.md) · [Previous: Adversarial examples](../24-safety/04-adversarial-examples.md) · [Next: Model cards and responsibility](../24-safety/06-model-cards.md)
<!-- /nav -->

# Interpretability

## What you will learn

- Why we need to understand what the model relies on, not just its accuracy.
- Permutation importance: which feature, when shuffled at random, spoils the prediction most.
- Gradient saliency maps, and discovering a "shortcut" the model learned before it fails in the real world.

## The problem

A model detecting pneumonia from X-ray images has excellent accuracy in the hospital where it was trained. In another hospital, its accuracy dropped markedly. After investigation: the model had not learned the shape of a diseased lung, but the mark of the portable X-ray machine printed in the image's corner, because the sickest patients were imaged with the portable machine. Accuracy on the test data revealed nothing, because the mark was there too. How do we know what the model really relies on?

## An everyday example

The horse "Clever Hans" in the early twentieth century: it answered arithmetic questions by tapping its hoof, amazing people. Then a psychologist discovered it computed nothing: it was reading the questioner's facial expressions, which relaxed involuntarily when the horse reached the right number. The answers were right, and the reason entirely wrong. And when the questioner was out of sight, it failed.

## The idea in a picture

```mermaid
flowchart LR
    I["Digit image + mark in the corner"] --> M["Model"]
    M --> S["Saliency map: where does it look?"]
    M --> PI["Permutation importance: what spoils the prediction?"]
    S --> F["The mark, not the digit: a shortcut"]
    PI --> F
```

## Explanation

**Permutation importance.** A simple idea that works with any model: take a column (a feature or a pixel), shuffle its values at random across examples, cutting its link to the label, then measure how much accuracy dropped. A big drop means the model relies on it. We need no knowledge of the model's inside, only inputs and outputs. But beware: if two features are correlated, shuffling one may not hurt because the other compensates, so both look less important than they are.

**Saliency maps.** For differentiable models: we compute the gradient of the predicted class's score with respect to each pixel of the input. A large value means changing this pixel changes the decision a lot. We draw these values as an image, and see where the model "looks". It is the same idea as the adversarial attack (lesson 04), but for understanding, not deceiving. It is noisy in large models, so methods such as Integrated Gradients improve it.

**The limits of interpretation.** Interpretation answers "what does the model rely on?", not "why is this right?". And a pretty saliency map can mislead: some methods give similar maps even for a model with random weights. So we verify the interpretation with an experiment: if it says the model relies on the mark, we remove the mark and see whether accuracy collapses. And in large language models, "mechanistic interpretability" tries to understand the internal circuits themselves, an active research field.

## Work it out by hand

A model with 95% accuracy. We shuffled feature A, and accuracy became 94%: its importance is 0.01. We shuffled feature B, and it became 60%: its importance is 0.35. We shuffled feature C, and it stayed 95%: its importance is 0. The model relies mainly on B. If B is "patient number" or "file name", we found a dangerous shortcut before deployment.

## Try it in code

```python
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)
rng = np.random.default_rng(0)
digits = load_digits()
images = digits.data / 16
labels = digits.target
is_odd = labels % 2                                                  # the task: is the digit odd?
order = rng.permutation(len(images))
train, test = order[:1400], order[1400:]

def add_mark(x, y, correlation):
    x = x.copy()
    mark = np.where(rng.random(len(y)) < correlation, y, 1 - y)       # the mark matches the label at this rate
    x[:, 0] = mark                                                    # the top-left corner pixel
    return x

x_train = add_mark(images[train], is_odd[train], correlation=0.98)    # in training: an almost perfect mark
x_same = add_mark(images[test], is_odd[test], correlation=0.98)       # a test from the same hospital
x_new = add_mark(images[test], is_odd[test], correlation=0.5)         # another hospital: the mark is meaningless

def fit(x):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))
    optimiser = torch.optim.Adam(net.parameters(), lr=0.01)
    xt, yt = torch.tensor(x, dtype=torch.float32), torch.tensor(is_odd[train])
    for epoch in range(100):
        optimiser.zero_grad()
        nn.functional.cross_entropy(net(xt), yt).backward()
        optimiser.step()
    return net

model = fit(x_train)

def accuracy(x):
    with torch.no_grad():
        return (model(torch.tensor(x, dtype=torch.float32)).argmax(1).numpy() == is_odd[test]).mean()

print(f"accuracy, same hospital: {accuracy(x_same):.2f}; another hospital: {accuracy(x_new):.2f}")

base = accuracy(x_same)
importance = []
for pixel in range(64):
    shuffled = x_same.copy()
    shuffled[:, pixel] = rng.permutation(shuffled[:, pixel])          # cut the pixel's link to the label
    importance.append(base - accuracy(shuffled))
top = np.argsort(importance)[::-1][:3]
print("permutation importance, top 3 pixels:", [(int(p), round(float(importance[p]), 2)) for p in top])

inputs = torch.tensor(x_same, dtype=torch.float32, requires_grad=True)
scores = model(inputs)
scores.gather(1, scores.argmax(1, keepdim=True)).sum().backward()    # the gradient of the predicted class's score
saliency = inputs.grad.abs().mean(0).numpy()
print(f"saliency: corner pixel more than twice the average of the other pixels: {saliency[0] > 2 * saliency[1:].mean()}")

x_clean = x_train.copy()
x_clean[:, 0] = 0                                                     # the fix: remove the mark from training
model = fit(x_clean)
x_new_clean = x_new.copy()
x_new_clean[:, 0] = 0
print(f"retrained without the mark: another hospital {accuracy(x_new_clean):.2f}")
```

```text
accuracy, same hospital: 0.98; another hospital: 0.82
permutation importance, top 3 pixels: [(0, 0.15), (53, 0.01), (5, 0.01)]
saliency: corner pixel more than twice the average of the other pixels: True
retrained without the mark: another hospital 0.96
```

The model is excellent in the "same hospital", and its accuracy falls in the other hospital, where the mark is meaningless, from 0.98 to 0.82. Permutation importance put the corner pixel (number 0) first by a large margin, and the saliency map confirmed it: the corner pixel's gradient is more than twice the average of the rest. The two interpretations, by two different methods, pointed to the same shortcut. Then we verified by experiment: we retrained without the mark, and the model learned the digit's shape, and held up in the other hospital. This is what should happen before deployment, not after.

## Common mistakes

- **Relying on accuracy on a test from the same source.** The shortcut is there too.
- **Trusting a saliency map without verification.** Confirm it with a removal experiment.
- **Interpreting the importance of two correlated features separately.** Each hides the other.
- **Confusing "relies on" with "causes".** Interpretation describes the model, not the world.
- **Leaving file and device identifiers in the inputs.** Ready-made shortcuts.

## Exercises

**1.** The model's accuracy is 0.90, and after shuffling a feature it became 0.88. What is its importance?

<details>
<summary>Solution</summary>

$0.90 - 0.88 = 0.02$.

</details>

**2.** Two almost identical features each have permutation importance near zero. Does the model not rely on them?

<details>
<summary>Solution</summary>

Not necessarily: shuffling one does not hurt because the other carries the same information. Shuffle both together to find out.

</details>

**3.** How do you verify that a shortcut found by a saliency map is real?

<details>
<summary>Solution</summary>

Remove the suspected feature or make it meaningless, and measure accuracy: if it collapses, the model was relying on it.

</details>

## Summary

- Accuracy is not enough; know what the model relies on.
- Permutation importance works with any model, and saliency maps use the gradient.
- We measured: both methods revealed the corner mark, and the model's accuracy fell when it lost its meaning.
- Verify every interpretation with a removal experiment.

## References

1. Breiman (2001), [Random Forests](https://doi.org/10.1023/A:1010933404324)
2. Simonyan, Vedaldi & Zisserman (2013), [Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps](https://arxiv.org/abs/1312.6034)
3. Adebayo et al. (2018), [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292)
4. Zech et al. (2018), [Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs](https://doi.org/10.1371/journal.pmed.1002683)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/24-safety/05-interpretability.md) · [Previous: Adversarial examples](../24-safety/04-adversarial-examples.md) · [Next: Model cards and responsibility](../24-safety/06-model-cards.md)
<!-- /nav -->
