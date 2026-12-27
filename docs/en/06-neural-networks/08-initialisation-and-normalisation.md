<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/08-initialisation-and-normalisation.md) · [Previous: Optimisers: from SGD to AdamW](../06-neural-networks/07-optimizers.md) · [Next: Dropout and other ways to stop memorising](../06-neural-networks/09-regularisation.md)
<!-- /nav -->

# Initialisation and normalisation

## What you will learn

- Why the first random numbers decide the fate of training.
- Xavier and He initialisation, and where their formulas come from.
- Writing BatchNorm and LayerNorm, and how they differ.

## The problem

Two identical networks have the same data and optimizer. One learns within minutes and the other never does. The only difference: the second one's weights started slightly larger. In deep networks every small error of scale is multiplied at each layer, and after fifty layers your numbers are all zeros or `nan`.

## An everyday example

The telephone game: each person whispers to the next. If everyone lowers their voice by 10%, the tenth hears little and the fiftieth nothing. If everyone raises it by 10%, the game ends in painful shouting. For the message to arrive intact, each person must repeat it at the level they heard. Initialisation sets that level at the start, and normalisation resets it during play.

## The idea in a picture

```mermaid
flowchart TD
    A["Weights too small"] --> A1["Signal vanishes"]
    B["Weights just right"] --> B1["Same scale in every layer"]
    C["Weights too large"] --> C1["Signal explodes"]
```

## Explanation

**Where does the formula come from?** A neuron adds up $n$ products. When you add $n$ independent numbers, the variance is multiplied by $n$:

$$\text{Var}(z) = n \cdot \text{Var}(w) \cdot \text{Var}(x)$$

To keep the variance the same we need $\text{Var}(w) = 1/n$. This is the idea of **Xavier** initialisation, whose original form uses the average of the inputs and outputs to suit the backward pass too: $2/(n_{in}+n_{out})$. With **ReLU**, half of the signal is lost at zero, so we double the variance: $2/n$, which is **He** initialisation.

**Why random at all?** If all neurons started with the same weights, they would all receive the same gradient and stay identical copies. Randomness breaks this symmetry. Biases can start at zero without a problem.

**Normalising during training.** Initialisation sets only the start, and weights change. So between layers we place an operation that brings the numbers back to mean 0 and deviation 1, then multiplies by $\gamma$ and adds $\beta$, both learned by the model:

$$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \qquad y = \gamma \hat{x} + \beta$$

The question is: the mean of **what**?

| | BatchNorm | LayerNorm |
|---|---|---|
| Averages over | the examples in the batch, per feature | the features of one example |
| Depends on the rest of the batch | yes | no |
| At inference | stored averages from training | the same computation |
| Where | image networks | transformers |

**RMSNorm** is a simpler LayerNorm: it divides by the root mean square without subtracting the mean. Many modern language models use it because it is cheaper.

A third tool helps with depth: **residual connections**, $y = x + f(x)$, which leave a direct path for the signal and the gradient. You will see them in the image and transformer modules.

## Work it out by hand

A layer has 512 inputs with ReLU. He initialisation: the deviation is $\sqrt{2/512} = 0.0625$. LayerNorm of the row $(1, 2, 3)$: the mean is 2, the variance $2/3$ and the deviation 0.816, giving $(-1.22,\ 0,\ 1.22)$.

## Try it in code

```python
import numpy as np

def signal(std, normalise=False, depth=50, width=256):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(64, width))
    for _ in range(depth):
        z = a @ rng.normal(0, std, (width, width))
        a = np.maximum(0, layer_norm(z) if normalise else z)
    return np.sqrt((a ** 2).mean())

def layer_norm(x, eps=1e-5):
    return (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True) + eps)

def batch_norm(x, eps=1e-5):
    return (x - x.mean(axis=0)) / np.sqrt(x.var(axis=0) + eps)

print("by hand:", layer_norm(np.array([1.0, 2, 3])).round(2))
he = np.sqrt(2 / 256)
for name, std in [("half of He", he / 2), ("Xavier", np.sqrt(1 / 256)), ("He", he), ("double He", he * 2)]:
    print(f"{name:10} size after 50 layers={signal(std):.1e}   with LayerNorm={signal(std, True):.2f}")
```

```text
by hand: [-1.22  0.    1.22]
half of He size after 50 layers=3.5e-16   with LayerNorm=0.70
Xavier     size after 50 layers=1.2e-08   with LayerNorm=0.70
He         size after 50 layers=3.9e-01   with LayerNorm=0.70
double He  size after 50 layers=4.4e+14   with LayerNorm=0.70
```

A factor of two at the start became an enormous one after 50 layers. LayerNorm made the scale entirely independent of initialisation. Now the difference between the two kinds: does an example's output change when its neighbours in the batch change?

```python
rng = np.random.default_rng(0)
batch = rng.normal(3, 2, (8, 5))
other = batch.copy()
other[1:] = rng.normal(-5, 1, (7, 5))              # same first example, new neighbours
for f in (batch_norm, layer_norm):
    print(f"{f.__name__}: first example unchanged = {np.allclose(f(batch)[0], f(other)[0])}")
print("BatchNorm with a batch of one:", batch_norm(batch[:1]).round(2))

W = np.full((5, 4), 0.3)
z = batch @ W
print("identical neurons:", np.allclose(z, z[:, :1]), " identical gradients:", np.allclose(batch.T @ (z - 1), (batch.T @ (z - 1))[:, :1]))
```

```text
batch_norm: first example unchanged = False
layer_norm: first example unchanged = True
BatchNorm with a batch of one: [[0. 0. 0. 0. 0.]]
identical neurons: True  identical gradients: True
```

With a batch of one, BatchNorm erases everything. The last line confirms the symmetry problem: identical neurons get identical gradients and never part ways.

## Common mistakes

- **Forgetting to switch to evaluation mode** with BatchNorm. The answer changes with whoever shares the batch.
- **Using BatchNorm with very small batches.** The estimates are full of noise.
- **Initialising all weights with the same value.**
- **Thinking normalisation cures a bad learning rate.** It widens the acceptable range but does not remove the need for tuning.

## Exercises

**1.** A layer has 100 inputs with variance 1 and weights with variance 0.04. What is the output variance, and what happens after 10 such linear layers?

<details>
<summary>Solution</summary>

$100 \times 0.04 = 4$. After ten layers, $4^{10} \approx 10^6$.

</details>

**2.** Why does LayerNorm suit generating text word by word better than BatchNorm?

<details>
<summary>Solution</summary>

During generation the batch is often a single example and lengths differ. LayerNorm looks only at the example itself, so it works exactly as in training.

</details>

**3.** What use are $\gamma$ and $\beta$ after we have standardized everything?

<details>
<summary>Solution</summary>

They give the model back the freedom to choose scale and shift if useful, and even to undo the normalisation if needed.

</details>

## Summary

- The scale of the signal must stay constant across layers.
- Xavier is for symmetric functions, and He is for ReLU.
- BatchNorm depends on the batch, and LayerNorm on the example alone.
- Randomness is needed to break symmetry.

## References

1. He et al. (2015), [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852)
2. Ioffe, Szegedy (2015), [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167)
3. Ba et al. (2016), [Layer Normalization](https://arxiv.org/abs/1607.06450)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/08-initialisation-and-normalisation.md) · [Previous: Optimisers: from SGD to AdamW](../06-neural-networks/07-optimizers.md) · [Next: Dropout and other ways to stop memorising](../06-neural-networks/09-regularisation.md)
<!-- /nav -->
