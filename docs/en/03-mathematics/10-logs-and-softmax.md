<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/10-logs-and-softmax.md) · [Previous: Distributions and statistics](../03-mathematics/09-distributions-and-statistics.md) · [Next: Entropy, cross-entropy and KL](../03-mathematics/11-entropy-and-kl.md)
<!-- /nav -->

# Logarithms and softmax

## What you will learn

- What a logarithm is, and why it turns multiplication into addition.
- The softmax function, which turns a model's scores into probabilities.
- The effect of the temperature you see in chatbot settings.

## The problem

A model gives raw scores such as $2.0$, $1.0$ and $-1.0$. They are not probabilities: some are negative and they do not add up to 1. We want to convert them without changing their order. Then a second problem appears: the probability of a 100-word sentence is the product of 100 small numbers, too small for the computer to store, so it becomes zero.

## An everyday example

The earthquake scale: a magnitude 7 quake is not slightly stronger than a 6. Its wave amplitude is ten times larger. We use magnitudes because strengths range from tiny to enormous, and the scale squeezes them into easy numbers. That scale is a logarithm: each step of **adding** to the magnitude is a **multiplication** of the strength.

## The idea in a picture

```mermaid
flowchart LR
    Z["Raw scores (logits)<br/>2.0, 1.0, -1.0"] --> E["e^z<br/>7.39, 2.72, 0.37"]
    E --> N["Divide by the sum<br/>10.48"]
    N --> P["Probabilities<br/>0.71, 0.26, 0.04"]
```

## Explanation

**A logarithm** answers the question: to what power do I raise the base to get this number? $\log_{10}(1000) = 3$ because $10^3 = 1000$. In machine learning we use the base $e \approx 2.718$ and write $\ln$ or $\log$, because its derivative is simple: $1/x$.

Three properties are enough:

| Property | Why it helps |
|---|---|
| $\log(a \cdot b) = \log a + \log b$ | multiplying many probabilities becomes a safe sum |
| $\log 1 = 0$ | a certain event costs nothing |
| $\log x \to -\infty$ as x approaches 0 | confident mistakes are punished hard |

The logarithm always increases, so whatever makes a probability largest also makes its logarithm largest. That is why we can swap one for the other in training without worry.

**Softmax** works in two steps: raise $e$ to each score so all become positive, then divide by the sum so they add up to 1:

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

What matters is the **differences** between scores, not their values. Add 100 to every score and the probabilities do not change, because the common factor cancels. Each increase of 1 in the difference multiplies the ratio of the two probabilities by 2.718.

**The temperature $T$** divides the scores before softmax. Below 1, the differences grow and the model almost always picks the likeliest word. Above 1, the differences shrink and less likely words get a better chance. Temperature makes a model neither smarter nor more truthful. It only changes how daring its choices are.

**The stability trick.** The function $e^{z}$ explodes for large scores: $e^{1000}$ is larger than any number the computer can store. We first subtract the largest score from all of them, so the largest becomes zero, and the result is unchanged because the differences are the same. Every major library does this for you automatically.

## Try it in code

```python
import numpy as np

def softmax(z, temperature=1.0):
    z = np.asarray(z, dtype=float) / temperature
    e = np.exp(z - z.max())               # subtracting the largest prevents overflow
    return e / e.sum()

scores = [2.0, 1.0, -1.0]
print(softmax(scores).round(3), softmax(scores).sum().round(6))
print("shifted by 100:", np.allclose(softmax(scores), softmax([102.0, 101.0, 99.0])))
print("huge scores   :", softmax([1000.0, 999.0]).round(3))

words = ["tea", "coffee", "juice"]
for t in (0.2, 1.0, 3.0):
    print(f"T={t}:", dict(zip(words, softmax(scores, t).round(3).tolist())))
```

```text
[0.705 0.259 0.035] 1.0
shifted by 100: True
huge scores   : [0.731 0.269]
T=0.2: {'tea': 0.993, 'coffee': 0.007, 'juice': 0.0}
T=1.0: {'tea': 0.705, 'coffee': 0.259, 'juice': 0.035}
T=3.0: {'tea': 0.48, 'coffee': 0.344, 'juice': 0.176}
```

See how `tea` becomes nearly certain at 0.2 and how the options move closer at 3. Now the multiplication problem:

```python
probabilities = np.full(400, 0.1)          # 400 words, each with probability 0.1
print("product:", probabilities.prod())
print("sum of logs:", np.log(probabilities).sum().round(2))
```

```text
product: 0.0
sum of logs: -921.03
```

The true product is $10^{-400}$, and the computer called it zero, so the information was lost. The sum of logarithms is an ordinary number that lets us compare sentences. This is why all these models work with log-probabilities.

## Common mistakes

- **Applying softmax twice.** PyTorch's `CrossEntropyLoss` expects raw scores and applies it itself. A second time flattens the probabilities and slows learning.
- **Computing $\log(0)$.** You get minus infinity. Compute `log_softmax` directly.
- **Thinking a probability of 0.9 means right 90% of the time.** A model may be overconfident, and you will learn to measure this in the evaluation module.
- **Choosing the wrong axis.** With a batch of shape (examples, classes), each row must add up to 1.

## Exercises

**1.** What is the softmax of the scores $(0, 0, 0, 0)$, and what does it mean?

<details>
<summary>Solution</summary>

0.25 for each class. The model has no preference, which is its usual state before training.

</details>

**2.** Two scores differ by 3. How many times larger is the first probability than the second?

<details>
<summary>Solution</summary>

$e^3 \approx 20.1$ times, whatever the other scores are.

</details>

**3.** Which temperature would you choose for extracting dates from a contract? And for suggesting shop names?

<details>
<summary>Solution</summary>

Very low for the contract, because there is one answer and we want consistency. Higher for names, say 0.8 to 1.2, because we want variety. Check the output in both cases.

</details>

## Summary

- The logarithm turns multiplication into addition and protects you from vanishingly small numbers.
- Softmax turns scores into probabilities that add up to 1, and only differences matter.
- A low temperature is cautious, and a high one is daring.
- Subtract the largest score before the exponential.

## References

1. 3Blue1Brown, [Logarithm Fundamentals](https://www.3blue1brown.com/lessons/ldm-logarithms)
2. PyTorch Docs, [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
3. Goodfellow, Bengio, Courville, [Deep Learning, chapter 4](https://www.deeplearningbook.org/contents/numerical.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/10-logs-and-softmax.md) · [Previous: Distributions and statistics](../03-mathematics/09-distributions-and-statistics.md) · [Next: Entropy, cross-entropy and KL](../03-mathematics/11-entropy-and-kl.md)
<!-- /nav -->
