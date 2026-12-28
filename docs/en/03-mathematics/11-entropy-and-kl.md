<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/11-entropy-and-kl.md) · [Previous: Logarithms and softmax](../03-mathematics/10-logs-and-softmax.md) · [Next: Where does data come from?](../04-data/01-where-data-comes-from.md)
<!-- /nav -->

# Entropy, cross-entropy and KL

## What you will learn

- Measuring surprise and uncertainty with a number.
- Why language models use cross-entropy, and how to read its value.
- What perplexity and KL mean, and where you will meet them.

## The problem

Two models predicted the correct word: one gave it probability 0.9 and the other 0.4. Both count as "correct" if it was their top choice, so accuracy cannot tell them apart. Yet the first is clearly better. A third model was wrong while 99% confident, which is worse than being wrong and unsure. We need a loss that rewards correct confidence and punishes wrong confidence.

## An everyday example

A friend says "the sun rose today". There is no surprise, so they told you nothing. Then they say "snow in Riyadh!". That is a big surprise and real information. The less likely an event, the greater the surprise. A good model is **rarely surprised** by real text, because it expects it.

## The idea in a picture

```mermaid
flowchart TB
    T["Real text"] --> Q["Probability of the correct word?"]
    M["Model"] --> Q
    Q -->|"p = 0.9"| L1["loss 0.11"]
    Q -->|"p = 0.4"| L2["loss 0.92"]
    Q -->|"p = 0.01"| L3["loss 4.61"]
```

## Explanation

**The surprise** of an event with probability $p$ is $-\log p$. If the event is certain, the surprise is zero, and as the probability approaches zero it grows without limit. The logarithm is there for a reason: the surprise of two independent events is the sum of their surprises.

**Entropy** is the average surprise of a whole distribution, which is how uncertain it is:

$$H(p) = -\sum_i p_i \log p_i$$

A fair coin has the greatest possible uncertainty for two outcomes, and a coin that always gives heads has zero entropy. With a base-2 logarithm the unit is the **bit**, and a fair coin has one bit. With base $e$ the unit is the **nat**, which is what training uses.

**Cross-entropy** measures the surprise of a model that expects $q$ when reality is $p$:

$$H(p, q) = -\sum_i p_i \log q_i$$

In classification we know the correct answer, so $p$ is one there and zero elsewhere, and the whole formula shrinks to $-\log q_{\text{correct}}$. So the loss is **minus the logarithm of the probability the model gave to the correct answer**. That sentence is the loss of every language model you will train.

**How do you read the number?** Before training, a model spreads its probability evenly over $V$ words, so its loss is $\log V$. With a vocabulary of 50,000 the expected start is about 10.8. If your training begins far above that, look for a mistake before continuing. This is the quickest check you can make.

**Perplexity** is $e^{\text{loss}}$, read like this: the model is as uncertain as if it were choosing evenly among that many words. A loss of 10.8 means uncertainty among 50 thousand words, and a loss of 3 means about 20. Do not compare it between two models that split text differently.

**KL divergence** is the extra surprise caused by the model's error: $D_{KL}(p \| q) = H(p, q) - H(p)$. It is never negative, and it is zero when the distributions match. It is not a true distance, because its direction matters. You will meet it in distillation, in VAEs and in preference tuning.

## Work it out by hand

The model gave the correct word probability 0.25. The loss is $-\ln(0.25) \approx 1.386$, and the perplexity is $e^{1.386} = 4$, as if choosing among four equal words. That makes sense, because $1/0.25 = 4$.

## Try it in code

```python
import numpy as np

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                                 # 0·log 0 is zero by definition
    return float((p * np.log2(1 / p)).sum())

for name, p in [("fair coin", [0.5, 0.5]), ("biased", [0.9, 0.1]), ("certain", [1, 0])]:
    print(f"{name:10} {entropy(p):.3f} bits")

for q in (0.9, 0.4, 0.25, 0.01):
    loss = -np.log(q)
    print(f"p(correct)={q:<5} loss={loss:.3f} perplexity={np.exp(loss):.1f}")

print("untrained, 50,000 words:", round(np.log(50_000), 2))

p, q = np.array([0.7, 0.2, 0.1]), np.array([0.4, 0.4, 0.2])
kl = lambda a, b: float((a * np.log(a / b)).sum())
print(f"KL(p,q)={kl(p, q):.3f} KL(q,p)={kl(q, p):.3f} KL(p,p)={kl(p, p):.3f}")
```

```text
fair coin  1.000 bits
biased     0.469 bits
certain    0.000 bits
p(correct)=0.9   loss=0.105 perplexity=1.1
p(correct)=0.4   loss=0.916 perplexity=2.5
p(correct)=0.25  loss=1.386 perplexity=4.0
p(correct)=0.01  loss=4.605 perplexity=100.0
untrained, 50,000 words: 10.82
KL(p,q)=0.184 KL(q,p)=0.192 KL(p,p)=0.000
```

Notice that KL differs in the two directions. Now we prove a beautiful fact that makes softmax and cross-entropy a perfect pair: the gradient of the loss with respect to the scores is simply **the probabilities minus the correct answer**:

```python
def loss(z, correct):
    return np.log(np.exp(z).sum()) - z[correct]       # equals -log softmax

z, correct = np.array([2.0, 1.0, -1.0]), 1
simple = np.exp(z) / np.exp(z).sum() - np.eye(3)[correct]
step = 1e-6 * np.eye(3)
numeric = [(loss(z + s, correct) - loss(z - s, correct)) / 2e-6 for s in step]
print(simple.round(4), np.round(numeric, 4))
```

```text
[ 0.7054 -0.7405  0.0351] [ 0.7054 -0.7405  0.0351]
```

The middle number is negative, so the correct answer's score will rise, while the other two will fall in proportion to how exaggerated each was.

## Common mistakes

- **Comparing the loss of two models with different vocabularies.** The number depends on how the text is split.
- **Mixing up units.** One nat is about 1.443 bits.
- **Thinking the loss should reach zero.** Language has more than one correct word, so the true uncertainty is not zero.
- **Passing probabilities to a function that expects raw scores.** It runs without an error and gives a wrong loss.

## Exercises

**1.** What is the entropy of a fair die in bits?

<details>
<summary>Solution</summary>

$\log_2 6 \approx 2.585$. When all outcomes are equally likely, the entropy is the logarithm of their number.

</details>

**2.** Your vocabulary has 128 symbols and training starts with a loss of 4.9. Is that normal? What if it starts at 30?

<details>
<summary>Solution</summary>

Yes, because $\ln 128 \approx 4.85$. A loss of 30 means the model is very confident in wrong answers before learning, usually because the initial weights are too large or the labels are wrong.

</details>

**3.** A model gave two correct words probabilities 0.5 and 0.125. Compute the average loss and the perplexity.

<details>
<summary>Solution</summary>

The losses are 0.693 and 2.079, the average is 1.386, and the perplexity is 4. Notice that this is the geometric mean of 2 and 8, not their ordinary mean of 5.

</details>

## Summary

- Surprise is minus the logarithm of the probability, and entropy is its average.
- A language model's loss is its surprise at the correct word.
- Before training, the loss is close to $\log V$.
- KL is the extra surprise, and its direction matters.

## References

1. Shannon (1948), [A Mathematical Theory of Communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)
2. Olah (2015), [Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/)
3. Goodfellow, Bengio, Courville, [Deep Learning, chapter 3](https://www.deeplearningbook.org/contents/prob.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/11-entropy-and-kl.md) · [Previous: Logarithms and softmax](../03-mathematics/10-logs-and-softmax.md) · [Next: Where does data come from?](../04-data/01-where-data-comes-from.md)
<!-- /nav -->
