<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/01-what-is-generative.md) · [Previous: How to choose a model](../11-llms/10-choosing-a-model.md) · [Next: Autoencoders and VAEs](../12-generative-ai/02-autoencoders.md)
<!-- /nav -->

# What does generating mean?

## What you will learn

- The difference between a discriminative model (it classifies) and a generative model (it creates).
- Generating means learning the data's distribution and then sampling from it.
- A complete example: a simple generative model that classifies digits and draws them.

## The problem

Almost everything we built up to module 08 answered the question "what is this?": is the image a cat? Which digit is written? But ChatGPT and Midjourney answer a different question: "make something new that resembles what you saw". To make a new image of a 3, it is not enough to know the difference between 3 and 8; you must know what a 3 looks like in all its detail and variety.

## An everyday example

An art critic tells Van Gogh paintings from others at a glance: noticing the brushstrokes is enough. But a painter imitating Van Gogh must know everything: colours, composition, subjects and strokes. Discrimination needs knowledge of the boundaries between classes, generation needs knowledge of each class from the inside.

## The idea in a picture

```mermaid
flowchart LR
    subgraph D["Discriminative: P(y ∣ x)"]
        X1["Image"] --> Y1["\"this is a 3\""]
    end
    subgraph G["Generative: P(x) or P(x ∣ y)"]
        Y2["\"draw a 3\""] --> X2["A new image"]
    end
```

## Explanation

**The distribution.** Imagine all possible 8×8 images: their number is enormous, and most are noise. Images that look like handwritten digits are a tiny part of them. A generative model learns "where" this part lies: it gives high probability to images that look like digits and low probability to others, then samples from the high-probability regions.

**Discriminative versus generative.** Logistic regression in module 05 is a discriminative model: it learns $P(y \mid x)$ directly. Naive Bayes is generative: for each class it learns $P(x \mid y)$, what images of that class look like, then classifies with Bayes' rule. Because it knows $P(x \mid y)$, it can draw new images of each class. Discriminative models are usually more accurate at classifying, because they focus only on the boundaries.

**The difficulty.** Naive Bayes assumes each pixel is independent of the others. This is false: neighbouring pixels along a pen stroke are linked. So its samples are blurry and scattered. The whole history of generative models is an attempt to represent these complex dependencies: autoencoders, GANs, diffusion models, and transformers that generate token after token. We go through them in this module's lessons.

**How do we measure generation?** It is harder than measuring classification, because there is no single "correct answer". We ask: do the samples resemble real data? Are they varied or repeating the same thing? Are they new or copies of the training data? In this module we use simple measures: a classifier judging the samples, and the distance to the nearest real image.

## Work it out by hand

A 4-pixel image, each pixel black or white: $2^4 = 16$ possible images. At 8×8: $2^{64} \approx 1.8 \times 10^{19}$ images. With 17 grey levels per pixel as in our data: $17^{64} \approx 5.6 \times 10^{78}$, close to the number of atoms in the observable universe. The possibilities cannot be counted; their structure must be learned.

## Try it in code

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X / 16, y, test_size=0.3, random_state=0)
generative = GaussianNB().fit(X_train, y_train)
discriminative = LogisticRegression(max_iter=3000).fit(X_train, y_train)
print(f"accuracy: generative (naive Bayes) {generative.score(X_test, y_test):.2f}, discriminative (logistic) {discriminative.score(X_test, y_test):.2f}")

def show(image):
    for row in image.reshape(8, 8):
        print("   " + "".join(" .:-=+*#@"[int(np.clip(v, 0, 1) * 8.99)] for v in row))

mean, variance = generative.theta_[3], generative.var_[3]           # what the model learned about the digit 3
print("the average 3 it learned:")
show(mean)
rng = np.random.default_rng(0)
sample = rng.normal(mean, np.sqrt(variance))                         # each pixel drawn on its own
print("a new 3 sampled pixel by pixel:")
show(sample)
print("a real 3 from the data:")
show(X_train[y_train == 3][0])
print("the logistic model judges the sample a 3:", discriminative.predict([np.clip(sample, 0, 1)])[0] == 3)
print(f"possible 8x8 images with 17 grey levels: {17.0 ** 64:.1e}")
```

```text
accuracy: generative (naive Bayes) 0.82, discriminative (logistic) 0.96
the average 3 it learned:
     =@@=
    :#=**
    ...*+
      +@-
      -**.
       :*-
     =-=#-
     +@#=
a new 3 sampled pixel by pixel:
     *@#+.
     ++.*
     :=*@
      :#-
      =++:
    .-.-*#
    :+ =@
     :##.-
a real 3 from the data:
     -@*
     @*@=
     .+@-
      #@@
      .:#=
    :#  +@
    :@--##
     -@@@:
the logistic model judges the sample a 3: True
possible 8x8 images with 17 grey levels: 5.6e+78
```

The generative model is clearly weaker at classifying than the discriminative one, but it can do what the other cannot: draw. The average 3 it learned is clear, but the new sample is scattered, because each pixel was drawn independently of its neighbours, so nothing ties the dots into one stroke. Still, the discriminative classifier recognises it as a 3. The next lessons build models that learn the dependencies between pixels.

## Common mistakes

- **Thinking a generative model memorises and copies images.** New samples are the goal; copying is a failure.
- **Measuring generation by training loss alone.** Look at the samples and measure their variety and quality.
- **Assuming independence of linked variables.** It gives scattered samples.
- **Using a generative model where classification is enough.** Discriminative is simpler and more accurate.
- **Forgetting that generation repeats the data's biases.** What is rare in the data is rare in the samples.

## Exercises

**1.** How many 3×3 images are possible if each pixel is black or white?

<details>
<summary>Solution</summary>

$2^9 = 512$.

</details>

**2.** What does naive Bayes learn about each class?

<details>
<summary>Solution</summary>

The mean and variance of each pixel in that class's images, assuming the pixels are independent.

</details>

**3.** Why is a discriminative model usually more accurate at classification?

<details>
<summary>Solution</summary>

Because it uses all its capacity to learn the boundaries between classes, instead of every detail of every class.

</details>

## Summary

- Discriminative learns $P(y \mid x)$, generative learns $P(x)$ or $P(x \mid y)$.
- Generating = learning the distribution and sampling from it.
- The difficulty is representing the dependencies between parts of the data.
- We measured: naive Bayes draws scattered digits and classifies worse.

## References

1. Ng & Jordan (2001), [On Discriminative vs. Generative Classifiers: A comparison of logistic regression and naive Bayes](https://papers.nips.cc/paper/2020-on-discriminative-vs-generative-classifiers-a-comparison-of-logistic-regression-and-naive-bayes)
2. Goodfellow, Bengio & Courville (2016), [Deep Learning, chapter 20: Deep Generative Models](https://www.deeplearningbook.org/contents/generative_models.html)
3. Bond-Taylor et al. (2021), [Deep Generative Modelling: A Comparative Review](https://arxiv.org/abs/2103.04922)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/12-generative-ai/01-what-is-generative.md) · [Previous: How to choose a model](../11-llms/10-choosing-a-model.md) · [Next: Autoencoders and VAEs](../12-generative-ai/02-autoencoders.md)
<!-- /nav -->
