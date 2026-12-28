<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/08-probability.md) · [Previous: Gradient descent](../03-mathematics/07-gradient-descent.md) · [Next: Distributions and statistics](../03-mathematics/09-distributions-and-statistics.md)
<!-- /nav -->

# Probability

## What you will learn

- The meaning of probability, conditional probability and independence.
- Bayes' rule, and why doctors and engineers get it wrong.
- Why a language model's output is a probability distribution and not a single word.

## The problem

A program tells you: "The disease test is 99% accurate, and your result is positive." Are you 99% likely to be ill? Most likely not, and the figure may be below 10%. Someone who does not understand why will build a fraud detector or a mail filter that bothers thousands of innocent people. Probability is the language of uncertainty, and all of machine learning is built on uncertainty.

## An everyday example

In the morning you see wet ground. Did it rain? In summer in Riyadh you would say "perhaps the garden sprinkler". In winter in London you would say "yes, probably". The evidence is the same and the conclusion differs, because **the chance of rain before seeing the evidence** differs. Your mind combines the evidence with what you already know, and Bayes' rule does this with numbers.

## The idea in a picture

```mermaid
flowchart LR
    A["10,000 people"] --> S["100 ill (1%)"]
    A --> H["9,900 healthy"]
    S --> SP["99 test positive"]
    S --> SN["1 tests negative"]
    H --> HP["495 false positives (5%)"]
    H --> HN["9,405 test negative"]
```

## Explanation

**A probability** is a number between 0 (impossible) and 1 (certain). The probabilities of all possible outcomes add up to 1. If the chance of rain is 0.3, the chance of no rain is 0.7.

**Conditional probability** $P(A \mid B)$ reads "the probability of $A$ given that $B$ happened". New information narrows the world: we look only at the cases where $B$ happened and ask how many of them have $A$.

$$P(A \mid B) = \frac{P(A \text{ and } B)}{P(B)}$$

**Direction matters a lot.** The probability that an animal has four legs given that it is a cat is very high. The probability that it is a cat given that it has four legs is small. Mixing up the two directions is the mistake behind the disease example.

**Independence.** Two events are independent if knowing one does not change the probability of the other, and only then do we simply multiply: two heads in a row have probability $0.5 \times 0.5 = 0.25$. The words of a sentence are never independent: after "good", the probability of "morning" rises sharply.

**Bayes' rule** reverses the direction:

$$P(\text{H} \mid \text{E}) = \frac{P(\text{E} \mid \text{H}) \, P(\text{H})}{P(\text{E})}$$

$H$ is the hypothesis and $E$ is the evidence. $P(H)$ is what you believed before the evidence (the **prior**), and $P(H \mid E)$ is what you should believe after it (the **posterior**).

**A language model is a calculator of conditional probabilities.** It computes the probability of every possible next word given the previous ones. The probability of a whole sentence is the product of these conditional probabilities, one after another:

$$P(w_1, w_2, w_3) = P(w_1) \cdot P(w_2 \mid w_1) \cdot P(w_3 \mid w_1, w_2)$$

Because the output is a distribution and not a word, a model can give you two different answers to the same question: we draw a sample from the distribution each time.

## Work it out by hand

The disease affects 1% of people. The test detects 99% of the ill and is wrong for 5% of the healthy. From the picture above, there are $99 + 495 = 594$ positive results, of whom only 99 are ill:

$$P(\text{ill} \mid \text{positive}) = \frac{99}{594} \approx 0.167$$

So five out of every six people with a positive result are healthy, because the healthy far outnumber the ill.

## Try it in code

```python
import random

def bayes(prior, hit, false_alarm):
    evidence = hit * prior + false_alarm * (1 - prior)
    return hit * prior / evidence

print("formula   :", round(bayes(0.01, 0.99, 0.05), 3))

rng = random.Random(0)
ill = positive = 0
for _ in range(500_000):
    sick = rng.random() < 0.01
    if rng.random() < (0.99 if sick else 0.05):
        positive += 1
        ill += sick
print("simulation:", round(ill / positive, 3))

for prior in (0.001, 0.01, 0.1, 0.5):
    print(f"prior={prior:<6} posterior={bayes(prior, 0.99, 0.05):.3f}")
```

```text
formula   : 0.167
simulation: 0.167
prior=0.001  posterior=0.019
prior=0.01   posterior=0.167
prior=0.1    posterior=0.688
prior=0.5    posterior=0.952
```

The formula matches a simulation of half a million people. Then look at the table: the same test means something completely different depending on how common the disease is. Now a tiny language model that counts pairs to compute $P(\text{next} \mid \text{current})$:

```python
from collections import Counter, defaultdict

text = "good morning sara . good morning omar . good night sara .".split()
follows = defaultdict(Counter)
for current, following in zip(text, text[1:]):
    follows[current][following] += 1

def probabilities(word):
    total = sum(follows[word].values())
    return {w: round(n / total, 2) for w, n in follows[word].items()}

print("after good   :", probabilities("good"))
print("after morning:", probabilities("morning"))
```

```text
after good   : {'morning': 0.67, 'night': 0.33}
after morning: {'sara': 0.5, 'omar': 0.5}
```

## Common mistakes

- **Mixing up $P(A \mid B)$ and $P(B \mid A)$.** Write in words which is known and which is wanted.
- **Ignoring the base rate**, as in the disease example.
- **Multiplying probabilities that are not independent.** The chance that two siblings both catch the flu is not the product of the two chances.
- **Believing the coin "owes" you heads** after five tails. The throws are independent and do not remember the past.

## Exercises

**1.** A bag has 3 red and 7 blue balls. You draw a red one and do not return it. What is the probability that the second is red?

<details>
<summary>Solution</summary>

$2/9 \approx 0.22$. The events are not independent, because the first draw changed what is in the bag.

</details>

**2.** 20% of mail is spam. The word "free" appears in 60% of spam and 5% of normal mail. A message contains it. What is the probability that it is spam?

<details>
<summary>Solution</summary>

$\frac{0.6 \times 0.2}{0.6 \times 0.2 + 0.05 \times 0.8} = \frac{0.12}{0.16} = 0.75$.

</details>

**3.** What does the small counting model give for the pair "good evening", and why is this a problem?

<details>
<summary>Solution</summary>

Zero, because it never saw it. Any sentence containing it then has probability zero even though it is correct. A simple cure is to add 1 to every count (smoothing), and a stronger one is a neural model that generalises from similar words.

</details>

## Summary

- Probabilities lie between 0 and 1 and add up to 1 over all outcomes.
- $P(A \mid B)$ differs from $P(B \mid A)$, and Bayes' rule links them.
- The base rate can outweigh a test's accuracy.
- A language model computes the probability of the next word given the ones before.

## References

1. Blitzstein & Hwang (2019), [Introduction to Probability](https://doi.org/10.1201/9780429428357)
2. Seeing Theory, [Basic Probability](https://seeing-theory.brown.edu/basic-probability/index.html)
3. 3Blue1Brown, [Bayes' theorem](https://www.3blue1brown.com/lessons/bayes-theorem)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/08-probability.md) · [Previous: Gradient descent](../03-mathematics/07-gradient-descent.md) · [Next: Distributions and statistics](../03-mathematics/09-distributions-and-statistics.md)
<!-- /nav -->
