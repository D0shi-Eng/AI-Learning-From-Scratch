<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/01-the-neuron.md) · [Previous: Model selection and tuning](../05-machine-learning/11-model-selection.md) · [Next: Activation functions](../06-neural-networks/02-activations.md)
<!-- /nav -->

# The artificial neuron

## What you will learn

- Taking an artificial neuron apart, piece by piece.
- Training your first neuron with a rule more than sixty years old.
- The small problem that held the field back for years: XOR.

## The problem

You hear that huge models have billions of "neurons" and picture something mysterious and brain-like. The truth is far simpler: an artificial neuron is a calculation you can write in one line, and you already wrote it in the logistic regression lesson. Understand that line and you understand the building block of everything to come.

## An everyday example

You are deciding whether to go for a walk. You look at three things: the weather is nice (+3), your friend is free (+2), and you have late work (−4). You also have a general tendency to be lazy (−1). If the total is positive, you go. The numbers are **weights**: how much each reason matters and in which direction. The laziness is the **bias**: what you lean towards before looking at any reason.

## The idea in a picture

```mermaid
flowchart LR
    X1["x₁"] -->|"w₁"| S(("Σ"))
    X2["x₂"] -->|"w₂"| S
    X3["x₃"] -->|"w₃"| S
    B["b"] --> S
    S -->|"z"| F["Activation f"]
    F --> Y["Output a"]
```

## Explanation

**A neuron has two steps:**

$$z = w_1x_1 + w_2x_2 + \dots + b \qquad a = f(z)$$

The first is a dot product plus a bias, and the second is an activation function. If $f$ is the sigmoid, the neuron is exactly logistic regression. If $f$ does nothing, it is linear regression. We invented nothing new. We only named the piece so that we can combine many of them.

**What do the weights mean geometrically?** Remember that a dot product measures similarity. So the neuron asks: "How much does this input resemble the pattern stored in my weights?" A neuron whose weights form a diagonal line responds strongly to an image with a diagonal line. The points where $z = 0$ form a straight line dividing the inputs into two sides, and the bias shifts that line away from the origin.

**The first learning neuron.** In 1958 Frank Rosenblatt published the **perceptron**. Its rule is simple: go through the examples one by one, and if the answer is right, do nothing. If it is wrong, add the input to the weights or subtract it, depending on the direction of the error. It was proved that if a separating line exists, the rule finds one after a finite number of corrections.

**The problem one neuron cannot solve.** The XOR function gives 1 if its two inputs differ and 0 if they match. Draw the four points: no single straight line separates them. Minsky and Papert analysed these limits in a book in 1969, one of the reasons interest in the field cooled for years. The solution is to put neurons behind neurons, which is what you will build in this module.

**Is it like the brain?** The name was inspired by the living cell, which gathers signals and then fires. But a living cell is far more complex and works with time and chemistry. The comparison is a historical starting point and not an explanation of how models work.

## Work it out by hand

The weights are $(3, 2, -4)$ and the bias $-1$. The input: nice weather 1, friend not free 0, no work 0. So $z = 3 + 0 + 0 - 1 = 2$, which is positive, and we go. If late work appears: $z = 3 - 4 - 1 = -2$, and we stay.

## Try it in code

```python
import numpy as np

def neuron(x, w, b):
    return int(np.dot(w, x) + b > 0)

w, b = np.array([3, 2, -4]), -1
print("walk?", neuron([1, 0, 0], w, b), neuron([1, 0, 1], w, b))

inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
tasks = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "XOR": [0, 1, 1, 0]}

def perceptron(X, y, rounds=100):
    w, b = np.zeros(2), 0.0
    for n in range(1, rounds + 1):
        mistakes = 0
        for x, target in zip(X, y):
            error = target - neuron(x, w, b)
            w, b = w + error * x, b + error
            mistakes += abs(error)
        if mistakes == 0:
            return w, b, f"solved in round {n}"
    return w, b, f"still {mistakes} mistakes per round after {rounds}"

for name, y in tasks.items():
    w, b, note = perceptron(inputs, y)
    print(f"{name:3} w={w} b={b:4} {note}")
```

```text
walk? 1 0
AND w=[2. 1.] b=-2.0 solved in round 6
OR  w=[1. 1.] b= 0.0 solved in round 4
XOR w=[-1.  0.] b= 1.0 still 4 mistakes per round after 100
```

The rule found weights for AND and OR by itself. It found none for XOR, because none exist, however long you train. But look what happens if we combine neurons by hand: XOR means "OR but not AND".

```python
def xor(x):
    either = neuron(x, [1, 1], -0.5)        # OR
    both = neuron(x, [1, 1], -1.5)          # AND
    return neuron([either, both], [1, -1], -0.5)

print([xor(x) for x in inputs])
```

```text
[0, 1, 1, 0]
```

Three neurons in two layers solved what one neuron could not. The remaining question is how a network finds such weights by itself. The answer is in the backpropagation lesson.

## Common mistakes

- **Forgetting the bias.** Without it the separating line always passes through the origin.
- **Reading a neuron as "understanding" something.** It measures similarity to a pattern.
- **Thinking longer training solves everything.** If the required shape is beyond the model, it will never get there.

## Exercises

**1.** A neuron has weights $(2, -1)$ and bias 0.5. What does it output for $(1, 3)$ with a function that gives 1 for positive and 0 otherwise?

<details>
<summary>Solution</summary>

$z = 2 - 3 + 0.5 = -0.5$, so the output is 0.

</details>

**2.** Write the weights of a neuron that computes NAND (the opposite of AND).

<details>
<summary>Solution</summary>

$w = (-1, -1)$ and $b = 1.5$. Only the input $(1,1)$ gives a negative value: $-0.5$.

</details>

**3.** How many parameters does a neuron that receives a 28×28 image learn?

<details>
<summary>Solution</summary>

$784$ weights and one bias: 785.

</details>

## Summary

- A neuron is a weighted sum plus a bias, followed by an activation function.
- The weights are a pattern the neuron compares the input with.
- One neuron separates only with a straight line, so it cannot solve XOR.
- Several neurons in layers can.

## References

1. Rosenblatt (1958), [The perceptron: A probabilistic model for information storage and organization in the brain](https://doi.org/10.1037/h0042519)
2. Nielsen, [Neural Networks and Deep Learning, chapter 1](http://neuralnetworksanddeeplearning.com/chap1.html)
3. 3Blue1Brown, [But what is a neural network?](https://www.3blue1brown.com/lessons/neural-networks)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/06-neural-networks/01-the-neuron.md) · [Previous: Model selection and tuning](../05-machine-learning/11-model-selection.md) · [Next: Activation functions](../06-neural-networks/02-activations.md)
<!-- /nav -->
