<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/01-functions-and-graphs.md) · [Previous: Pandas and plots](../02-python/09-pandas-and-plots.md) · [Next: Vectors: representing meaning with numbers](../03-mathematics/02-vectors.md)
<!-- /nav -->

# Functions and graphs: the language of models

## What you will learn

- Why we say a model is a function, and what that means.
- Reading a graph: slope, intercept, peak and valley.
- The five functions that return in every coming module.

## The problem

You hear that a model has "a billion parameters" and it sounds like magic. In the end it is a machine that takes numbers and gives numbers. If you understand how a model with two parameters behaves, you can understand the same idea with a billion. A graph is the fastest way to that understanding, because you see all of the behaviour at a glance.

## An everyday example

A taxi fare starts at 5 riyals when you get in, then adds 2 riyals per kilometre. Ask about any distance and you get one definite price. This is a **function**: one output for each input. The 5 is the starting point, and the 2 is how fast the price rises. If the company changes either number, all fares change, while the way of calculating stays the same.

## The idea in a picture

```mermaid
flowchart LR
    X["Input x<br/>distance: 10"] --> F["f(x) = 2x + 5"]
    W["Parameters<br/>w = 2, b = 5"] -.-> F
    F --> Y["Output y<br/>price: 25"]
```

## Explanation

We write $y = f(x)$ and read it as "$y$ depends on $x$". In the taxi example, $f(x) = 2x + 5$.

**The slope** is how much $y$ changes when $x$ increases by 1. Here it is 2. A positive slope means a rising line, a negative one a falling line, and zero a flat line. **The intercept** is the value of $y$ when $x = 0$, which is 5 here. In machine learning we call them the **weight** $w$ and the **bias** $b$.

**A model is a function with parameters.** We sometimes write $f(x; w, b)$. The input $x$ comes from the data, and training chooses the parameters. This is the essential difference: during **use**, the parameters are fixed and $x$ changes. During **training**, the data is fixed and the parameters change.

You will keep meeting these five functions:

| Function | Shape | Where it appears |
|---|---|---|
| $wx + b$ | a straight line | every linear layer |
| $x^2$ | a bowl with one bottom | regression loss |
| $\max(0, x)$ | zero, then a rising line | ReLU activation |
| $\frac{1}{1+e^{-x}}$ | an S between 0 and 1 | turning a number into a probability |
| $e^x$ | fast growth, always positive | Softmax |

**Why is a straight line not enough?** Put a line inside a line and you get another line: $3(2x+5)+1 = 6x+16$. So stacking a hundred linear layers gives you nothing more than one layer. Bent functions such as ReLU between the layers are what let a network draw complicated shapes.

**The bottom is the goal.** When we plot the loss against one weight, we usually get a curve with a bottom. The weight at that bottom is the best one. Everything you will learn next about derivatives and gradients is a way to reach that bottom without seeing the whole graph.

## Try it in code

We compute the loss curve of the model $y = wx$ on three examples and look for the bottom by trying many values:

```python
import numpy as np
import matplotlib.pyplot as plt

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.1, 3.9, 6.2])

weights = np.linspace(0, 4, 401)                       # 401 values from 0 to 4
losses = [np.mean((w * x - y) ** 2) for w in weights]
best = weights[np.argmin(losses)]

plt.plot(weights, losses)
plt.axvline(best, linestyle="--")
plt.xlabel("weight"); plt.ylabel("loss")
plt.savefig("loss-curve.png")

for w in (0, 1, 2, 3, 4):
    print(w, round(losses[w * 100], 3))
print("best weight:", round(best, 2), "loss:", round(min(losses), 4))
```

```text
0 19.353
1 5.02
2 0.02
3 4.353
4 18.02
best weight: 2.04 loss: 0.0141
```

The loss is symmetric around the bottom and grows as we move away in either direction. Here we tried 401 values for one weight. With two weights we would need $401^2$ trials, and with ten the number is beyond any computer. That is why we need something smarter than trying values: the **derivative**.

## Common mistakes

- **Mixing up inputs and parameters.** The input comes from the data, and the model learns the parameter.
- **Assuming the line continues outside the observed range.** House prices do not rise forever with the number of rooms.
- **Reading a graph without looking at the axis numbers.** A curve may look very steep while moving only between 0.50 and 0.51.
- **Being afraid of symbols.** Every equation here is a short sentence. Read it aloud in words first.

## Exercises

**1.** A line passes through $(0, 3)$ and $(2, 11)$. What are its weight and bias?

<details>
<summary>Solution</summary>

The bias is 3, the value of $y$ at zero. The slope is $(11-3)/(2-0) = 4$. So the function is $y = 4x + 3$.

</details>

**2.** Compute $\max(0, x)$ for $-3$, $0$ and $5$. What happens to negative information?

<details>
<summary>Solution</summary>

The results are 0, 0 and 5. All negative values become zero, so the next layer cannot tell $-3$ from $-100$.

</details>

**3.** Simplify $f(g(x))$ when $g(x) = 4x - 1$ and $f(x) = 0.5x + 2$. What does this tell you about consecutive linear layers?

<details>
<summary>Solution</summary>

$0.5(4x-1)+2 = 2x + 1.5$, a single line. Consecutive linear layers with no activation function equal one layer.

</details>

## Summary

- A function gives one output per input, and a model is a function with parameters.
- The weight is the slope, and the bias is the intercept.
- Non-linear functions are the source of a network's power.
- Training is a search for the bottom of the loss curve.

## References

1. Deisenroth, Faisal, Ong, [Mathematics for Machine Learning](https://mml-book.github.io/)
2. 3Blue1Brown, [Essence of calculus](https://www.3blue1brown.com/topics/calculus)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/01-functions-and-graphs.md) · [Previous: Pandas and plots](../02-python/09-pandas-and-plots.md) · [Next: Vectors: representing meaning with numbers](../03-mathematics/02-vectors.md)
<!-- /nav -->
