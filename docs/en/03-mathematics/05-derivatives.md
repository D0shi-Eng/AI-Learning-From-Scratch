<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/05-derivatives.md) · [Previous: Linear transformations](../03-mathematics/04-linear-systems.md) · [Next: Gradients and the chain rule](../03-mathematics/06-gradients-and-chain-rule.md)
<!-- /nav -->

# Derivatives: measuring the effect of change

## What you will learn

- The derivative in simple terms: how much does the output change if you nudge the input?
- Computing it in three ways: by trying, by rules, and in code.
- Using it to know which way to move a weight.

## The problem

You have a model with a weight of 3 and a loss of 9. Should you raise the weight or lower it, and by how much? In the first lesson we tried 401 values, which is impossible with millions of weights. We want to stand where we are and look only at the ground under our feet: does it slope, and which way?

## An everyday example

You are driving and look at the distance counter: it showed 100 kilometres, and an hour later 160. Your average speed was 60. The speedometer tells you something more precise: your speed **now**, at this moment. Distance is a function of time, and speed is its derivative. The shorter the interval you measure over, the closer the average comes to the speedometer.

## The idea in a picture

```mermaid
flowchart LR
    D["Derivative at the current weight"] -->|"positive"| L["Lower the weight"]
    D -->|"negative"| R["Raise the weight"]
    D -->|"zero"| S["Flat ground: bottom or top"]
```

## Explanation

**The definition by trying.** Move $x$ by a small amount $h$, see how much the output changed, and divide:

$$f'(x) \approx \frac{f(x+h) - f(x)}{h}$$

The smaller $h$ is, the closer the value gets to the true derivative. We read $f'(x)$ as "the derivative of $f$ at $x$", and it is also written $\frac{df}{dx}$. Geometrically it is the **slope** of the curve at that point.

**What does the number say?** If the derivative is 6, raising $x$ by 0.01 raises the output by about 0.06. The sign tells you the direction and the size tells you the sensitivity. A weight with derivative 0.0001 barely affects the loss right now, and one with derivative 50 affects it strongly.

**Ready-made rules** save you from trying. These are enough for most of the course:

| Function | Derivative | In words |
|---|---|---|
| $c$ | $0$ | a constant does not change |
| $wx + b$ | $w$ | a line's slope is constant |
| $x^2$ | $2x$ | the slope grows away from zero |
| $x^n$ | $n x^{n-1}$ | the general rule |
| $e^x$ | $e^x$ | it is its own derivative |
| $\ln x$ | $1/x$ | the slope shrinks as x grows |
| $\max(0,x)$ | 0 or 1 | off or on |

The derivative of a sum is the sum of the derivatives, and a constant factor stays. So the derivative of $3x^2 + 5x$ is $6x + 5$.

**The bottom.** At the lowest point of a curve the ground is flat and the derivative is zero. But a peak is flat too, and so are some points in between. A zero derivative therefore means "stop and look" and not always "you have arrived".

**Why do we move against the sign?** A positive derivative means that raising the weight raises the loss. We want to lower the loss, so we lower the weight. This is where the minus sign comes from in the training line you saw in the variables lesson.

## Work it out by hand

Find the derivative of $f(x) = x^2$ at $x = 3$ by trying:

| $h$ | $f(3+h)$ | $\frac{f(3+h)-9}{h}$ |
|---|---|---|
| 1 | 16 | 7 |
| 0.1 | 9.61 | 6.1 |
| 0.01 | 9.0601 | 6.01 |

The values approach 6, and the rule says $2x = 2 \times 3 = 6$. The two methods agree.

## Try it in code

The first method is called the **numerical derivative**. We use it to verify any derivative we compute by rule, taking both sides of the point because that is more accurate:

```python
import math

def slope(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

cases = [
    ("x^2",      lambda x: x ** 2,            lambda x: 2 * x),
    ("3x^2+5x",  lambda x: 3 * x**2 + 5 * x,  lambda x: 6 * x + 5),
    ("exp",      math.exp,                    math.exp),
    ("ln",       math.log,                    lambda x: 1 / x),
]
for name, f, rule in cases:
    print(f"{name:8} numeric={slope(f, 3):8.4f} rule={rule(3):8.4f}")
```

```text
x^2      numeric=  6.0000 rule=  6.0000
3x^2+5x  numeric= 23.0000 rule= 23.0000
exp      numeric= 20.0855 rule= 20.0855
ln       numeric=  0.3333 rule=  0.3333
```

Now we use the derivative to find the direction. The model is $y = wx$ and the example is $x = 2$ with answer $10$, so the best weight is 5:

```python
loss = lambda w: (w * 2 - 10) ** 2
for w in (3, 5, 8):
    d = slope(loss, w)
    advice = "stop" if abs(d) < 1e-6 else "lower w" if d > 0 else "raise w"
    print(f"w={w} loss={loss(w):5.1f} derivative={d:6.1f} -> {advice}")
```

```text
w=3 loss= 16.0 derivative= -16.0 -> raise w
w=5 loss=  0.0 derivative=   0.0 -> stop
w=8 loss= 36.0 derivative=  24.0 -> lower w
```

Without being told that the answer is 5, the program knew at 3 that it must go up and at 8 that it must go down.

## Common mistakes

- **Mixing up a function's value and its derivative.** The loss may be large while the derivative is zero, and the reverse.
- **Choosing a tiny $h$** such as $10^{-16}$. The difference is lost in rounding and you get zero. The value $10^{-5}$ works well.
- **Using the numerical derivative for training.** It needs two runs of the model per weight. It is good only for checking.
- **Thinking the derivative describes the whole curve.** It holds at one point and close around it, which is why we take small steps.

## Exercises

**1.** What is the derivative of $f(x) = 4x^2 - 8x + 1$, and at which $x$ is the bottom?

<details>
<summary>Solution</summary>

$f'(x) = 8x - 8$. It is zero at $x = 1$, which is a bottom because the curve opens upwards.

</details>

**2.** The loss is 2.50 and one weight has derivative $-4$. Estimate the loss if you raise that weight by 0.01.

<details>
<summary>Solution</summary>

The change is about $-4 \times 0.01 = -0.04$, so the loss becomes about 2.46.

</details>

**3.** A ReLU neuron has input $-2$. What is its derivative, and what does that mean for its learning?

<details>
<summary>Solution</summary>

Zero. Changing the input slightly does not change the output, so the neuron learns nothing from this example. If its input is negative for every example it stops learning altogether, and is called a dead ReLU.

</details>

## Summary

- The derivative is the output's sensitivity to a small change in the input.
- Its sign gives the direction, and its size gives the strength of the effect.
- We move against its sign to reduce the loss.
- Check your rules with the numerical derivative.

## References

1. 3Blue1Brown, [Essence of calculus](https://www.3blue1brown.com/topics/calculus)
2. Khan Academy, [Differential Calculus](https://www.khanacademy.org/math/differential-calculus)
3. Deisenroth, Faisal, Ong, [Mathematics for Machine Learning](https://mml-book.github.io/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/03-mathematics/05-derivatives.md) · [Previous: Linear transformations](../03-mathematics/04-linear-systems.md) · [Next: Gradients and the chain rule](../03-mathematics/06-gradients-and-chain-rule.md)
<!-- /nav -->
