<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/07-classes.md) · [Previous: Files and error handling](../02-python/06-files-and-errors.md) · [Next: NumPy: computing with arrays](../02-python/08-numpy.md)
<!-- /nav -->

# Classes and objects

## What you will learn

- What a class and an object are, and when you need them.
- The meaning of `__init__`, `self` and `__call__`.
- Building a neuron that keeps its weights and learns, in the same shape PyTorch uses.

## The problem

A function forgets everything when it ends, but a model must remember its weights from one step to the next. You could pass the weights to every function and take them back, but a model with a hundred layers would need hundreds of variables. We want to gather the data and the functions that work on it into one thing with a name.

## An everyday example

The plan of a house is not a house, but you can build ten houses from it. Each house has its own colour and furniture, and they share one plan. The plan is the **class** and the house is the **object**. If you paint your house blue, your neighbour's does not change colour.

## The idea in a picture

```mermaid
flowchart TB
    C["Class Neuron<br/>the plan"] --> A["object a<br/>weight = 0.5"]
    C --> B["object b<br/>weight = 2.0"]
    A --> P["a(3) = 1.5"]
    B --> Q["b(3) = 6.0"]
```

## Explanation

```python
class Neuron:
    def __init__(self, weight, bias=0.0):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        return self.weight * x + self.bias

a = Neuron(0.5)
b = Neuron(2.0)
print(a(3), b(3))
a.weight = 10
print(a(3), b(3))
```

```text
1.5 6.0
30.0 6.0
```

Let us read the parts one by one:

| Part | Meaning |
|---|---|
| `class Neuron` | Defines the plan. Class names start with a capital letter |
| `__init__` | Runs automatically when the object is created and prepares its data |
| `self` | The object itself. `self.weight` is the weight of this particular neuron |
| `__call__` | Lets the object be called like a function: `a(3)` |

You do not write `self` when calling, because it is passed automatically. When you write `a(3)`, Python runs `Neuron.__call__(a, 3)`, so `self` becomes `a`. Notice in the output that changing the weight of `a` did not affect `b`.

**Inheritance.** A class can take everything another class has and then add to it. In PyTorch you will write `class MyModel(nn.Module)`, which means: take all the abilities of `nn.Module`, such as collecting the weights and moving them to the graphics card, and add my model to them.

**You have been using objects since the first lesson.** Text is an object with methods such as `text.split()`, a list is an object with `items.append()`, and a file path is an object with `path.read_text()`. The dot means "belonging to this object": either data such as `neuron.weight` or a method that works on it such as `neuron.learn(...)`. A method is a function defined inside a class, and nothing more.

You do not need to master everything about classes to continue the course. It is enough to read a simple class and know where its data is stored, where it is used, and what changes it.

**When should you use a class?** When you have **state** that must survive between calls, such as weights or a step counter. If there is no state, a function is simpler and better. Many beginners write classes they do not need.

## Try it in code

Now we add a way to learn. The neuron sees an example, computes its error, and changes its weight and bias. We want it to discover the rule $y = 2x + 1$ from examples alone:

```python
class LearningNeuron(Neuron):
    def learn(self, x, target, rate):
        error = self(x) - target
        self.weight -= rate * 2 * error * x
        self.bias -= rate * 2 * error
        return error ** 2

neuron = LearningNeuron(weight=0.0)
data = [(0, 1), (1, 3), (2, 5), (3, 7)]

for epoch in range(1, 201):
    loss = sum(neuron.learn(x, y, rate=0.05) for x, y in data) / len(data)
    if epoch in (1, 10, 50, 200):
        print(f"epoch={epoch:3} loss={loss:.6f} weight={neuron.weight:.3f} bias={neuron.bias:.3f}")

print(round(neuron(10), 2))
```

```text
epoch=  1 loss=8.542865 weight=1.972 bias=1.085
epoch= 10 loss=0.000306 weight=1.992 bias=1.025
epoch= 50 loss=0.000000 weight=2.000 bias=1.000
epoch=200 loss=0.000000 weight=2.000 bias=1.000
21.0
```

The weight approached 2 and the bias approached 1, and we never wrote either value anywhere. Then we asked about 10, which it had not seen, and it answered with about 21. The class `LearningNeuron` inherited `__init__` and `__call__` from `Neuron` and did not repeat them.

The multiplication by 2 and by `x` comes from the derivative of the squared error, which you will fully understand in the mathematics module. What matters now is the shape: an object that carries its weights, predicts when called, and learns from its error.

## Common mistakes

- **Forgetting `self`** in the definition, which gives `takes 1 positional argument but 2 were given`.
- **Writing `weight = 5` instead of `self.weight = 5`.** The first is a local variable that disappears when the function ends.
- **Putting a list at class level**, outside `__init__`. It becomes shared by every object.
- **A class with only `__init__` and one method that keeps no state.** Write a function.

## Exercises

**1.** Add a counter to `Neuron` that records how many times it was called.

<details>
<summary>Solution</summary>

In `__init__` write `self.calls = 0`, and at the start of `__call__` write `self.calls += 1`. The counter is state, which is a good reason to use a class.

</details>

**2.** A neuron with weight 0 and bias 0 sees the example $x=1, y=3$ with rate 0.05. Compute the new weight and bias.

<details>
<summary>Solution</summary>

The error is $0-3=-3$. The weight is $0 - 0.05\times2\times(-3)\times1 = 0.3$, and the bias is 0.3 as well. Both went up because the prediction was too small.

</details>

**3.** What happens if you set `rate=0.5`? Try it and explain.

<details>
<summary>Solution</summary>

The loss grows quickly instead of shrinking, and you may see an `OverflowError` or `nan`. The step is too large, so the neuron jumps over the solution each time and moves further away.

</details>

## Summary

- A class is a plan, and an object is an instance with its own data.
- `self` refers to the object, `__init__` prepares it, and `__call__` lets it be called.
- Use a class when state must persist, otherwise a function is simpler.
- A model is an object that carries its weights and changes them.

## References

1. Python Docs, [Classes](https://docs.python.org/3/tutorial/classes.html)
2. PyTorch Docs, [torch.nn.Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/02-python/07-classes.md) · [Previous: Files and error handling](../02-python/06-files-and-errors.md) · [Next: NumPy: computing with arrays](../02-python/08-numpy.md)
<!-- /nav -->
