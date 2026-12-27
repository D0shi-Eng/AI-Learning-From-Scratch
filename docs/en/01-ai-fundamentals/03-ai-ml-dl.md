<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/03-ai-ml-dl.md) · [Previous: The story of AI from 1950 to today](../01-ai-fundamentals/02-history-of-ai.md) · [Next: How do machines learn? Types of learning](../01-ai-fundamentals/04-types-of-learning.md)
<!-- /nav -->

# AI, ML, DL and GenAI: what is the difference?

## What you will learn

- How these terms relate to each other, and why people mix them up.
- When traditional machine learning is enough, and when you need deep learning.
- Why a linear model cannot solve a tiny problem that a neural network can.

## The problem

A job advert asks for an "expert in AI, ML, DL and GenAI". A colleague says all four are the same thing. Then your company buys a text-generation tool to forecast sales, because nobody explained the difference. Mixing up these terms costs money and time, and clearing them up takes ten minutes.

## An everyday example

Think of the word "vehicle". A car is a vehicle, an electric car is a car, and a self-driving electric car is a kind of electric car. Each term is narrower than the one before. If you say "I bought a vehicle" you are correct but vague, since it could be a motorcycle.

Artificial intelligence is the "vehicle", and each term after it narrows the circle.

## The idea in a picture

```mermaid
flowchart TB
    AI["Artificial intelligence, AI<br/>systems that do mental tasks"] --> ML["Machine learning, ML<br/>learns from data"]
    AI --> O["Other methods<br/>rules, search, planning"]
    ML --> DL["Deep learning, DL<br/>neural networks with many layers"]
    ML --> T["Traditional learning<br/>decision trees, regression"]
    DL --> G["Modern generative AI<br/>produces text, images, audio"]
    DL --> P["Recognition and prediction<br/>image classification, speech recognition"]
```

## Explanation

**Artificial intelligence (AI)** is the umbrella: any system that does a task we associate with intelligence, whether it learned or follows rules.

**Machine learning (ML)** is a branch in which systems improve at a task through data. The programmer does not write the rule. They write the method for finding it.

**Deep learning (DL)** is a branch of machine learning that uses neural networks with layers stacked one after another. "Deep" describes the number of layers, not the depth of understanding. Its main advantage is that it extracts features by itself. In traditional methods a person decides what to measure in an image. In deep learning the first layers learn edges, and later layers combine them into more complex shapes [1].

**Generative AI** describes the output: a system that produces new content instead of a label or a number. Today's famous generative models are built on deep learning, but the idea of generating is older. The 144-weight model in the [quick tour](../quick-tour/labs.md) generates sentences and has no deep layers.

**Which one should I choose?** Let your data decide:

| Your situation | A good starting point |
|---|---|
| The rule is known and exact | An ordinary program with no learning |
| A table with hundreds or thousands of rows | Traditional machine learning, such as decision trees |
| Images, audio or text | Deep learning, preferably starting from a pretrained model |
| You want to write or summarise text, or create an image | A generative model |

On medium-sized tables, a comparison study published in 2022 found that tree-based models still outperform deep learning [2]. The newest tool is not always the right one.

**Why did deep learning spread after 2012?** The idea is old, but three things came together: large datasets, fast graphics cards and better training methods. In 2012 a network called AlexNet won the ImageNet image classification contest by a wide margin [3], and the whole field changed direction.

## Try it in code

Why do we need layers? Take a small problem called XOR: two switches control the same lamp, and it lights up when **exactly one** of them is on.

First we look for a model with no layers, meaning two weights and a bias. We try a wide grid of possible values and keep the best result:

```python
from itertools import product

cases = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
values = [v / 2 for v in range(-10, 11)]              # from -5 to 5

def neuron(inputs, w1, w2, b):
    return int(w1 * inputs[0] + w2 * inputs[1] + b > 0)

best = max(
    sum(neuron(x, *weights) == y for x, y in cases)
    for weights in product(values, repeat=3)
)
print("tried", len(values) ** 3, "models, best score", best, "of 4")
```

```text
tried 9261 models, best score 3 of 4
```

We tried thousands of models and none solved all four cases. The reason is geometric: this model draws one straight line, and no straight line separates the two lit cases from the two unlit ones. Now add a layer with two neurons:

```python
def two_layers(x):
    at_least_one = neuron(x, 1, 1, -0.5)
    both = neuron(x, 1, 1, -1.5)
    return neuron((at_least_one, both), 1, -1, -0.5)   # at least one, but not both

print([two_layers(x) for x, _ in cases], "expected", [y for _, y in cases])
```

```text
[0, 1, 1, 0] expected [0, 1, 1, 0]
```

The first layer formed two simple concepts and the second combined them. That is the idea behind depth: simple concepts become building blocks for more complex ones. Here we wrote the weights by hand. In the neural networks module you will make the network learn them.

## Common mistakes

- **Using the words as synonyms.** All deep learning is machine learning, but not the other way round.
- **Jumping straight to deep learning.** Start with a simple model as a baseline, then ask whether the improvement is worth the cost.
- **Using a language model for everything.** Adding up the columns of a table is a job for an ordinary program, which is faster, more accurate and cheaper.
- **"Deep means it understands deeply."** The word refers only to layers.

## Exercises

**1.** Order these from broadest to narrowest: machine learning, artificial intelligence, convolutional networks, deep learning.

<details>
<summary>Solution</summary>

Artificial intelligence, machine learning, deep learning, and then convolutional networks, which are one kind of deep network.

</details>

**2.** You have a table of 3,000 customers and 12 columns, and you want to predict who will cancel. Where do you start?

<details>
<summary>Solution</summary>

With a traditional model such as logistic regression or a decision tree. The data is a small table, and a simple model is faster and easier to explain. If that is not enough, try random forests before neural networks.

</details>

**3.** Change the code to solve AND: the lamp lights up only when both switches are on. Is one neuron enough?

<details>
<summary>Solution</summary>

Yes. Set the answers to 0, 0, 0 and 1, and you will find models that score 4 of 4, for example weights 1 and 1 with bias -1.5. A straight line can separate the last case from the others.

</details>

## Summary

- AI is the umbrella, ML learns from data, DL uses networks with many layers, and GenAI produces content.
- Choose a tool by the kind of data you have, not by how famous the tool is.
- Layers let complex concepts be built from simple ones, and XOR is the smallest proof of that.

## References

1. LeCun, Bengio and Hinton (2015), [Deep learning](https://doi.org/10.1038/nature14539), Nature.
2. Grinsztajn et al. (2022), [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815)
3. Krizhevsky et al. (2012), [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html).

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/03-ai-ml-dl.md) · [Previous: The story of AI from 1950 to today](../01-ai-fundamentals/02-history-of-ai.md) · [Next: How do machines learn? Types of learning](../01-ai-fundamentals/04-types-of-learning.md)
<!-- /nav -->
