<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/05-what-is-a-model.md) · [Previous: How do machines learn? Types of learning](../01-ai-fundamentals/04-types-of-learning.md) · [Next: The life of a model, from idea to use](../01-ai-fundamentals/06-model-lifecycle.md)
<!-- /nav -->

# What is a model, and what are parameters?

## What you will learn

- What the word "model" means, without the mystery.
- The difference between an input, a parameter and an output.
- What it means for a model to have "seven billion parameters".
- How to write and train a model in fewer than twenty lines.

You need no experience. If you have not installed Python yet, read the lesson and skip the code. The idea does not depend on it.

## The problem

Every day you hear sentences like "the company released a new model" and "the model has 70 billion parameters". They sound enormous, yet few people can answer two simple questions: where is this model, and what is inside it?

The short answer: **a model is an equation containing numbers that can be adjusted**. Training is the search for good values of those numbers. The file you download from the internet is mostly a list of them.

## An everyday example

You are about to order a ride and want to guess the price first. From earlier trips you noticed that the price has two parts:

- A fixed amount you pay as soon as the ride starts.
- An extra amount for each kilometre.

So your guess is: price = (price per kilometre × distance) + fixed amount.

That equation is a model. Distance is an input and changes with each trip. The price per kilometre and the fixed amount are **parameters**: two numbers you do not know, and which you work out from your past trips.

## The idea in a picture

```mermaid
flowchart TB
    X["Input<br/>distance x"] --> M["Model<br/>y = w × x + b"]
    W["Parameters<br/>w and b"] --> M
    M --> Y["Output<br/>predicted price"]
    Y --> E{"Compare with<br/>the real price"}
    E -->|"adjust the parameters"| W
```

The arrow going back to the parameters is training. When training ends we remove that arrow, the parameters stay fixed, and we use the model only to predict. That use is called **inference**.

## Explanation

Here is the equation in the symbols used by textbooks:

$$\hat{y} = w x + b$$

| Symbol | Name | In our example |
|---|---|---|
| $x$ | Input | Distance in kilometres |
| $w$ | Weight | Price per kilometre |
| $b$ | Bias | Fixed amount |
| $\hat{y}$ | Prediction | The price the model gives |

The weight and the bias are both parameters. A weight is multiplied by an input, while a bias is added on its own.

**Architecture and parameters are different things.** The shape of the equation, "multiply and then add", is called the architecture, and a person chooses it. The values of $w$ and $b$ come from data. Two models can share an architecture and behave completely differently because their parameters differ.

**What about huge models?** A large language model is built from simple operations of this kind, repeated an enormous number of times, with nonlinear functions in between that you will meet later. What changes is how many there are and how they are arranged:

| Model | Number of parameters |
|---|---|
| Our ride-price model | 2 |
| The language model in the [quick tour](../quick-tour/labs.md) | 144 |
| GPT-2, largest version (2019) | about 1.5 billion [1] |
| GPT-3 (2020) | 175 billion [2] |

**Where are they stored?** Each parameter is a number that takes up space. Stored in 16 bits, it takes two bytes. A model with 7 billion parameters therefore needs about 14 gigabytes for its weights alone. This simple sum explains why some models will not run on your computer.

**Do parameters memorise sentences?** There is no database inside the model where it looks up text. Knowledge is spread across all the numbers. Even so, a model can memorise passages that were repeated often in its training data and write them out again. This is why secret information must never go into training data.

## Work it out by hand

You have two trips: 2 km for 9 riyals, and 5 km for 15 riyals.

1. Distance grew by 3 km and price grew by 6 riyals, so $w = 6 \div 3 = 2$.
2. A 2 km trip costs $2 \times 2 = 4$ riyals for distance, and the price is 9, so $b = 9 - 4 = 5$.
3. Predict a 10 km trip: $2 \times 10 + 5 = 25$ riyals.

You found both parameters directly because you had only two exact trips. With thousands of trips affected by traffic and rounding, no single line passes through every point, so we need a method that moves towards the best answer step by step.

## Try it in code

This is the same model, but it starts with both parameters at zero and learns from four trips:

```python
trips = [(2, 9), (5, 15), (8, 21), (3, 11)]   # (distance, real price)
w, b = 0.0, 0.0

for step in range(3001):
    grad_w = grad_b = 0
    for x, y in trips:
        error = (w * x + b) - y               # how wrong was the prediction?
        grad_w += 2 * error * x / len(trips)
        grad_b += 2 * error / len(trips)
    if step in (0, 100, 3000):
        print(f"step={step:4}  w={w:.3f}  b={b:.3f}")
    w -= 0.01 * grad_w                         # a small change that reduces the error
    b -= 0.01 * grad_b

print(f"10 km -> {w * 10 + b:.2f}")
```

```text
step=   0  w=0.000  b=0.000
step= 100  w=2.537  b=1.982
step=3000  w=2.000  b=5.000
10 km -> 25.00
```

The program reached the two parameters you calculated by hand, and we never wrote either of them into it. Do not worry about the two lines that compute `grad`. The mathematics module explains them in full. For now, notice what changed during training: only two numbers. The equation stayed the same.

## Common mistakes

- **"More parameters mean a better model."** Not always. Data quality and the training method matter a great deal, and a smaller model trained on more data can win [3].
- **Confusing parameters with settings.** The learning rate, `0.01` in the code, was chosen by a person and not learned by the model. A setting like this is called a **hyperparameter**.
- **"The model learns from me whenever I use it."** Parameters stay fixed during inference. A service may store your conversations and use them in later training, depending on its policy, but that is a separate process.
- **Trusting it outside the range of its data.** Our model was trained on trips from 2 to 8 km. Its prediction for a 900 km trip is only a guess.

## Exercises

**1.** A model has the equation $\hat{y} = 3x + 4$. What is the weight, what is the bias, and what does it predict at $x = 5$?

<details>
<summary>Solution</summary>

The weight is 3 and the bias is 4. The prediction is $3 \times 5 + 4 = 19$.

</details>

**2.** We want the price to depend on distance, trip duration and number of passengers together. How many parameters does the model need if each input has a weight and the model has one bias?

<details>
<summary>Solution</summary>

Four: three weights and one bias. For this kind of model the rule is the number of inputs plus one.

</details>

**3.** A model has 3 billion parameters. How many gigabytes do its weights need if each parameter is stored in 16 bits? What about 4 bits?

<details>
<summary>Solution</summary>

16 bits are two bytes, so we need 6 gigabytes. 4 bits are half a byte, so we need 1.5 gigabytes. Reducing bits in this way is called quantization. It costs some accuracy, which you will measure yourself in the quantization module.

</details>

## Summary

- A model is an equation with parameters, and training searches for their values.
- People choose the architecture and the hyperparameters. Data determines the weights and biases.
- Parameters do not change during inference.
- The number of parameters times the size of each one gives the memory needed for the weights.

## References

1. Radford et al. (2019), [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
2. Brown et al. (2020), [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165).
3. Hoffmann et al. (2022), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556).
4. Further reading: Google's [Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course/linear-regression), the lesson on linear regression.

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/05-what-is-a-model.md) · [Previous: How do machines learn? Types of learning](../01-ai-fundamentals/04-types-of-learning.md) · [Next: The life of a model, from idea to use](../01-ai-fundamentals/06-model-lifecycle.md)
<!-- /nav -->
