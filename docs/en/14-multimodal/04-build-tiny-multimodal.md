<!-- nav -->
[Contents](README.md) · [العربية](../../ar/14-multimodal/04-build-tiny-multimodal.md) · [Previous: Vision-language models](../14-multimodal/03-vision-language-models.md) · [Next: Agent, environment and reward](../15-reinforcement-learning/01-agent-and-reward.md)
<!-- /nav -->

# Build a tiny multimodal model

## What you will learn

- Building a small model that answers questions about images (VQA) from scratch.
- Fusing the image and the question by multiplying vectors, and why it works.
- The "blind model" test: does our model really use the image?

## The problem

We want a model that takes an image and a question and gives an answer: "what digit is this?", "is it odd?", "is it large?". The answer depends on both together: the same image gives different answers to different questions. And there is a known trap in VQA research: models that get high accuracy without looking at the image, because they learn patterns in the questions alone, such as "is there...? → yes" most of the time.

## An everyday example

A student in a multiple-choice exam discovered that answer "C" is right in half the questions. They score 50% without reading a single question. To know whether they really understood the material, compare their score with someone who always answers "C". The blind model is this benchmark.

## The idea in a picture

```mermaid
flowchart TB
    I["Digit image"] --> E["Image encoder: 64"]
    Q["Question: \"is it odd?\""] --> W["Question embedding: 64"]
    E --> M["Element-wise product"]
    W --> M
    M --> H["Head: 12 possible answers"]
```

## Explanation

**The task.** Three questions about digit images: "what digit is this?" with an answer from 0 to 9, and "is it odd?" and "is it large?" answered "yes" or "no". That makes 12 possible answers, and we treat the task as classification into these answers, as many VQA systems do with a list of common answers.

**Fusion by multiplication.** The image encoder gives a 64-number vector, and each question has a 64-number embedding. We multiply them element by element. Why multiply rather than concatenate? Because multiplication lets the question "select" which image features matter: the embedding of "is it odd?" can amplify features related to oddness and zero out the rest. This is a simple form of "attention", and large models do the same with cross-attention between question tokens and image tokens.

**The blind model.** We train the same model twice: once with the image, and once replacing the image vector with a constant that carries no information. The blind model learns the best it can from the question alone: the most common answer for each question. The difference between the two models is what the image actually adds. Any VQA model should be compared with this floor.

**From here to large models.** Our model knows three questions and twelve answers. Real models read the question with a language model, so they understand any phrasing, generate the answer as free text, and see the image as hundreds of tokens as in the previous lesson. But the parts are the same: an image encoder, a question representation, a fusion that lets the question direct attention over the image, and a head that outputs the answer.

## Work it out by hand

Image vector (simplified to 4 numbers): $[0.9, 0.1, 0.8, 0.0]$, where the first number relates to oddness and the third to size. Embedding of "is it odd?": $[1, 0, 0, 0]$, and the product $[0.9, 0, 0, 0]$: only what concerns oddness remains. Embedding of "is it large?": $[0, 0, 1, 0]$, and the product $[0, 0, 0.8, 0]$. The same image, and the question selected what matters.

## Try it in code

```python
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

QUESTIONS = ("what digit is this", "is it odd", "is it large")
ANSWERS = tuple(str(d) for d in range(10)) + ("yes", "no")
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split((X / 16).astype(np.float32), y, test_size=0.3, random_state=0)

def answer(question, digit):
    if question == 0:
        return digit
    true = digit % 2 == 1 if question == 1 else digit >= 5
    return 10 if true else 11

class TinyVQA(nn.Module):
    def __init__(self, blind=False):
        super().__init__()
        self.blind = blind
        self.image = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
        self.question = nn.Embedding(len(QUESTIONS), 64)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, len(ANSWERS)))
    def forward(self, images, questions):
        seen = torch.ones(len(questions), 64) if self.blind else self.image(images)   # the blind model sees only a constant
        return self.head(seen * self.question(questions))                            # the question selects image features

def train(blind):
    torch.manual_seed(0)
    model, rng = TinyVQA(blind), np.random.default_rng(0)
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    images = torch.tensor(X_train)
    for epoch in range(60):
        questions = torch.tensor(rng.integers(0, 3, len(y_train)))                  # a random question per image each epoch
        targets = torch.tensor([answer(int(q), d) for q, d in zip(questions, y_train)])
        for batch in torch.randperm(len(y_train)).split(64):
            loss = nn.functional.cross_entropy(model(images[batch], questions[batch]), targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model

results = {}
for blind in (True, False):
    model = train(blind)
    with torch.no_grad():
        for q, text in enumerate(QUESTIONS):
            questions = torch.full((len(y_test),), q)
            truth = torch.tensor([answer(q, d) for d in y_test])
            results[blind, q] = (model(torch.tensor(X_test), questions).argmax(1) == truth).float().mean().item()

for q, text in enumerate(QUESTIONS):
    print(f"{text!r:22} blind model {results[True, q]:.2f} | with the image over 95%: {results[False, q] > 0.95}")
print("the blind model is no better than the most common answer (at most 0.12 for digits, 0.55 for yes/no):",
      results[True, 0] <= 0.12 and results[True, 1] <= 0.55 and results[True, 2] <= 0.55)
```

```text
'what digit is this'   blind model 0.11 | with the image over 95%: True
'is it odd'            blind model 0.51 | with the image over 95%: True
'is it large'          blind model 0.53 | with the image over 95%: True
the blind model is no better than the most common answer (at most 0.12 for digits, 0.55 for yes/no): True
```

The blind model gets about 11% on the digit question, what picking the most common digit gives, and about 50% on the yes/no questions, which is chance. The model that sees the image exceeds 95% on all three questions with a very small network. The big gap proves it really uses the image, and that the question steers it: the same image gives "7" to one question and "yes" to another. And this simple test, comparing a model with a blind copy, exposes "clever" models in real research that do not look at the images.

## Common mistakes

- **Not comparing the model with a blind copy.** High accuracy may come from question patterns alone.
- **Questions with unbalanced answers.** "Yes" in 80% of examples gives 80% without understanding.
- **Fusion by concatenation only for question-dependent tasks.** Multiplication or attention lets the question steer.
- **A fixed answer list for open questions.** Real models generate the answer as text.
- **Testing on images the model saw in training.** Separate the images, not only the questions.

## Exercises

**1.** Add a fourth question "is it zero?". How many possible answers then? What blind accuracy do you expect on it?

<details>
<summary>Solution</summary>

Still 12 answers ("yes" and "no" already exist). The blind model always answers "no" and is right about 90%, because zero is about a tenth of the images.

</details>

**2.** What does it mean if the full and blind models have similar accuracy?

<details>
<summary>Solution</summary>

That the model does not benefit from the image, and the accuracy comes from question patterns.

</details>

**3.** Why is element-wise multiplication a form of attention?

<details>
<summary>Solution</summary>

Because the question embedding gives a weight to each image feature, amplifying what matters and hiding the rest.

</details>

## Summary

- VQA: an image and a question give an answer.
- Fusion by multiplication lets the question select image features.
- The blind model is the floor to beat.
- We measured: the blind model at chance level, the seeing model above 95% on all three questions.

## References

1. Antol et al. (2015), [VQA: Visual Question Answering](https://arxiv.org/abs/1505.00468)
2. Goyal et al. (2016), [Making the V in VQA Matter](https://arxiv.org/abs/1612.00837)
3. Agrawal et al. (2016), [Analyzing the Behavior of Visual Question Answering Models](https://arxiv.org/abs/1606.07356)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/14-multimodal/04-build-tiny-multimodal.md) · [Previous: Vision-language models](../14-multimodal/03-vision-language-models.md) · [Next: Agent, environment and reward](../15-reinforcement-learning/01-agent-and-reward.md)
<!-- /nav -->
