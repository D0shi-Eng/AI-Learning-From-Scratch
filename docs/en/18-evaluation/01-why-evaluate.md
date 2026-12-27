<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/01-why-evaluate.md) · [Previous: Merging and publishing a model](../17-fine-tuning/09-merge-and-publish.md) · [Next: Perplexity](../18-evaluation/02-perplexity.md)
<!-- /nav -->

# Why evaluation matters more than training

## What you will learn

- Why the training loss is not enough to judge a model.
- Three kinds of metric: loss on new text, task accuracy, and human judgement.
- The separation rule: the data you measure with touches neither training nor the choice of settings.

## The problem

In the last two modules we measured everything: loss, accuracy and forgetting. But why did we measure that way? Why not settle for the training loss the loop prints for free? A model that memorises the training examples gets a loss of zero, then fails the first new question. Evaluation is what tells you whether the model learned the skill or memorised the examples, and whether the improvement you see is real or chance.

## An everyday example

A student got the exam questions before the day and memorised the answers. Their score is perfect, but it says nothing about understanding. An exam measures understanding only if its questions are new to the student. And if the teacher adjusts the teaching after seeing the exam questions, the questions have leaked into the teaching, even if the student never saw them.

## The idea in a picture

```mermaid
flowchart LR
    D["All data"] --> T["Train"]
    D --> V["Validation: choose settings"]
    D --> X["Test: opened once at the end"]
    T --> M["Model"]
    V -.->|"guides"| M
    M --> X
```

## Explanation

**Three sets.** We split the data before any training. The training set updates the weights. The validation set is how we choose settings: the learning rate, the number of steps, which checkpoint to keep. The test set measures the final result once. Every time you look at the test and then change something, the test partly becomes a validation set, and its number becomes optimistic.

**Three kinds of metric.** The first is loss on text the model did not train on: cheap, continuous and sensitive to the smallest improvement, but it does not say whether the model can do a task. The second is task accuracy: questions with known answers, measuring a specific ability. The third is the judgement of people, or of a large model judging in their place: for open tasks such as writing and summarising, where no single answer is right. Each lesson of this module deals with one of them.

**Goodhart's law.** "When a measure becomes a target, it ceases to be a good measure." If you train the model to raise a particular number, it will find ways to raise it that do not improve what you wanted. That is why we always measure more than one thing: in the last module we measured task accuracy together with forgetting, and in the DPO lesson we saw the loss fall while the model collapsed.

**What do we measure in this module?** The one-million and ten-million models from module 16, and the tuned model from module 17. We have data separated from the start: the Arabic and English validation files left pre-training through the fingerprint rule, and the instruction test examples were built from sentences not used in the training examples.

## Work it out by hand

A model memorises 400 training examples. On training its accuracy is 400 of 400, 100%. On 40 new examples it gets only 4 right by chance, 10%. The gap between the two numbers, 90 points, is the amount of memorisation. Had we measured on training alone we would think the model perfect.

## Try it in code

We compare two simple "models" on the counting task: the first is a table that memorises the answers of training examples, the second a rule that actually counts words. Neither needs training, but the same lesson applies to networks.

```python
import random

random.seed(0)
words = "sun moon star tree river stone cloud rain wind fire".split()
def example():
    chosen = random.sample(words, random.randint(2, 6))
    return " ".join(chosen), str(len(chosen))

train = [example() for _ in range(400)]
test = [example() for _ in range(400)]
table = dict(train)

memoriser = lambda q: table.get(q, "2")    # guesses 2 when it has not memorised the question
counter = lambda q: str(len(q.split()))
for name, model in (("memoriser", memoriser), ("counter", counter)):
    for split, data in (("train", train), ("test", test)):
        hits = sum(model(q) == a for q, a in data)
        print(f"{name:9} {split:5} accuracy={hits / len(data):.0%}")
seen = sum(q in table for q, _ in test)
print(f"test questions that also appear in train: {seen}")
```

```text
memoriser train accuracy=100%
memoriser test  accuracy=22%
counter   train accuracy=100%
counter   test  accuracy=100%
test questions that also appear in train: 51
```

On training the memoriser looks excellent. On the test it falls, saved only by questions that repeated between the two sets by chance, and by its guess. That is a leak we did not intend: 51 of the 400 test questions are in training, because short questions repeat. That is why we build test examples from different sentences, as we did in module 17.

## Common mistakes

- **Judging from the training loss.** It measures memorisation together with learning.
- **Choosing settings with the test.** Its number becomes optimistic.
- **A single metric.** The model improves on it and gets worse on what you do not measure.
- **Splitting data after cleaning and duplication.** Copies may land in both sets.
- **Test examples from the wrong distribution.** If real use is in Arabic, do not measure in English alone.

## Exercises

**1.** You tried ten learning rates and chose the best on the test. What is wrong, and what is the fix?

<details>
<summary>Solution</summary>

The test became part of the choice, so its number is optimistic. Choose on validation, then measure the final choice on the test once.

</details>

**2.** Why measure loss on new text if it does not say whether the model can do the task?

<details>
<summary>Solution</summary>

Because it is cheap and sensitive: it moves with every small improvement during training, so we use it to monitor training and pick checkpoints, then confirm with task metrics.

</details>

**3.** Give an example of Goodhart's law in a language model.

<details>
<summary>Solution</summary>

Training a model to raise the score of an automatic judge that likes long answers, so it learns length, not correctness.

</details>

## Summary

- The training loss does not separate learning from memorising.
- Train, validation and test, with the test opened once.
- Three kinds of metric: loss on new text, task accuracy and judgement.
- Measure more than one thing, because a single metric is fooled.

## References

1. Hastie et al. (2009), [The Elements of Statistical Learning, chapter 7](https://hastie.su.domains/ElemStatLearn/)
2. Goodhart (1975), [Goodhart's law](https://en.wikipedia.org/wiki/Goodhart%27s_law)
3. Liang et al. (2022), [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/01-why-evaluate.md) · [Previous: Merging and publishing a model](../17-fine-tuning/09-merge-and-publish.md) · [Next: Perplexity](../18-evaluation/02-perplexity.md)
<!-- /nav -->
