<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/06-model-lifecycle.md) · [Previous: What is a model, and what are parameters?](../01-ai-fundamentals/05-what-is-a-model.md) · [Next: Myths and limits of AI](../01-ai-fundamentals/07-myths-and-limits.md)
<!-- /nav -->

# The life of a model, from idea to use

## What you will learn

- The seven stages every successful AI project goes through.
- Why we split data, and what a baseline is.
- How to carry out the whole journey in one short program.

## The problem

Many beginners start in the middle. They download a ready dataset, train a model, see a pleasant number such as 95%, and then do not know what it means. Is the number good? Will the model work on new data? Does it solve a real problem at all?

Training is one stage out of seven. Most projects that fail do not fail because of the algorithm. They fail because of a vague goal, bad data or a wrong measurement.

## An everyday example

Think about opening a restaurant. You do not begin by cooking. You ask who the customers are and what they want. Then you choose suppliers, inspect ingredients, develop the recipe, and try it on tasters **who took no part in the cooking**. Then you open the doors, follow customers' opinions and adjust the menu.

If you only asked the cook about their own dish, you would not get a fair verdict. For the same reason, we do not measure a model on the data it was trained on.

## The idea in a picture

```mermaid
flowchart LR
    G["1. Goal"] --> D["2. Data"]
    D --> S["3. Split"]
    S --> B["4. Baseline"]
    B --> T["5. Training"]
    T --> E{"6. Evaluation<br/>goal reached?"}
    E -->|"no"| D
    E -->|"yes"| P["7. Deployment and monitoring"]
    P -->|"the world changed"| D
```

Notice the two arrows going back to the data. The journey is a loop, not a straight line.

## Explanation

**1. Goal.** Write one sentence that can be measured. "We want to use AI" is not a goal. "We want to identify 80% of the students at risk of failing two weeks before the exam" is a clear one. Also ask: what does a mistake cost? Would a solution without learning be enough?

**2. Data.** Where does it come from? Are you allowed to use it? Does it represent the cases the model will face? Read a sample with your own eyes before writing any code. You will usually find missing values, duplicates and typing errors.

**3. Split.** We divide the data into three parts, each with its own job:

| Part | Job | Common share |
|---|---|---|
| Training | The model learns from it | 70 to 80% |
| Validation | We choose settings with it | 10 to 15% |
| Test | A final verdict, used once | 10 to 15% |

If information from the test part reaches training, the result is misleading. This is called **data leakage**, and the quick tour has a [short lesson](../quick-tour/04.md) on it.

**4. Baseline.** Before any model, calculate the score of the simplest possible solution, such as always predicting the most common answer. If 95% of messages are fine, someone who always says "fine" is 95% accurate with no intelligence at all. Your model has to beat that.

**5. Training.** Start with a simple model, make sure it works, and then add complexity one step at a time. Record every experiment: the data, the settings and the result.

**6. Evaluation.** Do not stop at one number. Look at the mistakes themselves: are they concentrated in one group? Reading a single wrong example can teach you more than a full table.

**7. Deployment and monitoring.** The world changes after you deploy: new prices, new dialects, new kinds of fraud. The model gets worse silently. Monitor its performance and keep the previous version so you can return to it. Researchers at Google point out that the learning code itself is a small part of a real system, and that most of the effort goes into what surrounds it [1].

## Try it in code

Let us carry out the whole journey. The goal is to predict whether a student passes from the number of hours they studied. The data is synthetic and deliberately noisy, because reality is not perfect:

```python
import random

rng = random.Random(0)

# 2) data: the chance of passing grows with hours
students = []
for _ in range(400):
    hours = rng.uniform(0, 10)
    passed = rng.random() < (0.95 if hours > 4 else 0.15)
    students.append((hours, passed))

# 3) split
train, valid, test = students[:280], students[280:340], students[340:]

def accuracy(threshold, data):
    return sum((h > threshold) == p for h, p in data) / len(data)

# 4) baseline: always predict a pass
print(f"baseline test accuracy: {accuracy(-1, test):.2f}")

# 5) training: search for the best cut-off
best = max((t / 10 for t in range(101)), key=lambda t: accuracy(t, train))
print(f"learned threshold: {best} hours")

# 6) evaluation
for name, data in (("train", train), ("valid", valid), ("test", test)):
    print(f"{name}: {accuracy(best, data):.2f}")
```

```text
baseline test accuracy: 0.70
learned threshold: 3.8 hours
train: 0.93
valid: 0.93
test: 0.85
```

The model learned a single parameter, the cut-off. It found a number close to 4, which is the number we used to create the data. It cannot reach 100%, because some students pass or fail for reasons that the number of hours does not show. Every real dataset has a limit like this, and a bigger model does not remove it.

We did not use the validation part to choose anything here, because we have a single model with no settings. If we were comparing five models, we would pick the best one with it and leave the test part for the final verdict.

## Common mistakes

- **Measuring on training data.** A model that memorises its examples looks excellent and then fails on the first new one.
- **Using the test part many times.** Each time you adjust something because of it, it quietly becomes part of training.
- **Reporting a number without a baseline.** "90% accuracy" may be an achievement, or it may be worse than guessing.
- **Treating deployment as the end.** It is the start of monitoring.

## Exercises

**1.** Turn this into a measurable goal: "We want to improve customer service with AI."

<details>
<summary>Solution</summary>

For example: "We want 90% of tickets routed to the right department automatically, in no more than one minute, measured on 500 tickets classified by staff." It has a task, a number and a method of measurement.

</details>

**2.** In a hospital, 2% of patients have a rare disease. A model reaches 98% accuracy. Is it good?

<details>
<summary>Solution</summary>

You cannot tell from that number. A model that always says "healthy" has the same accuracy and finds no patients at all. Ask how many of the patients who really are ill it found. That measure is called recall.

</details>

**3.** Change `0.95` to `0.6` and `0.15` to `0.4` in the code and run it. What do you expect to happen to accuracy, and why?

<details>
<summary>Solution</summary>

Accuracy drops a lot, because the relationship between hours and passing is now weaker. The learned cut-off may also move away from 4. Longer training does not fix this. We need better information, such as the student's earlier grades.

</details>

## Summary

- The journey has seven stages: goal, data, split, baseline, training, evaluation, and deployment with monitoring.
- No result means anything without a baseline and data the model has not seen.
- The journey is a loop, and returning to the data is normal.

## References

1. Sculley et al. (2015), [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html).
2. Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml).
3. Google, [People + AI Guidebook](https://pair.withgoogle.com/guidebook/), a guide to designing products that serve people.

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/06-model-lifecycle.md) · [Previous: What is a model, and what are parameters?](../01-ai-fundamentals/05-what-is-a-model.md) · [Next: Myths and limits of AI](../01-ai-fundamentals/07-myths-and-limits.md)
<!-- /nav -->
