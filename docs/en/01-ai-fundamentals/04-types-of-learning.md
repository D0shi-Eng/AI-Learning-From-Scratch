<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/04-types-of-learning.md) · [Previous: AI, ML, DL and GenAI: what is the difference?](../01-ai-fundamentals/03-ai-ml-dl.md) · [Next: What is a model, and what are parameters?](../01-ai-fundamentals/05-what-is-a-model.md)
<!-- /nav -->

# How do machines learn? Types of learning

## What you will learn

- The four types: supervised, unsupervised, self-supervised and reinforcement learning.
- How to identify the type of your problem with one question.
- How an algorithm discovers groups in data without anyone telling it the answer.

## The problem

You have thousands of images, messages or sales records, and you want a machine to learn from them. Your first decision is not which algorithm to use. It is the answer to a question: **where will the correct answer come from?** That question determines the type of learning, the cost of the project, and whether it is possible at all.

## An everyday example

Think of four ways a child learns:

- **With a teacher:** they see a picture and hear "this is a cat". The answer comes with every example.
- **By sorting alone:** you hand over a box of toys and they divide it into similar groups, without being told any names.
- **By filling in the gap:** you read a story they know and stop before the last word, and they complete it. The answer is in the story itself.
- **By trying:** they learn to ride a bicycle. Nobody tells them the correct angle for the handlebars, but they know whether they fell or stayed balanced.

## The idea in a picture

```mermaid
flowchart LR
    Q{"Where does the<br/>correct answer come from?"}
    Q -->|"a person wrote it for each example"| S["Supervised"]
    Q -->|"there is no answer"| U["Unsupervised"]
    Q -->|"hidden inside the data itself"| F["Self-supervised"]
    Q -->|"a reward after acting"| R["Reinforcement"]
```

## Explanation

**1. Supervised learning.** Every example comes with its answer, called a **label**. It has two forms:

- **Classification**: the answer is a category, such as "junk or fine".
- **Regression**: the answer is a number, such as the price of a house.

It is the most widely used type in practical applications, and its drawback is the cost of labels. Ten thousand X-ray images may need weeks of specialist doctors' time.

**2. Unsupervised learning.** There are no answers, and the goal is to discover structure in the data. The best-known task is **clustering**: divide customers into similar groups. The machine does not name the groups. That is your job after you inspect them.

**3. Self-supervised learning.** We take unlabelled data, hide part of it, and ask the model to predict the hidden part. For example: "I drank a cup of ___." The answer is in the original text, so nobody has to write it. This is how language models train on enormous amounts of text. BERT, for example, predicts words hidden in the middle of a sentence [1], while GPT models predict what comes next.

**4. Reinforcement learning.** An **agent** acts in an environment and receives a reward or a penalty. Nobody tells it the correct action, so it discovers one by trying. This is how programs learned to play Atari games from the pixels on the screen [2]. It is also used to improve language model answers according to human preferences.

| Type | What you need | Example |
|---|---|---|
| Supervised | Examples with answers | Fraud detection |
| Unsupervised | Examples only | Grouping customers |
| Self-supervised | A large amount of raw data | Training a language model |
| Reinforcement | An environment and a reward | A game or a robot |

**Modern systems combine them.** A language assistant usually goes through three stages: self-supervised learning on a lot of text, supervised learning on example conversations, and then learning from human preferences [3].

## Try it in code

This is k-means, the best-known clustering method. We have the ages of visitors to a library, and we tell the program nothing about them. We only ask for two groups:

```python
ages = [7, 9, 8, 10, 41, 38, 45, 40]
centers = [7, 8]                              # a bad first guess on purpose

for step in range(1, 5):
    groups = [[], []]
    for age in ages:                          # 1) put each age with its nearest centre
        nearest = min((0, 1), key=lambda i: abs(age - centers[i]))
        groups[nearest].append(age)
    centers = [sum(g) / len(g) for g in groups]   # 2) move each centre to its group's mean
    print(step, [round(c, 1) for c in centers], groups)
```

```text
1 [7.0, 27.3] [[7], [9, 8, 10, 41, 38, 45, 40]]
2 [8.5, 41.0] [[7, 9, 8, 10], [41, 38, 45, 40]]
3 [8.5, 41.0] [[7, 9, 8, 10], [41, 38, 45, 40]]
4 [8.5, 41.0] [[7, 9, 8, 10], [41, 38, 45, 40]]
```

The program started with a bad guess and then found two clear groups. It never knew the words "children" and "adults". You are the one who gives the groups those names.

If each age came with a label, "child" or "adult", the problem would be supervised. If we hid an age and asked for it to be predicted from the rest of the visitor's record, it would be self-supervised. The data is the same, and the question decides the type.

## Common mistakes

- **"Unsupervised means no human involvement."** You choose the number of groups and the features, and you interpret the result.
- **Trusting any groups that appear.** K-means always gives you two groups if you ask for two, even when the data is uniform.
- **Choosing reinforcement learning because it is exciting.** If you already have correct answers, supervised learning is simpler and more stable.
- **Forgetting label quality.** If the people who labelled the data were wrong, the model learns their mistakes.

## Exercises

**1.** Name the type of learning. (a) Predicting tomorrow's temperature from past records. (b) A program that learns chess by playing against itself. (c) Dividing news articles into topics not known in advance.

<details>
<summary>Solution</summary>

(a) Supervised, and it is regression because the answer is a number. (b) Reinforcement, where the reward is winning. (c) Unsupervised, and it is clustering.

</details>

**2.** How would you create a self-supervised task from a million unlabelled images?

<details>
<summary>Solution</summary>

Hide part of each image and ask for it to be predicted. Or convert the image to black and white and ask for its colours. In both cases the answer is the original image, which you already have.

</details>

**3.** Add the age 90 to the list in the code. What happens to the centre of the second group?

<details>
<summary>Solution</summary>

The centre was 41 and becomes $(41 + 38 + 45 + 40 + 90) \div 5 = 50.8$. One extreme value pulled the centre away from most of the group. The mean is sensitive to outliers, so inspect your data before clustering.

</details>

## Summary

- Ask first: where does the correct answer come from?
- With labels it is supervised. Without answers it is unsupervised. With the answer hidden in the data it is self-supervised. With a reward after acting it is reinforcement.
- Modern language models go through more than one type.
- The same data can serve several types, depending on your question.

## References

1. Devlin et al. (2018), [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805).
2. Mnih et al. (2015), [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236), Nature.
3. Ouyang et al. (2022), [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155).

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/04-types-of-learning.md) · [Previous: AI, ML, DL and GenAI: what is the difference?](../01-ai-fundamentals/03-ai-ml-dl.md) · [Next: What is a model, and what are parameters?](../01-ai-fundamentals/05-what-is-a-model.md)
<!-- /nav -->
