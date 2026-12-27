<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/01-what-is-ai.md) · [Previous: Jupyter and Colab: your free lab](../00-start-here/05-notebooks-and-colab.md) · [Next: The story of AI from 1950 to today](../01-ai-fundamentals/02-history-of-ai.md)
<!-- /nav -->

# What is artificial intelligence?

## What you will learn

- A practical definition of AI that you can explain to anyone.
- The difference between a program whose rules were written by a person and one that extracted its rules from examples.
- How to tell AI apart from ordinary programming, and from marketing.

## The problem

The word "smart" is stuck on everything: smart fridges, smart lights, apps "powered by AI". If everything is smart, the word no longer tells you anything. We need a definition that helps us ask the right question: what does this system actually do, and how did it reach its decision?

## An everyday example

Imagine two new employees in a mail room. Each has to set aside junk messages.

- **The first** gets a sheet of instructions: "If you see the word prize or free, set the message aside." They follow the sheet to the letter.
- **The second** gets a thousand messages that were already sorted, and you say: "Look at what separates junk from the rest." They work out the important words themselves.

A month later the scammers change their style. The first employee needs a new sheet from you, and the second needs new examples. Both do a job we associate with intelligence, but the method is completely different.

## The idea in a picture

```mermaid
flowchart TB
    subgraph R["Rules written by people"]
        A1["Data"] --> C1["Program"]
        A2["Rules from an expert"] --> C1
        C1 --> D1["Answers"]
    end
    subgraph L["Learning from examples"]
        B1["Data"] --> C2["Training"]
        B2["Correct answers"] --> C2
        C2 --> D2["Learned rules, that is, a model"]
    end
```

Notice how the direction flips. In the first method rules go in and answers come out. In the second, answers go in and rules come out.

## Explanation

**The definition used in this course:** artificial intelligence means building computer systems that do tasks which normally call for mental abilities, such as understanding language, recognising images, planning and making decisions.

This defines AI by its task. It does not say that the machine feels or is conscious. In 1950 Alan Turing suggested replacing the vague question "can machines think?" with a test we can observe: can an interviewer tell the machine's answers from a person's? [1]

Under this umbrella there are three families of methods:

| Family | Idea | Example |
|---|---|---|
| Rules and logic | An expert writes "if this happens, do that" | A system that checks whether an application meets the conditions |
| Search and planning | Try many possibilities and choose the best | The shortest route on a map, and chess |
| Learning from data | Extract the pattern from examples | Face recognition, and ChatGPT |

Most of what makes the news today belongs to the third family, but real systems mix them. A maps app, for example, can predict traffic by learning and then choose a route by searching.

**Narrow and general intelligence.** Every system that exists today has clear limits. A program that beats the world chess champion cannot order you a coffee. Language models are far broader, since they write, translate and code, yet they sometimes fail at things a child finds obvious. As for **artificial general intelligence** (AGI), a system that matches people across mental tasks in general, there is no agreement on its exact definition or on when it might arrive.

**Three questions that expose marketing.** When a product says it uses AI, ask:

1. What specific task does it do?
2. Does it learn from data, or follow fixed rules?
3. How was its performance measured, and on which examples?

Fixed rules are not a flaw. Sometimes they are the best solution: cheaper, clearer, and every decision can be explained.

## Try it in code

Let us build both employees. The first follows a written rule. The second counts how often each word appeared in each kind of message:

```python
examples = [
    ("win a prize now", "junk"),
    ("big prize waiting", "junk"),
    ("click the link now", "junk"),
    ("meeting moved to tomorrow", "fine"),
    ("send me the report tomorrow", "fine"),
    ("my brother entered the contest", "fine"),
]

def by_rule(message):
    return "junk" if "prize" in message else "fine"

counts = {"junk": {}, "fine": {}}
for text, label in examples:
    for word in text.split():
        counts[label][word] = counts[label].get(word, 0) + 1

def by_learning(message):
    def score(label):
        return sum(counts[label].get(word, 0) for word in message.split())
    return "junk" if score("junk") > score("fine") else "fine"

for message in ["click here now", "my brother collects his contest prize tomorrow"]:
    print(message, "| rule:", by_rule(message), "| learning:", by_learning(message))
```

```text
click here now | rule: fine | learning: junk
my brother collects his contest prize tomorrow | rule: junk | learning: fine
```

The first message is junk and does not contain the word "prize", so the rule missed it and learning caught it. The second is fine and does contain the word, so the rule was wrong and learning was right.

Do not conclude that learning always wins. We have only six examples, and it is easy to write a message that fools the second program. You will do that in exercise three.

## Common mistakes

- **"AI is ChatGPT."** That is one application from one branch. Spam filtering, film recommendations and fraud detection worked years before it.
- **"Any complicated program is AI."** Payroll software is complicated, but it follows defined, known steps.
- **"The machine understands as we do."** Success at a task does not prove that the system does it the way a person does.
- **"AI is neutral because it is a machine."** A system that learns from biased data learns the bias.

## Exercises

**1.** Classify each system as rules, search or learning. (a) A tax calculator. (b) An app that identifies a plant from its photo. (c) A program that solves a maze by trying paths.

<details>
<summary>Solution</summary>

(a) Fixed rules, and most people would not call it AI. (b) Learning from labelled photos. (c) Search.

</details>

**2.** You need a system that calculates shipping fees from weight and city, using an approved table. Do you use machine learning?

<details>
<summary>Solution</summary>

No. The rule is known and exact, and mistakes are not acceptable. Use the table directly. Learning helps when the rule is hard to write and examples are available.

</details>

**3.** Write a harmless message that `by_learning` labels as junk, then explain why.

<details>
<summary>Solution</summary>

For example, "where are you now". The word "now" appeared twice in junk examples and never in fine ones, so it tipped the balance. The cure is more examples with more variety, not adjusting that word by hand.

</details>

## Summary

- We define AI by the tasks it does, not by consciousness.
- Its methods form three families: rules, search, and learning from data.
- Learning flips the direction: you supply examples and answers, and it extracts the rule.
- Always ask about the task, the data and how performance was measured.

## References

1. Turing (1950), [Computing Machinery and Intelligence](https://doi.org/10.1093/mind/LIX.236.433).
2. Russell and Norvig, [Artificial Intelligence: A Modern Approach](https://aima.cs.berkeley.edu/), the best-known university textbook in the field.
3. [Elements of AI](https://www.elementsofai.com/), a free beginners' course from the University of Helsinki.

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/01-what-is-ai.md) · [Previous: Jupyter and Colab: your free lab](../00-start-here/05-notebooks-and-colab.md) · [Next: The story of AI from 1950 to today](../01-ai-fundamentals/02-history-of-ai.md)
<!-- /nav -->
