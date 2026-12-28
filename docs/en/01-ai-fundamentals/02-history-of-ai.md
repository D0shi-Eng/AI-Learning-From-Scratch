<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/02-history-of-ai.md) · [Previous: What is artificial intelligence?](../01-ai-fundamentals/01-what-is-ai.md) · [Next: AI, ML, DL and GenAI: what is the difference?](../01-ai-fundamentals/03-ai-ml-dl.md)
<!-- /nav -->

# The story of AI from 1950 to today

## What you will learn

- The major milestones that led to today's models.
- Why the field went through periods of excitement and disappointment, and what we learn from them.
- How to read AI news with a critical eye.

## The problem

Anyone who follows the news might think AI appeared suddenly at the end of 2022. That impression makes each headline look like a miracle or a disaster. People who know the whole story notice that most of the ideas are old, that expectations were exaggerated more than once, and that real progress usually came when an idea, data and hardware arrived at the same time.

## An everyday example

Think of the aeroplane. People dreamed of flying for centuries and drew many designs, so imagination was never missing. What was missing was a light and powerful engine. Once that engine existed, ideas that were already around began to work.

Neural networks are similar. The first idea dates from the 1940s, and the best-known training method became popular in the 1980s, but they were waiting for their "engine": large datasets and fast graphics cards.

## The idea in a picture

```mermaid
flowchart TB
    Y1950["1950: The Turing test"] --> Y1956
    Y1956["1956: The Dartmouth workshop and the field's name"] --> Y1958
    Y1958["1958: The perceptron"] --> Y1969
    Y1969["1969: A book shows the limits of the perceptron"] --> Y1986
    Y1986["1986: Backpropagation becomes popular"] --> Y1997
    Y1997["1997: Deep Blue beats Kasparov"] --> Y2012
    Y2012["2012: AlexNet"] --> Y2016
    Y2016["2016: AlphaGo"] --> Y2017
    Y2017["2017: The transformer architecture"] --> Y2022
    Y2022["2022: ChatGPT is released"]
```

## Explanation

**The beginning: 1950 to 1969.** Turing published his paper on machines and thinking in 1950 [1]. In the summer of 1956 researchers met at Dartmouth College, and the proposal for that workshop is where the name "artificial intelligence" appeared [2]. Optimism was high: the proposal expected a significant advance from a single summer of work.

In 1958 Frank Rosenblatt introduced the **perceptron**, a model of a neuron that learns from examples [3]. Then in 1969 Minsky and Papert published a book showing mathematically what a single-layer perceptron cannot solve. The XOR problem you will try in the [next lesson](03-ai-ml-dl.md) is an example of that limit.

**The first winter, then expert systems.** The big promises did not come true, and funding shrank in the 1970s. This period is called an **AI winter**. Interest returned in the 1980s with **expert systems**, programs containing many rules written by specialists. They worked in narrow areas, but maintaining the rules became costly and difficult, and a second disappointment followed at the end of the decade.

**Learning from data: 1986 to 2011.** In 1986 Rumelhart, Hinton and Williams published a paper showing that **backpropagation** trains multilayer networks to form useful representations [4]. In 1997 the computer Deep Blue beat the world chess champion Garry Kasparov [5]. Deep Blue relied on searching millions of moves quickly, with an evaluation designed by experts. It was not a neural network. In those years, methods such as support vector machines and random forests became widely used practical tools.

**The deep learning era: 2012 to 2016.** In 2012 a network called AlexNet, trained on two graphics cards, won the ImageNet image classification contest by a wide margin [6]. Four years later the program AlphaGo beat Lee Sedol, one of the strongest Go players, by combining deep networks, reinforcement learning and search [7].

**The transformer era: 2017 to today.** The paper "Attention Is All You Need" introduced the **transformer** architecture [8], on which most well-known language models are built. Researchers then noticed that these models improve steadily as size, data and computing power grow. In November 2022 ChatGPT was released, and the field moved from the laboratory into daily use.

**Three lessons from the story:**

1. **Ideas arrive before their time.** An old paper can become important once the right hardware exists.
2. **Exaggeration repeats itself.** Each wave of excitement promised more than it delivered at the time, and each left something useful behind.
3. **Success on a test is not success in general.** Beating the chess champion did not produce a machine that understands the world.

## Common mistakes

- **"AI is a new invention."** The field got its name in 1956.
- **"Deep Blue was a neural network."** It relied mainly on search and a programmed evaluation.
- **"Progress today guarantees the same speed tomorrow."** The history contains leaps and quiet periods, and nobody knows the next timing with certainty.
- **Crediting each achievement to one person.** Most milestones are the result of teamwork and earlier research. Backpropagation, for example, has roots older than the 1986 paper.

## Exercises

**1.** Put these in order of time: the transformer, the perceptron, AlexNet, Deep Blue.

<details>
<summary>Solution</summary>

The perceptron (1958), Deep Blue (1997), AlexNet (2012), and then the transformer (2017).

</details>

**2.** Which three elements came together to make deep learning succeed in 2012, although the idea was older?

<details>
<summary>Solution</summary>

A large labelled dataset such as ImageNet, graphics cards that sped up the calculations, and better training methods such as the ReLU function and dropout. Without any one of them the result would have been weaker.

</details>

**3.** You read a headline: "New model outperforms humans". Write three questions to ask before you believe it.

<details>
<summary>Solution</summary>

Good examples: at which task exactly? Which humans was it compared with, experts or volunteers? Were the test questions in its training data? You could add: who did the measuring, and did they publish the details?

</details>

## Summary

- The field was named in 1956 and has been through waves of excitement and winters.
- The centre of gravity moved from rules written by experts to learning from data.
- 2012 was a turning point for deep learning, and 2017 was one for language models.
- Knowing the history protects you from believing every headline, and from rejecting everything new.

## References

1. Turing (1950), [Computing Machinery and Intelligence](https://doi.org/10.1093/mind/LIX.236.433).
2. McCarthy et al. (1955), [A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence](https://doi.org/10.1609/aimag.v27i4.1904).
3. Rosenblatt (1958), [The Perceptron](https://doi.org/10.1037/h0042519).
4. Rumelhart, Hinton and Williams (1986), [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0).
5. Campbell et al. (2002), [Deep Blue](https://doi.org/10.1016/S0004-3702%2801%2900129-1).
6. Krizhevsky et al. (2012), [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html).
7. Silver et al. (2016), [Mastering the game of Go with deep neural networks and tree search](https://doi.org/10.1038/nature16961).
8. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/01-ai-fundamentals/02-history-of-ai.md) · [Previous: What is artificial intelligence?](../01-ai-fundamentals/01-what-is-ai.md) · [Next: AI, ML, DL and GenAI: what is the difference?](../01-ai-fundamentals/03-ai-ml-dl.md)
<!-- /nav -->
