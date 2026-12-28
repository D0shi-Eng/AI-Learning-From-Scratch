<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/02-bandits.md) · [Previous: Agent, environment and reward](../15-reinforcement-learning/01-agent-and-reward.md) · [Next: Q-learning from scratch](../15-reinforcement-learning/03-q-learning.md)
<!-- /nav -->

# Exploration versus exploitation

## What you will learn

- The "multi-armed bandit" problem: the simplest form of reinforcement learning.
- The trade-off between exploration and exploitation.
- Comparing greedy, epsilon-greedy and UCB over two thousand experiments.

## The problem

In front of you are ten machines, each giving a random reward with a different mean you do not know. You have a thousand tries. If you try each machine once and pick the best forever, chance may have fooled you. If you keep trying everything, you waste tries on bad machines. The same problem faces any system choosing among options: which ad to show, which treatment to try, which article to suggest.

## An everyday example

Your city's restaurants: you have a good favourite. Do you always go there (exploitation), or try a new place that may be better or worse (exploration)? Someone who never explores may miss the best restaurant, and someone who always explores eats many bad meals.

## The idea in a picture

```mermaid
flowchart TB
    A["Pick an arm"] --> R["A random reward"]
    R --> U["Update the arm's mean estimate"]
    U --> D{"Explore or exploit?"}
    D --> A
```

## Explanation

**The estimate.** For each arm we keep the average reward it has given so far, $Q(a)$, and the number of times tried, $N(a)$. After each reward $R$ we update: $Q(a) \leftarrow Q(a) + (R - Q(a)) / N(a)$, a way to compute the average without storing all values.

**Greedy.** Always pick the arm with the highest estimate. The problem: a good arm that gave a bad reward on its first try has a low estimate and will never be tried again. Greedy often gets stuck on a mediocre arm.

**Epsilon-greedy.** In a fraction $\varepsilon$ of the time (say 10%) pick a random arm, otherwise pick the best. Simple and effective: every arm is eventually tried enough for its mean to be known. But it explores "blindly": it tries a known bad arm as often as an unknown one.

**UCB.** "Optimism in the face of uncertainty": pick the arm maximising $Q(a) + c\sqrt{\ln t / N(a)}$. The second term is large for rarely tried arms, so they get tried because they "might be" excellent, and it shrinks as they are tried. So exploration focuses on what we do not know, not on what we know is bad. The same idea is at the heart of AlphaGo when choosing moves to search.

## Work it out by hand

Step $t = 100$, and $c = 2$. An arm tried 50 times with mean 1.0: $1.0 + 2\sqrt{\ln 100 / 50} = 1.0 + 2 \times 0.30 = 1.61$. An arm tried twice with mean 0.5: $0.5 + 2\sqrt{4.6 / 2} = 0.5 + 3.03 = 3.53$. UCB picks the second: its mean is lower, but we know almost nothing about it.

## Try it in code

```python
import numpy as np

RUNS, STEPS, ARMS = 2000, 1000, 10
true_means = np.random.default_rng(0).normal(0, 1, (RUNS, ARMS))   # two thousand problems, each with ten arms
best_arm = true_means.argmax(1)
rows = np.arange(RUNS)

def play(strategy, epsilon=0.0, c=2.0):
    Q, N = np.zeros((RUNS, ARMS)), np.zeros((RUNS, ARMS))
    rng = np.random.default_rng(1)
    rewards, optimal = np.zeros(STEPS), np.zeros(STEPS)
    for t in range(STEPS):
        if strategy == "ucb":
            bonus = Q + c * np.sqrt(np.log(t + 1) / np.maximum(N, 1))           # optimism about the unknown
            arm = np.where(N.min(1) == 0, N.argmin(1), bonus.argmax(1))
        else:
            arm = np.where(rng.random(RUNS) < epsilon, rng.integers(0, ARMS, RUNS), Q.argmax(1))
        reward = rng.normal(true_means[rows, arm], 1)
        N[rows, arm] += 1
        Q[rows, arm] += (reward - Q[rows, arm]) / N[rows, arm]                   # update the average
        rewards[t], optimal[t] = reward.mean(), (arm == best_arm).mean()
    return rewards[-100:].mean(), optimal[-100:].mean()

print(f"ideal (always the best arm): average reward {true_means.max(1).mean():.2f}")
results = {}
for name, strategy, epsilon in (("greedy", "eps", 0.0), ("epsilon 0.01", "eps", 0.01), ("epsilon 0.1", "eps", 0.1), ("UCB c=2", "ucb", 0.0)):
    results[name] = play(strategy, epsilon)
    reward, optimal = results[name]
    print(f"{name:13} last 100 steps: average reward {reward:.2f}, best arm chosen {optimal:.0%}")
print("ranking by reward, worst to best:", sorted(results, key=lambda n: results[n][0]))
```

```text
ideal (always the best arm): average reward 1.53
greedy        last 100 steps: average reward 1.03, best arm chosen 36%
epsilon 0.01  last 100 steps: average reward 1.30, best arm chosen 59%
epsilon 0.1   last 100 steps: average reward 1.36, best arm chosen 80%
UCB c=2       last 100 steps: average reward 1.49, best arm chosen 86%
ranking by reward, worst to best: ['greedy', 'epsilon 0.01', 'epsilon 0.1', 'UCB c=2']
```

Greedy gets stuck: in the last steps it picks the best arm in only about a third of the experiments. Epsilon 0.01 does better, and 0.1 better still because it explores enough in a thousand steps. UCB beats them all, with an average reward close to ideal, because it focuses exploration on unknown arms. The ranking is exactly what theory predicts.

## Common mistakes

- **Pure greed.** It gets stuck on the first good-enough arm.
- **A fixed epsilon forever.** It keeps wasting tries after we know the best; lower it gradually.
- **Measuring a strategy with one experiment.** Randomness is large; repeat hundreds of times.
- **Ignoring that means may change over time.** Use a moving average that weights recent rewards more.
- **Thinking a fixed-split A/B test is always better.** Bandits reduce the loss during the experiment.

## Exercises

**1.** An arm with mean 2.0 after 4 tries gets a fifth reward of 7. What is the new mean?

<details>
<summary>Solution</summary>

$2.0 + (7 - 2.0) / 5 = 3.0$.

</details>

**2.** With $\varepsilon = 0.1$ and ten arms, what is the probability of choosing a particular bad arm at a step?

<details>
<summary>Solution</summary>

$0.1 \times 1/10 = 0.01$, if it is not the best by estimate.

</details>

**3.** Why does UCB's exploration term shrink as $N(a)$ grows?

<details>
<summary>Solution</summary>

Because our estimate of the arm becomes more precise, so there is no need to be optimistic about it.

</details>

## Summary

- The bandit: repeated choice among options with unknown rewards.
- The challenge: exploration versus exploitation.
- Epsilon-greedy is simple, and UCB explores intelligently toward the unknown.
- We measured over two thousand experiments: UCB > epsilon 0.1 > epsilon 0.01 > greedy.

## References

1. Sutton & Barto (2018), [Reinforcement Learning: An Introduction, chapter 2](http://incompleteideas.net/book/the-book-2nd.html)
2. Auer, Cesa-Bianchi & Fischer (2002), [Finite-time Analysis of the Multiarmed Bandit Problem](https://doi.org/10.1023/A:1013689704352)
3. Lattimore & Szepesvári (2020), [Bandit Algorithms](https://tor-lattimore.com/downloads/book/book.pdf)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/02-bandits.md) · [Previous: Agent, environment and reward](../15-reinforcement-learning/01-agent-and-reward.md) · [Next: Q-learning from scratch](../15-reinforcement-learning/03-q-learning.md)
<!-- /nav -->
