<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/05-policy-gradients.md) · [Previous: Deep Q-networks](../15-reinforcement-learning/04-deep-q-networks.md) · [Next: PPO](../15-reinforcement-learning/06-ppo.md)
<!-- /nav -->

# Policy gradients

## What you will learn

- Learning the policy directly instead of learning values.
- The policy gradient theorem and the REINFORCE algorithm.
- Training REINFORCE on the cart-pole, and seeing its fast learning and its collapse.

## The problem

DQN learns values and then picks the action with the highest value. But what if actions are continuous, like a robot joint's angle? You cannot try every angle to find the highest. And sometimes the best policy is random: in rock-paper-scissors, any fixed policy gets exploited. We want a method that learns the policy itself, the probability of each action, and improves it directly toward a bigger return.

## An everyday example

A basketball player practising shots: they do not compute the "value" of each movement; they try, and if the ball goes in they repeat what they did with more confidence, and if they miss they do less of it. Every successful shot nudges their style slightly toward the movements that preceded it.

## The idea in a picture

```mermaid
flowchart TB
    P["Policy π: probability of each action"] --> E["Play a full episode"]
    E --> G["Return from each step G_t"]
    G --> U["Raise log π(a|s) in proportion to G_t"]
    U --> P
```

## Explanation

**The policy as a network.** A network takes the state and outputs a probability for each action (softmax). We choose the action by sampling from these probabilities, so exploration is built in. The goal: adjust the network's weights to maximise the expected return.

**The policy gradient.** The problem: the return comes from the environment, and we cannot differentiate it. The policy gradient theorem says the gradient equals the average of $\nabla \log \pi(a_t \mid s_t) \cdot G_t$. That is: for each action we took, raise the log of its probability in proportion to the return that followed. An action followed by a big return becomes more likely, one followed by a small return less likely.

**REINFORCE.** The simplest implementation: play a full episode, compute $G_t$ for each step, and update the network. And the big problem: variance. A single episode's return is very random, so the gradient is noisy. We soften this by subtracting a "baseline": normalise the returns by subtracting their mean, so better-than-usual actions rise and worse ones fall.

**Instability.** A large update step can change the policy a lot. If the policy suddenly becomes bad, all the following data comes from it, and it may never recover. This is what we will see with our numbers, and it is the direct motivation for PPO in the next lesson.

## Work it out by hand

A 3-step episode with reward 1 per step and $\gamma = 1$: $G = [3, 2, 1]$. Mean 2 and deviation 0.816, so the normalised returns are $[1.22, 0, -1.22]$. The first action's probability is raised, the third's lowered: it was closest to the fall. The second does not change.

## Try it in code

```python
import numpy as np
import torch
from torch import nn
from labs.cartpole import CartPole, evaluate

torch.set_num_threads(1)                                      # RL is sensitive to the tiniest numeric difference; one thread fixes the result on a given machine

def returns(rewards, gamma=0.99):
    out, running = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running                 # the return from each step to the end
        out[t] = running
    return out

g = returns([1, 1, 1], gamma=1.0)
print("returns of a 3-step episode:", g, "normalised:", np.round((g - g.mean()) / g.std(), 2))

def play(env, policy):
    observation, states, actions, rewards, done = env.reset(), [], [], [], False
    while not done:
        with torch.no_grad():
            action = int(torch.multinomial(policy(torch.tensor(observation)).softmax(-1), 1))   # sample the action from the probabilities
        states.append(observation)
        actions.append(action)
        observation, reward, done = env.step(action)
        rewards.append(reward)
    return np.array(states), np.array(actions), np.array(rewards)

torch.manual_seed(0)
env = CartPole(0)
policy = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
optimizer = torch.optim.Adam(policy.parameters(), 1e-2)
history = []
for episode in range(1, 401):
    states, actions, rewards = play(env, policy)
    G = torch.tensor(returns(rewards), dtype=torch.float32)
    G = (G - G.mean()) / (G.std() + 1e-8)                        # baseline: subtract the mean
    log_probs = policy(torch.tensor(states)).log_softmax(-1)[torch.arange(len(actions)), torch.tensor(actions)]
    loss = -(log_probs * G).sum()                                # raise what was followed by higher return
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if episode % 50 == 0:
        history.append(evaluate(lambda o: int(policy(torch.tensor(o)).argmax())))
print("REINFORCE reached 195+ steps at some evaluation:", max(history) >= 195)
```

```text
returns of a 3-step episode: [3. 2. 1.] normalised: [ 1.22  0.   -1.22]
REINFORCE reached 195+ steps at some evaluation: True
```

The hand calculation matches: the returns $[3, 2, 1]$ normalise to $[1.22, 0, -1.22]$. And REINFORCE passed the solved level (195 steps) in some of its evaluations, with ten lines of computation. But look at the curve, an evaluation every 50 episodes on our machine:

<!-- skip: reinforcement learning curves change with tiny floating-point differences between machines -->
```python
print("evaluations every 50 episodes:", [round(h) for h in history])
```

```text
evaluations every 50 episodes: [227, 231, 114, 102, 84, 360, 132, 109]
```

It passed 200 steps after only a hundred episodes, then fell below half of that, rose again, then fell. A learning rate of 0.01 is large: one bad update after the policy became good pushes it into a worse region, and all the following episodes come from the bad policy, so returning is hard. Lowering the learning rate slows learning and reduces collapse but does not prevent it. What is needed is a limit on how much the policy changes in each update, which is exactly PPO's idea.

## Common mistakes

- **No baseline.** Variance is huge and learning very slow.
- **A large learning rate.** Sudden collapse, as we saw.
- **A deterministic policy.** No exploration; the policy gradient needs random sampling.
- **Reusing an old policy's data in REINFORCE.** The gradient assumes data from the current policy.
- **Judging by one episode.** An episode's return is very random; evaluate over several.

## Exercises

**1.** An episode with rewards $[0, 0, 1]$ and $\gamma = 0.5$. What are the returns from each step?

<details>
<summary>Solution</summary>

$[0.25, 0.5, 1]$.

</details>

**2.** Why is REINFORCE called "on-policy"?

<details>
<summary>Solution</summary>

Because it learns only from the current policy's episodes, and throws the data away after each update.

</details>

**3.** What is the advantage of policy gradients over DQN for continuous actions?

<details>
<summary>Solution</summary>

The policy outputs a distribution over the continuous action directly, such as a mean and deviation, without searching for the action with the maximum value.

</details>

## Summary

- The policy gradient improves action probabilities directly.
- REINFORCE: raise $\log \pi$ in proportion to the normalised return.
- The baseline reduces variance.
- We measured: REINFORCE passed the solved level, then swung and collapsed with a large learning rate.

## References

1. Williams (1992), [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696)
2. Sutton et al. (1999), [Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://papers.nips.cc/paper/1713-policy-gradient-methods-for-reinforcement-learning-with-function-approximation)
3. Achiam (2018), [Spinning Up in Deep RL: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/05-policy-gradients.md) · [Previous: Deep Q-networks](../15-reinforcement-learning/04-deep-q-networks.md) · [Next: PPO](../15-reinforcement-learning/06-ppo.md)
<!-- /nav -->
