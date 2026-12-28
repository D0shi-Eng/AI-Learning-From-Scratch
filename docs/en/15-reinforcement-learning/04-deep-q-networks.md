<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/04-deep-q-networks.md) · [Previous: Q-learning from scratch](../15-reinforcement-learning/03-q-learning.md) · [Next: Policy gradients](../15-reinforcement-learning/05-policy-gradients.md)
<!-- /nav -->

# Deep Q-networks

## What you will learn

- Why a Q table is not enough for continuous states, and how a neural network replaces it.
- The two tricks that made DQN work: the replay memory and the target network.
- Training DQN on a cart carrying a pole, and observing its instability with real numbers.

## The problem

The Q table in the last lesson had 48 states. But a cart carrying a pole has four continuous numbers: position, speed, angle and angular speed. The number of states is infinite, and we will never visit the same state twice. In video games, the state is the screen image. We need a function that generalises: two similar states should have similar values. This is what neural networks do.

## An everyday example

An expert chess player does not memorise every possible position, which outnumber the atoms in the universe. They learned a "feel" for positions: this one resembles positions I saw that were good. A neural network gives the agent this feel: it sees a new state and estimates its value from similar ones.

## The idea in a picture

```mermaid
flowchart TB
    E["Environment"] -->|"(s, a, r, s′)"| B["Replay memory: 20 thousand steps"]
    B -->|"random batch"| Q["Q network: trains every step"]
    T["Target network: a frozen copy"] -->|"r + γ·max Q_target(s′)"| Q
    Q -.->|"copy every 500 steps"| T
```

## Explanation

**A network instead of a table.** The network takes the state and outputs a Q value for every action at once. We learn it by regression: the target $r + \gamma \max_{a'} Q(s', a')$ as in Q-learning, and the loss is the gap between prediction and target. A simple idea, but it failed for years because training blew up.

**The replay memory.** Consecutive steps are highly correlated: each step's state resembles the previous one. Training on them in order is like studying one chapter of a book for a whole week and forgetting the rest. The fix: keep the last thousands of steps in a memory and train on random batches from it. Old and new experiences mix, and each experience is used many times.

**The target network.** The target $r + \gamma \max Q(s')$ is computed by the very network we are training. Every update moves the target, like chasing your shadow. The fix: a second copy of the network, frozen and used to compute targets, updated by copying the original every few hundred steps. The target holds still for a while, so learning stabilises.

**DQN.** With these two tricks, DeepMind's DQN learned in 2015 to play 49 Atari games from screen images alone, beating humans in more than half, with the same network and settings for every game. Even so, DQN remains sensitive and unstable, as we will see with our numbers.

## Work it out by hand

A batch with one step: $r = 1$, $\gamma = 0.99$, and the target network gives the next state $[20, 25]$, so the target is $1 + 0.99 \times 25 = 25.75$. The network predicts $Q(s, a) = 22$, and the error is $3.75$. If the next state were a fall, the target would be just $1$, since a fall has no future. Reaching the time limit is not a fall: the pole would have stayed up, so we do not zero the future.

## Try it in code

```python
import numpy as np
import torch
from torch import nn
from labs.cartpole import CartPole, evaluate

torch.set_num_threads(1)                                      # RL is sensitive to the tiniest numeric difference; one thread fixes the result on a given machine

rng = np.random.default_rng(0)
print(f"random policy keeps the pole up about {evaluate(lambda o: int(rng.integers(2))):.0f} steps (the maximum is 500)")

def network():
    return nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

torch.manual_seed(0)
q, target = network(), network()
target.load_state_dict(q.state_dict())
optimizer = torch.optim.Adam(q.parameters(), 1e-3)
memory, env = [], CartPole(0)
observation, history = env.reset(), []
greedy = lambda o: int(q(torch.tensor(o)).argmax())
for step in range(1, 25001):
    epsilon = max(0.05, 1 - step / 10000)                     # exploration falling from 100% to 5%
    action = int(rng.integers(2)) if rng.random() < epsilon else greedy(observation)
    nxt, reward, done = env.step(action)
    memory.append((observation, action, reward, nxt, done and env.fell()))   # only a fall ends the future
    memory = memory[-20000:]
    observation = env.reset() if done else nxt
    if step > 1000:
        batch = [memory[i] for i in rng.integers(0, len(memory), 64)]        # a random batch from memory
        states, actions, rewards, nexts, ends = (torch.tensor(np.array(column), dtype=torch.float32) for column in zip(*batch))
        with torch.no_grad():
            goal = rewards + 0.99 * (1 - ends) * target(nexts).max(1).values    # the target from the frozen network
        predicted = q(states).gather(1, actions.long()[:, None])[:, 0]
        loss = nn.functional.smooth_l1_loss(predicted, goal)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if step % 500 == 0:
        target.load_state_dict(q.state_dict())
    if step % 2500 == 0:
        history.append(evaluate(greedy))
print(f"evaluated {len(history)} times during training")
print("the best evaluation reached 195+ steps (the classic 'solved' level):", max(history) >= 195)
print("a one-line hand rule (push toward the lean) scores:", evaluate(lambda o: int(o[2] + 0.5 * o[3] > 0)))
```

```text
random policy keeps the pole up about 27 steps (the maximum is 500)
evaluated 10 times during training
the best evaluation reached 195+ steps (the classic 'solved' level): True
a one-line hand rule (push toward the lean) scores: 500.0
```

The random policy keeps the pole up for about 27 steps. DQN passed the 195-step level, considered solving the problem, in some of its evaluations. But what matters is the whole curve. Here are DQN's evaluations every 2,500 steps on our machine:

<!-- skip: reinforcement learning curves change with tiny floating-point differences between machines -->
```python
print("evaluations every 2500 steps:", [round(h) for h in history])
```

```text
evaluations every 2500 steps: [9, 176, 245, 194, 114, 100, 99, 222, 115, 278]
```

The curve rises and falls: a good policy at one evaluation, then worse at the next, though training continues. This is DQN's famous instability: improving the Q estimate in one region spoils it in another, and the policy follows the largest value, so it jumps. This is why practitioners keep the best copy during training, and improvements such as Double DQN were developed. Notice too: a one-line hand rule reaches the maximum of 500. The value of reinforcement learning is not in this simple problem, but in problems whose rule we do not know, such as playing Atari from pixels.

## Common mistakes

- **Training on steps in order.** Correlation spoils learning; use a replay memory.
- **Computing the target with the same network.** A moving target; use a frozen target network.
- **Treating a timeout as a fall.** It teaches the model that good states have no future.
- **Judging DQN by its last evaluation alone.** The curve swings; keep the best copy.
- **Using reinforcement learning where a known rule suffices.** Simpler and more reliable.

## Exercises

**1.** The target for a step with $r = 1$, $\gamma = 0.9$ and next-state target values $[4, 6]$?

<details>
<summary>Solution</summary>

$1 + 0.9 \times 6 = 6.4$.

</details>

**2.** On average how many times is each step used in training if the memory is 20,000, the batch 64, and we train once per step?

<details>
<summary>Solution</summary>

Each step stays in memory for 20,000 steps, and each step we draw 64 of 20,000: about $20000 \times 64 / 20000 = 64$ times.

</details>

**3.** Why does DQN need exploration even though it learns from memory?

<details>
<summary>Solution</summary>

Because the memory holds only what the agent tried; without exploration no new experiences enter it.

</details>

## Summary

- DQN: a neural network estimating Q for continuous states.
- The replay memory breaks correlation, and the target network fixes the target.
- We measured: DQN reached the solved level, but its curve swung clearly.
- A hand rule solves this problem; DQN's value is in problems whose rule is unknown.

## References

1. Mnih et al. (2015), [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236)
2. van Hasselt, Guez & Silver (2015), [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461)
3. Barto, Sutton & Anderson (1983), [Neuronlike adaptive elements that can solve difficult learning control problems](https://doi.org/10.1109/TSMC.1983.6313077)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/04-deep-q-networks.md) · [Previous: Q-learning from scratch](../15-reinforcement-learning/03-q-learning.md) · [Next: Policy gradients](../15-reinforcement-learning/05-policy-gradients.md)
<!-- /nav -->
