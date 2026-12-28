<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/01-agent-and-reward.md) · [Previous: Build a tiny multimodal model](../14-multimodal/04-build-tiny-multimodal.md) · [Next: Exploration versus exploitation](../15-reinforcement-learning/02-bandits.md)
<!-- /nav -->

# Agent, environment and reward

## What you will learn

- The parts of reinforcement learning: agent, environment, state, action, reward.
- The discounted return, and why we prefer near rewards to far ones.
- The Bellman equation, and computing the optimal values of a small grid world by value iteration.

## The problem

In supervised learning we give the model the correct answer for every example. But how do you teach a robot to walk, or a program to play a board game? No one knows "the correct move" at every moment. We only know the outcome: the robot fell, or the program won, often after many steps. The problem: how do we learn, from a delayed reward, which earlier actions were good?

## An everyday example

Training a dog: you do not explain what to do, you give it a treat when it sits. At first it tries random things, and when it sits by chance and is rewarded, it becomes more likely to sit next time. And if the reward comes after a chain of actions, like fetching a ball, it must understand that each step in the chain contributed.

## The idea in a picture

```mermaid
flowchart LR
    A["Agent"] -->|"action a"| E["Environment"]
    E -->|"new state s′"| A
    E -->|"reward r"| A
```

## Explanation

**The loop.** At each step the agent sees a state $s$, chooses an action $a$, and the environment gives it a reward $r$ and a new state $s'$. The "policy" $\pi$ is the agent's rule for choosing an action in each state. Its goal is not the biggest reward now but the biggest total of rewards over time.

**The discounted return.** $G = r_1 + \gamma r_2 + \gamma^2 r_3 + \dots$ where $\gamma$ between 0 and 1 is the "discount factor". $\gamma = 0.9$ means a reward one step away is worth 90% of its value now, and ten steps away only 35%. This keeps the total finite in long tasks and reflects that the future is less certain.

**Value.** A state's value $V(s)$ is the expected return if we start there and follow some policy. A state near the goal has high value, one beside a pit low value. If we knew the optimal value of every state, the best action would simply be: move to the next state with the highest value.

**The Bellman equation.** The optimal value satisfies: $V^*(s) = \max_a [r(s, a) + \gamma V^*(s')]$. That is: my state's value = the best I can do of (this step's reward + the discounted value of what follows). If we know the environment's rules, we compute values by "value iteration": start with zeros and apply the equation to every state repeatedly until it settles. The next lessons handle the harder case: when we do not know the rules and learn from experience.

## Work it out by hand

Rewards $[0, 0, 1]$ with $\gamma = 0.9$: $G = 0 + 0.9 \times 0 + 0.81 \times 1 = 0.81$. The longer path $[0, 0, 0, 0, 1]$: $0.9^4 = 0.656$. Discounting makes the agent prefer the shorter path to the same reward. Bellman for the cell beside the goal: $V = 1 + 0.9 \times 0 = 1$, and the one before it: $V = 0 + 0.9 \times 1 = 0.9$.

## Try it in code

```python
import numpy as np

def discounted(rewards, gamma=0.9):
    return sum(r * gamma ** i for i, r in enumerate(rewards))

print("return of [0, 0, 1]:", round(discounted([0, 0, 1]), 3), "| of [0, 0, 0, 0, 1]:", round(discounted([0, 0, 0, 0, 1]), 3))

GRID = ["....G",
        ".#.#P",
        ".....",
        "S.#.."]                                                  # G goal +1, P pit -1, # wall
MOVES = {"^": (-1, 0), ">": (0, 1), "v": (1, 0), "<": (0, -1)}
H, W = len(GRID), len(GRID[0])

def step(state, move):
    r, c = state
    dr, dc = MOVES[move]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < H and 0 <= nc < W) or GRID[nr][nc] == "#":
        nr, nc = r, c                                             # hitting a wall: stay put
    reward = {"G": 1.0, "P": -1.0}.get(GRID[nr][nc], -0.04)       # a small cost per step
    return (nr, nc), reward

def terminal(state):
    return GRID[state[0]][state[1]] in "GP"

V = np.zeros((H, W))
for sweep in range(1, 100):
    new = V.copy()
    for r in range(H):
        for c in range(W):
            if GRID[r][c] == "#" or terminal((r, c)):
                continue
            options = []
            for m in MOVES:
                (nr, nc), reward = step((r, c), m)
                options.append(reward + 0.9 * (0 if terminal((nr, nc)) else V[nr, nc]))   # the Bellman equation
            new[r, c] = max(options)
    change = np.abs(new - V).max()
    V = new
    if change < 1e-6:
        break
print(f"value iteration settled after {sweep} sweeps")
for r in range(H):
    print("   " + " ".join(f"{V[r, c]:5.2f}" if GRID[r][c] not in "#GP" else f"  {GRID[r][c]}  " for c in range(W)))

def best_move(state):
    return max(MOVES, key=lambda m: step(state, m)[1] + 0.9 * (0 if terminal(step(state, m)[0]) else V[step(state, m)[0]]))
print("optimal policy:")
for r in range(H):
    print("   " + " ".join(GRID[r][c] if GRID[r][c] in "#GP" else best_move((r, c)) for c in range(W)))

rng = np.random.default_rng(0)
def episode(policy):
    state, rewards = (3, 0), []
    while not terminal(state) and len(rewards) < 100:
        state, reward = step(state, policy(state))
        rewards.append(reward)
    return discounted(rewards)
random_return = np.mean([episode(lambda s: rng.choice(list(MOVES))) for _ in range(2000)])
print(f"average return from S: random policy {random_return:.2f}, optimal policy {episode(best_move):.2f}, value table says {V[3, 0]:.2f}")
```

```text
return of [0, 0, 1]: 0.81 | of [0, 0, 0, 0, 1]: 0.656
value iteration settled after 8 sweeps
    0.62  0.73  0.86  1.00   G
    0.52   #    0.73   #     P
    0.43  0.52  0.62  0.52  0.43
    0.34  0.43   #    0.43  0.34
optimal policy:
   > > > > G
   ^ # ^ # P
   ^ > ^ < <
   ^ ^ # ^ ^
average return from S: random policy -0.39, optimal policy 0.34, value table says 0.34
```

Value iteration settled after a few sweeps. The table shows values falling as we move away from the goal, and dropping near the pit. The optimal policy, extracted from the values alone, leads from the start to the goal by the shortest path and avoids the pit. The actual return of following it matches what the table's cell says exactly, while the random policy gives a negative return because it wanders and sometimes falls into the pit.

## Common mistakes

- **A reward that rewards the wrong thing.** The agent finds the easiest path to the reward, not what you meant.
- **Too small a $\gamma$.** The agent is short-sighted and ignores far rewards.
- **Forgetting the step cost.** The agent may wander forever.
- **Confusing reward with value.** Reward is immediate, value an expected total of the future.
- **Thinking value iteration always works.** It needs the environment's rules and a small number of states.

## Exercises

**1.** Compute the discounted return of $[1, 1, 1]$ with $\gamma = 0.5$.

<details>
<summary>Solution</summary>

$1 + 0.5 + 0.25 = 1.75$.

</details>

**2.** A cell whose best neighbour has value 0.8, with step cost $-0.04$ and $\gamma = 0.9$. What is its value by Bellman?

<details>
<summary>Solution</summary>

$-0.04 + 0.9 \times 0.8 = 0.68$.

</details>

**3.** Why can we not use value iteration to teach a real robot to walk?

<details>
<summary>Solution</summary>

Because we do not know the environment's rules exactly, and the states are continuous and infinite in number.

</details>

## Summary

- The agent interacts with the environment and learns from reward.
- The goal is the biggest discounted return, not the biggest immediate reward.
- The Bellman equation links a state's value to the values after it.
- We measured: value iteration gave an optimal policy whose return matches the table; the random one is negative.

## References

1. Sutton & Barto (2018), [Reinforcement Learning: An Introduction, 2nd edition](http://incompleteideas.net/book/the-book-2nd.html)
2. Bellman (1952), [On the Theory of Dynamic Programming](https://doi.org/10.1073/pnas.38.8.716)
3. Silver (2015), [UCL Course on Reinforcement Learning](https://www.davidsilver.uk/teaching/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/01-agent-and-reward.md) · [Previous: Build a tiny multimodal model](../14-multimodal/04-build-tiny-multimodal.md) · [Next: Exploration versus exploitation](../15-reinforcement-learning/02-bandits.md)
<!-- /nav -->
