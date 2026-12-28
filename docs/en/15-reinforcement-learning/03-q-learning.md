<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/03-q-learning.md) · [Previous: Exploration versus exploitation](../15-reinforcement-learning/02-bandits.md) · [Next: Deep Q-networks](../15-reinforcement-learning/04-deep-q-networks.md)
<!-- /nav -->

# Q-learning from scratch

## What you will learn

- Learning from experience without knowing the environment's rules: temporal difference.
- Q-learning and SARSA: learning about the optimal policy versus the policy being followed.
- The classic "cliff walking" experiment: a shorter path or a safe path?

## The problem

Value iteration in the first lesson needed us to know what happens for every action in every state. In reality we do not: a robot has no exact model of the world. It must learn by experience: do something, see the result, update its estimates. And how does it learn an action's value before the whole attempt ends and it knows the final return?

## An everyday example

You drive to work expecting to arrive in 30 minutes. After 10 minutes you hit unexpected traffic, and immediately revise your estimate to 40 minutes, without waiting to arrive. You update your old estimate with your new one. This is "temporal difference": learning from a slightly better estimate at the next step.

## The idea in a picture

```mermaid
flowchart LR
    S["State s, action a"] --> R["Reward r, state s′"]
    R --> QL["Q-learning: target<br/>r + γ·max Q(s′, ·)"]
    R --> SA["SARSA: target<br/>r + γ·Q(s′, a′)<br/>for the action actually chosen"]
```

## Explanation

**Action value.** Instead of $V(s)$ we learn $Q(s, a)$: the expected return if we take $a$ in state $s$ and then behave well. Its advantage is that the best action is read directly: $\arg\max_a Q(s, a)$, without needing to know where each action leads.

**Q-learning.** After each step $(s, a, r, s')$ we update: $Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$. The bracketed term is the "temporal-difference error": the gap between our old estimate and a better one that uses the real reward. We use $\max$ because we assume we will behave optimally afterwards, even if we are exploring now. So Q-learning learns the optimal policy's values whatever policy it experiments with (off-policy).

**SARSA.** The only difference: instead of $\max$ we use the value of the action $a'$ we will actually choose, including random exploration. Its name comes from the five: $s, a, r, s', a'$. SARSA learns the values of the policy it actually follows (on-policy), exploration mistakes included.

**Why does the difference matter?** In "cliff walking": a 4×12 grid, start and goal on the bottom row, and a cliff between them: falling costs $-100$ and returns you to the start, and every step costs $-1$. The shortest path walks right along the cliff edge. Q-learning learns it because it assumes optimal behaviour. But with 10% exploration, a random step at the edge means falling. SARSA "knows" it will explore, so it learns a path further from the edge: longer, but safer while learning.

## Work it out by hand

$Q(s, \rightarrow) = -5$, $\alpha = 0.5$, $\gamma = 1$. The step gave $r = -1$ and the next state's values are $[-4, -6, -100, -5]$. Q-learning: target $-1 + (-4) = -5$, update $-5 + 0.5 \times 0 = -5$. SARSA, with the randomly chosen next action being the third: target $-1 + (-100) = -101$, update $-5 + 0.5 \times (-96) = -53$. SARSA learned this state is dangerous because of exploration.

## Try it in code

```python
import numpy as np

H, W, START, GOAL = 4, 12, (3, 0), (3, 11)
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]

def step(state, action):
    r, c = state
    dr, dc = MOVES[action]
    r, c = min(max(r + dr, 0), H - 1), min(max(c + dc, 0), W - 1)
    if r == 3 and 0 < c < 11:
        return START, -100, False                              # fell off the cliff
    return (r, c), -1, (r, c) == GOAL

def learn(method, episodes=1000, alpha=0.5, epsilon=0.1, seed=0):
    rng, Q, totals = np.random.default_rng(seed), np.zeros((H, W, 4)), []
    choose = lambda s: int(rng.integers(4)) if rng.random() < epsilon else int(Q[s].argmax())
    for episode in range(episodes):
        state, total, done, steps = START, 0, False, 0
        action = choose(state)
        while not done and steps < 1000:
            nxt, reward, done = step(state, action)
            nxt_action = choose(nxt)
            follow = Q[nxt].max() if method == "Q-learning" else Q[nxt][nxt_action]   # the only difference between the two
            Q[state][action] += alpha * (reward + (0 if done else follow) - Q[state][action])
            state, action, total, steps = nxt, nxt_action, total + reward, steps + 1
        totals.append(total)
    state, path = START, [START]
    while state != GOAL and len(path) < 60:
        state = step(state, int(Q[state].argmax()))[0]
        path.append(state)
    return np.mean(totals[-100:]), path

for method in ("Q-learning", "SARSA"):
    online, path = learn(method)
    closest_row_to_cliff = max(r for r, c in path if 0 < c < 11)              # above the cliff only
    print(f"{method:10}: greedy path {len(path) - 1} steps, closest approach to the cliff: row {closest_row_to_cliff} "
          f"({'right on the edge' if closest_row_to_cliff == 2 else 'kept away'}), average return while learning {online:.0f}")
    grid = [["." for _ in range(W)] for _ in range(H)]
    for r, c in path:
        grid[r][c] = "o"
    for c in range(1, 11):
        grid[3][c] = "x"
    print("\n".join("   " + "".join(row) for row in grid))
```

```text
Q-learning: greedy path 13 steps, closest approach to the cliff: row 2 (right on the edge), average return while learning -44
   ............
   ............
   oooooooooooo
   oxxxxxxxxxxo
SARSA     : greedy path 17 steps, closest approach to the cliff: row 1 (kept away), average return while learning -34
   .ooooooooooo
   oo.........o
   o..........o
   oxxxxxxxxxxo
```

The result is exactly the classic example from Sutton and Barto's book. Q-learning learned the shortest path, 13 steps right along the cliff edge. SARSA learned a 17-step path that climbs to the top of the grid, away from the edge. But look at the return while learning: SARSA is better, because Q-learning falls off the cliff whenever a random exploration step takes it over the edge. Which is "more correct"? If exploration will continue, as with a robot learning in the real world, the safe path is wiser.

## Common mistakes

- **Too large a learning rate $\alpha$ with random rewards.** Estimates swing and never settle.
- **No exploration.** Actions never tried never have their values learned.
- **A Q table for very many states.** It does not fit and most states are never visited; we need a network (next lesson).
- **Evaluating the policy with exploration on.** Measure the greedy policy alone too.
- **Updating a terminal state with the value after it.** A terminal state has no future.

## Exercises

**1.** $Q = 2$, $\alpha = 0.1$, $r = 1$, $\gamma = 0.9$, $\max Q(s') = 5$. What is the Q-learning update?

<details>
<summary>Solution</summary>

Target $1 + 4.5 = 5.5$, new value $2 + 0.1 \times 3.5 = 2.35$.

</details>

**2.** Why is Q-learning called "off-policy"?

<details>
<summary>Solution</summary>

Because it learns the optimal policy's values while acting with another, exploring policy.

</details>

**3.** If we lower $\varepsilon$ to zero gradually, what happens to SARSA's path?

<details>
<summary>Solution</summary>

It approaches the shortest path, because the risk of a random step disappears.

</details>

## Summary

- Temporal difference: update your estimate with the next step's estimate.
- Q-learning uses the best next action, SARSA the action actually chosen.
- We measured: Q-learning a 13-step path on the edge, SARSA a safe 17-step path.
- SARSA does better while learning because it accounts for its own exploration.

## References

1. Watkins & Dayan (1992), [Q-learning](https://doi.org/10.1007/BF00992698)
2. Sutton & Barto (2018), [Reinforcement Learning: An Introduction, chapter 6](http://incompleteideas.net/book/the-book-2nd.html)
3. van Seijen et al. (2009), [A Theoretical and Empirical Analysis of Expected Sarsa](https://doi.org/10.1109/ADPRL.2009.4927542)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/03-q-learning.md) · [Previous: Exploration versus exploitation](../15-reinforcement-learning/02-bandits.md) · [Next: Deep Q-networks](../15-reinforcement-learning/04-deep-q-networks.md)
<!-- /nav -->
