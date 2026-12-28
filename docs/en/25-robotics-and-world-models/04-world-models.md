<!-- nav -->
[Contents](README.md) · [العربية](../../ar/25-robotics-and-world-models/04-world-models.md) · [Previous: Simulation](../25-robotics-and-world-models/03-simulation.md) · [Next: JEPA](../25-robotics-and-world-models/05-jepa.md)
<!-- /nav -->

# World models

## What you will learn

- What a world model is: a model that learns "what will happen if I do this?" from experience.
- Planning with the model: trying many plans in imagination, and executing the best in reality (MPC).
- How the model's error accumulates with the length of imagination, and why we replan at every step, measured.

## The problem

In module 15, a DQN agent learned to balance the pole after tens of thousands of trial-and-error steps. It knew nothing about physics: it only learned which action gives more reward. People do not learn like this. When you carry a full cup of coffee, you imagine what will happen if you hurry, without spilling it ten times first. Can a model first learn how the world works, then plan in its head?

## An everyday example

A chess player thinks: "if I move the knight here, the bishop will take it, then I move the queen...". They try many moves in their head, on an imagined board, then make only one on the real board. And after the opponent replies, they think again from the new position. They do not commit to a long plan, because their prediction of the distant future is imprecise.

## The idea in a picture

```mermaid
flowchart TB
    D["Random play: (state, action) → next state"] --> M["Learned world model"]
    M --> I["Imagine 64 plans of 15 steps"]
    I --> B["Pick the lowest-cost plan"]
    B --> A["Execute only the first action"]
    A --> I
```

## Explanation

**Learning the model.** We collect transitions from any behaviour, even random: the state, the action, and the next state. Then we learn a function predicting the change: $\Delta s = f(s, a)$. This is ordinary supervised learning (module 04): the input is a state and an action, and the target is the change. And since the data needs no reward and no good behaviour, it can be collected from cheap random play. In CartPole near upright, the physics is almost linear, so linear regression suffices. In complex worlds we use neural networks.

**Planning with the model (MPC).** "Model predictive control": at every step, we generate many random plans (64 plans, each 15 actions), imagine each plan with the model, compute its cost (the pole's angle away from upright), then execute only the first action of the best plan. At the next step we redo everything from the new real state. Replanning continuously corrects the model's errors, just as the robot corrects its error in lesson 01.

**Error accumulation.** The model errs a little at each step, and in imagination it builds each step on its previous prediction, not on reality, so the error accumulates. That is why very long imagination is unreliable. Modern systems such as Dreamer learn the model in a compressed "latent space" instead of pixels, and train the whole policy in imagination. This is the idea of "world models" that many see as a path to intelligence that understands physics and plans.

## Work it out by hand

The model errs on the angle by 1% of the change at each step. The change per step is about 0.01 radians, so the error is 0.0001. After one step: 0.0001. But the error feeds into the next step: a pole tilted slightly more falls faster, so the error grows. If it doubled every 5 steps, after 30 steps it would be $0.0001 \times 2^6 = 0.0064$ radians. That is why we replan at every step instead of executing the whole long plan.

## Try it in code

```python
import numpy as np
from labs.cartpole import CartPole, evaluate

rng = np.random.default_rng(0)

def collect(episodes):
    env, states, actions, nexts, longest = CartPole(seed=0), [], [], [], 0
    for _ in range(episodes):
        state, done = env.reset(), False
        while not done:
            action = int(rng.integers(0, 2))                          # random play: no reward, no skill
            following, _, done = env.step(action)
            states.append(state), actions.append(action), nexts.append(following)
            state = following
        longest = max(longest, env.steps)
    return np.array(states), np.array(actions), np.array(nexts), longest

def features(states, actions):
    return np.column_stack([states, 2 * actions - 1, np.ones(len(states))])

def learn(episodes):
    states, actions, nexts, longest = collect(episodes)
    weights, *_ = np.linalg.lstsq(features(states, actions), nexts - states, rcond=None)   # predict the change: Δs = f(s, a)
    return weights, len(states), longest

def imagine(weights, states, actions):
    return states + features(states, actions) @ weights

def planner(weights, plans=64, horizon=15):
    plan_rng = np.random.default_rng(1)
    def act(observation):
        candidates = plan_rng.integers(0, 2, (plans, horizon))
        state, cost = np.repeat(observation[None], plans, 0), np.zeros(plans)
        for t in range(horizon):
            state = imagine(weights, state, candidates[:, t])          # all plans together, in imagination
            cost += state[:, 2] ** 2 + 0.01 * state[:, 0] ** 2
        return int(candidates[cost.argmin(), 0])                     # execute only the first action, then replan
    return act

models = {episodes: learn(episodes) for episodes in (1, 200)}
weights, transitions, longest = models[200]
print(f"world model learned from {transitions} random transitions; the longest random episode lasted {longest} of 500 steps")

env = CartPole(seed=7)
real = [env.reset()]
actions = rng.integers(0, 2, 30)
for action in actions:
    real.append(env.step(action)[0])
dream = real[0][None]
for step, action in enumerate(actions, 1):
    dream = imagine(weights, dream, np.array([action]))              # imagination builds on itself, not on reality
    if step in (1, 10, 30):
        print(f"imagined {step:2} steps ahead: angle error {np.degrees(abs(dream[0, 2] - real[step][2])):.2f} degrees")

print(f"random policy: {evaluate(lambda o: int(rng.integers(0, 2))):.0f} steps")
for episodes, (w, n, _) in models.items():
    steps = evaluate(planner(w))                                      # a judgement, not a number: a tiny floating-point difference across machines changes a plan or two
    print(f"planning with a model from {episodes:3} random episodes ({n:4} transitions): at least 450 of 500 steps: {steps >= 450}")
```

```text
world model learned from 4655 random transitions; the longest random episode lasted 68 of 500 steps
imagined  1 steps ahead: angle error 0.00 degrees
imagined 10 steps ahead: angle error 0.01 degrees
imagined 30 steps ahead: angle error 0.22 degrees
random policy: 23 steps
planning with a model from   1 random episodes (  18 transitions): at least 450 of 500 steps: True
planning with a model from 200 random episodes (4655 transitions): at least 450 of 500 steps: True
```

The model learned from random play only, and never saw a pole stay upright for long. Its one-step prediction is almost perfect, but the error grows as imagination lengthens: from almost zero to a fraction of a degree after 30 steps. Still, planning with short imagination and replanning at every step balanced the pole for nearly the maximum, while the random policy did not pass a few dozen steps. And even a model from a single random episode, fewer than 20 transitions, balanced the pole like the 200-episode model, because CartPole's physics near upright is almost linear: a small equation needs few points. In more complex worlds, models need far more data. Compare this with the thousands of episodes DQN needed in module 15: knowing how the world works saves many trials.

## Common mistakes

- **Executing the whole long plan.** The model's error accumulates; replan.
- **Too long an imagination.** Distant prediction is unreliable.
- **Data that does not cover the important states.** The model errs where it has not seen.
- **Trusting the model outside its data range.** The planner exploits its errors and finds impossible "plans".
- **A linear model for a non-linear world far from the operating point.** It is enough only near upright.

## Exercises

**1.** 64 plans, each 15 steps. How many times is the model called to choose one action?

<details>
<summary>Solution</summary>

$64 \times 15 = 960$ predictions (executed as 15 vectorised calls for all plans together).

</details>

**2.** Why does learning the world model need no reward?

<details>
<summary>Solution</summary>

Because it only predicts the next state; the reward or cost is used later in planning, and can be changed without relearning the model.

</details>

**3.** Change the cost function so the pole stays upright and the cart near position 1 instead of 0.

<details>
<summary>Solution</summary>

`cost += state[:, 2] ** 2 + 0.01 * (state[:, 0] - 1) ** 2`; the model itself does not change.

</details>

## Summary

- A world model predicts the next state, and is learned from any experience, even random.
- MPC: imagine many plans, execute the first action of the best, and replan.
- We measured: imagination's error grows with length, but replanning balanced the pole for nearly 500 steps.

## References

1. Ha & Schmidhuber (2018), [World Models](https://arxiv.org/abs/1803.10122)
2. Hafner et al. (2023), [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104)
3. Nagabandi et al. (2017), [Neural Network Dynamics for Model-Based Deep Reinforcement Learning with Model-Free Fine-Tuning](https://arxiv.org/abs/1708.02596)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/25-robotics-and-world-models/04-world-models.md) · [Previous: Simulation](../25-robotics-and-world-models/03-simulation.md) · [Next: JEPA](../25-robotics-and-world-models/05-jepa.md)
<!-- /nav -->
