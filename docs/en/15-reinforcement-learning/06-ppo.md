<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/06-ppo.md) · [Previous: Policy gradients](../15-reinforcement-learning/05-policy-gradients.md) · [Next: RLHF: learning from human preference](../15-reinforcement-learning/07-rlhf.md)
<!-- /nav -->

# PPO

## What you will learn

- Why simple policy gradient methods collapse, and how PPO prevents it.
- The probability ratio and clipping: a limit on how much the policy changes per update.
- The value function as a baseline, and reusing data for several passes.

## The problem

We saw REINFORCE rise and then collapse: one big update spoils a good policy. Lower the learning rate and learning becomes very slow, and we throw the data away after just one update. We want a method that takes the biggest safe step: improve the policy as much as the data allows, without straying so far from the policy that collected it that the data becomes misleading. This same method is how ChatGPT and similar models are tuned in RLHF.

## An everyday example

A driver learning on a mountain road: they can improve their driving at every bend, but if they change their style suddenly and sharply based on a single bend, they might go over the edge. The wise thing is to adjust a little each time, then see the result and adjust again. PPO puts up a "guard rail" that prevents big adjustments.

## The idea in a picture

```mermaid
flowchart TB
    C["Collect 2000 steps with the current policy"] --> A["Advantage = return − state value"]
    A --> U["10 update passes on the same data"]
    U --> K["Clip the ratio between 0.8 and 1.2"]
    K --> C
```

## Explanation

**The probability ratio.** After collecting data with an old policy $\pi_{\text{old}}$, we compare the new policy with it for each action: $\rho = \pi_{\text{new}}(a \mid s) / \pi_{\text{old}}(a \mid s)$. If $\rho = 1.5$, the new policy picks this action 50% more often. The basic objective: maximise $\rho \cdot A$, where $A$ is the "advantage": how much better this action was than usual.

**Clipping.** The problem is that maximising $\rho \cdot A$ without limit pushes $\rho$ to huge values. PPO clips the ratio: the objective is $\min(\rho A, \text{clip}(\rho, 1 - \epsilon, 1 + \epsilon) A)$ with $\epsilon = 0.2$. Once a good action becomes 20% more likely, there is no gain from raising it further, so the gradient stops. Taking the smaller means we never reward straying, but we do penalise it if it is harmful. The result: limited, safe steps.

**The value function.** Instead of subtracting the mean return as in REINFORCE, we train a second network $V(s)$ that predicts the return from each state, and the advantage is $A = G - V(s)$: was the return better than we expect from this particular state? This is a much smarter baseline. And since clipping protects us, we can reuse the same data for ten update passes instead of one.

**Why did PPO spread?** OpenAI introduced it in 2017 as a simpler alternative to the mathematically complex TRPO. It works well on many problems with similar settings and is easy to implement. So it became the default choice in robotics and games, and then in RLHF for language models: InstructGPT and ChatGPT were tuned with it.

## Work it out by hand

An action with advantage $A = 2$. If $\rho = 1.5$: $\rho A = 3$, the clipped term $1.2 \times 2 = 2.4$, and the smaller is $2.4$: constant however much $\rho$ grows, so no gradient pushes further. An action with advantage $A = -2$ and $\rho = 0.5$: $\rho A = -1$, the clipped term $0.8 \times (-2) = -1.6$, the smaller $-1.6$: also constant, so we do not push its probability to zero in one update.

## Try it in code

```python
import numpy as np
import torch
from torch import nn
from labs.cartpole import CartPole, evaluate

torch.set_num_threads(1)                                      # RL is sensitive to the tiniest numeric difference; one thread fixes the result on a given machine

def clipped(ratio, advantage, epsilon=0.2):
    return torch.min(ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)

ratios = torch.tensor([0.5, 1.0, 1.5, 3.0])
print("objective for advantage +2 at ratios 0.5, 1, 1.5, 3:", [round(v, 2) for v in clipped(ratios, torch.tensor(2.0)).tolist()])
print("objective for advantage -2 at the same ratios:      ", [round(v, 2) for v in clipped(ratios, torch.tensor(-2.0)).tolist()])

def returns(rewards, gamma=0.99):
    out, running = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        out[t] = running
    return out

def play(env, policy):
    observation, states, actions, rewards, done = env.reset(), [], [], [], False
    while not done:
        with torch.no_grad():
            action = int(torch.multinomial(policy(torch.tensor(observation)).softmax(-1), 1))
        states.append(observation)
        actions.append(action)
        observation, reward, done = env.step(action)
        rewards.append(reward)
    return states, actions, returns(rewards)

torch.manual_seed(0)
env = CartPole(1)
policy = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
value = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 1))
optimizer = torch.optim.Adam([*policy.parameters(), *value.parameters()], 3e-3)
history = []
for iteration in range(1, 41):
    S, A, G = [], [], []
    while len(A) < 2000:                                       # collect at least 2000 steps
        s, a, g = play(env, policy)
        S += s
        A += a
        G += list(g)
    S, A, G = torch.tensor(np.array(S)), torch.tensor(A), torch.tensor(G, dtype=torch.float32)
    with torch.no_grad():
        old = policy(S).log_softmax(-1)[torch.arange(len(A)), A]
        advantage = G - value(S)[:, 0]                         # better than we expect from this state?
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    for epoch in range(10):                                    # ten passes over the same data
        for batch in torch.randperm(len(A)).split(256):
            new = policy(S[batch]).log_softmax(-1)[torch.arange(len(batch)), A[batch]]
            ratio = (new - old[batch]).exp()
            policy_loss = -clipped(ratio, advantage[batch]).mean()
            value_loss = ((value(S[batch])[:, 0] - G[batch]) ** 2).mean() / 100
            optimizer.zero_grad()
            (policy_loss + value_loss).backward()
            optimizer.step()
    if iteration % 5 == 0:
        history.append(evaluate(lambda o: int(policy(torch.tensor(o)).argmax())))
print("PPO reached 475+ steps at some evaluation:", max(history) >= 475)
print("PPO's last two evaluations both at 400+ steps:", min(history[-2:]) >= 400)
```

```text
objective for advantage +2 at ratios 0.5, 1, 1.5, 3: [1.0, 2.0, 2.4, 2.4]
objective for advantage -2 at the same ratios:       [-1.6, -2.0, -3.0, -6.0]
PPO reached 475+ steps at some evaluation: True
PPO's last two evaluations both at 400+ steps: True
```

The computation matches our hand calculation: with a positive advantage the objective stops growing past $\rho = 1.2$, and with a negative advantage it stops falling below $\rho = 0.8$. And PPO on the cart-pole got near the maximum and stayed there until the last evaluations. Here is its curve every five iterations on our machine; compare it with REINFORCE's swings in the previous lesson:

<!-- skip: reinforcement learning curves change with tiny floating-point differences between machines -->
```python
print("evaluations every 5 iterations:", [round(h) for h in history])
```

```text
evaluations every 5 iterations: [203, 416, 492, 500, 500, 500, 500, 500]
```

The curve rises and stays high. The policy never changed by more than 20% for any action in any update, so there was no "jump" into a bad region. And each batch of data was used ten times, so learning is efficient despite the caution. This balance between safety and efficiency is why PPO spread.

## Common mistakes

- **Too large an $\epsilon$.** The guard rail disappears, and instability returns.
- **Too many update passes over the same data.** The policy drifts despite clipping; monitor the KL divergence.
- **Forgetting to normalise the advantage.** The gradient's scale varies a lot between batches.
- **Computing the old probabilities after updating.** They must be saved before the first update.
- **The value loss dominating the policy loss.** Balance them with a coefficient.

## Exercises

**1.** $A = 1$, $\rho = 1.1$, $\epsilon = 0.2$. What is the clipped objective?

<details>
<summary>Solution</summary>

$\min(1.1, 1.1) = 1.1$: within the bounds, so no clipping.

</details>

**2.** Why can PPO reuse data while REINFORCE cannot?

<details>
<summary>Solution</summary>

Because the ratio corrects for the difference between the new and old policies, and clipping prevents the large drift that would make the correction unreliable.

</details>

**3.** What does a negative advantage for an action mean?

<details>
<summary>Solution</summary>

That the return after it was lower than the value function expects from that state, so its probability is lowered.

</details>

## Summary

- PPO clips the probability ratio, limiting the policy change per update.
- The value function gives a more precise advantage than the mean return.
- Clipping allows reusing data for several passes.
- We measured: PPO got near the maximum and stayed stable, unlike REINFORCE.

## References

1. Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
2. Schulman et al. (2015), [Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477)
3. Huang et al. (2022), [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/15-reinforcement-learning/06-ppo.md) · [Previous: Policy gradients](../15-reinforcement-learning/05-policy-gradients.md) · [Next: RLHF: learning from human preference](../15-reinforcement-learning/07-rlhf.md)
<!-- /nav -->
