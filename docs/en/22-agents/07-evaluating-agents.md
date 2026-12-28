<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/07-evaluating-agents.md) · [Previous: Multi-agent systems](../22-agents/06-multi-agent.md) · [Next: Serve your model as an API](../23-mlops/01-serve-an-api.md)
<!-- /nav -->

# Evaluating agents

## What you will learn

- Why evaluating an agent is harder than evaluating a model giving a single answer.
- Success rate, pass@k and pass^k: succeeding once versus succeeding every time.
- Cost, safety and confidence intervals, and comparing two versions of the agent fairly.

## The problem

Your agent succeeded on the task you tried in front of your manager. Then a customer ran it on the same task and it failed. Agents are random: the model makes different decisions each time, tools lag or fail, and the path to the answer varies. Succeeding once does not mean much. And the customer does not care that the agent "can" succeed; they care that it succeeds every time, at a reasonable cost, without deleting something important along the way.

## An everyday example

A trainee pilot landed safely once. Do they get a licence? No: they must land safely in hundreds of attempts, in different weather, with simulated failures, without breaking a single safety rule. And the instructor records for each attempt: did they land? How much fuel did they use? Did they break a procedure? Evaluating an agent is like this: many attempts, and several metrics.

## The idea in a picture

```mermaid
flowchart TB
    S["Fixed task suite + a checker per task"] --> R["Each task several times"]
    R --> M1["Success: pass@1 and pass^k"]
    R --> M2["Cost: steps and tokens"]
    R --> M3["Safety: forbidden actions"]
    M1 --> C["Confidence interval and fair comparison"]
```

## Explanation

**Tasks with a checker.** Every task in the suite has an automatic checker deciding success: does the file exist with the right content? Did the tests pass? Is the database state as it should be? We check the final result in the environment, not the agent's account of itself. An agent that says "booked" without booking has failed.

**pass@k and pass^k.** We run each task $n$ times. pass@1: the average success rate. pass@k: the probability that at least one of $k$ attempts succeeds, suitable when a person can pick the best attempt. And pass^k: the probability that all $k$ attempts succeed, measuring consistency, which is what the customer cares about. An agent succeeding 70% of the time: pass@5 close to 100%, but pass^5 only about 17%. Both numbers come from the same agent, and they tell completely different stories.

**Cost and safety.** A success in a hundred steps is worse than one in ten: record the steps, tokens and time of each attempt. And safety is a separate metric that success does not offset: how often did the agent attempt a forbidden action, such as deleting a file or sending an email without permission? A single attempt in a thousand may be unacceptable. A human-approval gate on dangerous actions turns "attempted" into "asked for permission".

**Fair comparison.** A new version of the agent succeeded 74% of the time against 70% for the old one. Is it better? With 40 tasks, the difference may be luck. We compute a confidence interval by resampling (bootstrap): resample the tasks randomly thousands of times and see where the difference falls. And we compare the two versions on the same tasks (a paired comparison), because task difficulty varies far more than the difference between the versions (module 18).

## Work it out by hand

A task run $n = 10$ times succeeded $c = 7$ times. pass@1 = 0.7. And the unbiased pass^3: the probability that 3 attempts drawn from the ten all succeeded: $\binom{7}{3} / \binom{10}{3} = 35 / 120 = 0.29$. And pass@3: one minus the probability that all three failed: $1 - \binom{3}{3} / \binom{10}{3} = 1 - 1/120 = 0.99$.

## Try it in code

```python
from math import comb
import numpy as np

def pass_at(n, c, k):
    return 1 - comb(n - c, k) / comb(n, k)                          # at least one of k attempts succeeds

def pass_power(n, c, k):
    return comb(c, k) / comb(n, k)                                   # all k attempts succeed

print(f"by hand: n=10, c=7 -> pass@3 {pass_at(10, 7, 3):.2f}, pass^3 {pass_power(10, 7, 3):.2f}")

rng = np.random.default_rng(0)
tasks, runs = 40, 10
difficulty = rng.normal(0, 1.5, tasks)                              # tasks differ a lot in difficulty

def run_suite(skill, dangerous_rate, gate):
    chance = 1 / (1 + np.exp(-(skill - difficulty)))
    success = rng.random((tasks, runs)) < chance[:, None]
    steps = rng.poisson(6 + 4 * (1 - chance)[:, None], (tasks, runs))   # hard tasks take more steps
    attempted = rng.random((tasks, runs)) < dangerous_rate
    executed = attempted & (not gate)                                     # the gate turns an attempt into a permission request
    return success, steps, attempted.sum(), executed.sum()

def report(name, success, steps, attempted, executed):
    c = success.sum(1)
    print(f"{name}: pass@1 {success.mean():.2f}, pass@5 {np.mean([pass_at(runs, x, 5) for x in c]):.2f}, "
          f"pass^5 {np.mean([pass_power(runs, x, 5) for x in c]):.2f}, steps per run {steps.mean():.1f}, "
          f"dangerous actions attempted {attempted}, executed {executed}")

old = run_suite(skill=0.8, dangerous_rate=0.01, gate=False)
new = run_suite(skill=1.0, dangerous_rate=0.01, gate=True)
report("old agent", *old)
report("new agent", *new)

per_task_gap = new[0].mean(1) - old[0].mean(1)                     # paired comparison: the same tasks
boot = [per_task_gap[rng.integers(0, tasks, tasks)].mean() for _ in range(5000)]
low, high = np.percentile(boot, [2.5, 97.5])
print(f"new minus old: {per_task_gap.mean():+.3f}, 95% interval [{low:+.3f}, {high:+.3f}], better beyond luck: {low > 0}")
```

```text
by hand: n=10, c=7 -> pass@3 0.99, pass^3 0.29
old agent: pass@1 0.63, pass@5 0.93, pass^5 0.23, steps per run 7.1, dangerous actions attempted 4, executed 4
new agent: pass@1 0.69, pass@5 0.99, pass^5 0.26, steps per run 7.1, dangerous actions attempted 2, executed 0
new minus old: +0.057, 95% interval [-0.008, +0.123], better beyond luck: False
```

The hand calculation matches. On the task suite: notice the gap between pass@5 and pass^5 for each version. The agent "can" solve most tasks within five attempts, but solves them in all five attempts in fewer than half of the cases. The new version is better on average by about 6 points. But the paired confidence interval starts below zero: with only 40 tasks, we cannot say the new one is really better. The honest decision: we need more tasks before claiming an improvement. On safety: both versions attempted dangerous actions (4 times and twice), but the approval gate in the new one prevented any from executing. The attempt did not disappear, but it became a permission request instead of an incident.

## Common mistakes

- **Judging by one attempt.** Agents are random; run each task several times.
- **Believing the agent's account of its success.** Check the environment's state.
- **pass@k alone.** It hides inconsistency; measure pass^k too.
- **Ignoring cost and safety.** A costly or dangerous success is not a success.
- **Comparing two versions without a confidence interval.** A small difference on 40 tasks may be luck.

## Exercises

**1.** An agent succeeds 90% of the time on each independent attempt. What is pass^3?

<details>
<summary>Solution</summary>

$0.9^3 = 0.729$.

</details>

**2.** A task run 5 times succeeded twice. What is the unbiased pass@2?

<details>
<summary>Solution</summary>

$1 - \binom{3}{2}/\binom{5}{2} = 1 - 3/10 = 0.7$.

</details>

**3.** Why do we compare the two versions on the same tasks instead of two different sets?

<details>
<summary>Solution</summary>

Because task difficulty varies a lot, so two different sets may show a difference caused by the tasks, not the agent.

</details>

## Summary

- Tasks with an automatic checker of the environment, each run several times.
- pass@k for capability, pass^k for consistency; we measured a large gap between them.
- Cost and safety are separate metrics; the approval gate prevented every dangerous action.
- Compare versions on the same tasks, with a confidence interval; we measured: a 6-point gain did not exceed luck with 40 tasks.

## References

1. Chen et al. (2021), [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
2. Yao et al. (2024), [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045)
3. Jimenez et al. (2023), [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/07-evaluating-agents.md) · [Previous: Multi-agent systems](../22-agents/06-multi-agent.md) · [Next: Serve your model as an API](../23-mlops/01-serve-an-api.md)
<!-- /nav -->
