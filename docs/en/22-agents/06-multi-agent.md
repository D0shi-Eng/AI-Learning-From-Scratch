<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/06-multi-agent.md) · [Previous: MCP](../22-agents/05-mcp.md) · [Next: Evaluating agents](../22-agents/07-evaluating-agents.md)
<!-- /nav -->

# Multi-agent systems

## What you will learn

- When splitting work between several agents helps, and when it hurts.
- The orchestrator-and-workers pattern, the reviewer pattern, and the voting pattern.
- Why errors accumulate in a chain of agents, and how a reviewer stops them, measured.

## The problem

A big task, such as "write a report on the electric car market", needs searching many sources, analysing numbers, writing and reviewing. A single agent with a single context fills its context with search results and gets lost between roles. The attractive idea: a team of agents, each with a role. But every agent errs sometimes, and every handover between two agents is a chance for information to get lost. So is the team really better?

## An everyday example

An assembly line in a factory: ten stations, each doing its job right 95% of the time. Sounds excellent. But a part passes through all ten stations, so it comes out sound only if all succeed: $0.95^{10} \approx 60\%$. That is why factories put inspection stations between stages: a defective part is caught early and fixed, instead of passing through every station.

## The idea in a picture

```mermaid
flowchart TB
    O["Orchestrator: splits and merges"] --> W1["Worker 1"]
    O --> W2["Worker 2"]
    O --> W3["Worker 3"]
    W1 --> R["Reviewer: checks before merging"]
    W2 --> R
    W3 --> R
    R --> O
```

## Explanation

**Orchestrator and workers.** An orchestrator agent splits the task into independent parts, sends each part to a worker with a clean context, then merges the results. The real benefit: each worker sees only its part, so its context stays small and focused, and independent parts run in parallel and finish faster. This works when the parts are truly independent, such as searching ten different sources.

**Error accumulation.** In a chain, each agent builds on its predecessor's output. If each agent is right with probability $p$, the whole chain is right with probability $p^n$. Worse: the error does not stay small, because the next agent builds on it confidently. This is why long chains of agents are fragile, and every additional agent must justify its existence.

**The reviewer.** A reviewer agent checks each step's output before it passes, like the inspection station in the factory. If it finds an error, the step is redone. The reviewer does not catch every error, but even one catching 80% of errors changes the result a lot, as we will measure. And the best review uses a method independent of the solution (lesson 04), not just another agent reading and agreeing.

**Voting.** Several agents solve the same problem independently, and we take the majority answer, like majority voting in reasoning (module 11). It helps when errors are independent and each agent is better than chance. But it multiplies the cost, and does not help if the agents share the same error, such as copies of the same model with the same prompt.

## Work it out by hand

A chain of 5 agents, each right 95% of the time: $0.95^5 = 0.774$. With a reviewer after each step catching 80% of errors and the step redone once: the step fails only if it errs and the error is not caught ($0.05 \times 0.2 = 0.01$), or it is caught and the redo errs ($0.05 \times 0.8 \times 0.05 = 0.002$). The step succeeds with 0.988, and the chain with $0.988^5 = 0.94$.

## Try it in code

```python
from pathlib import Path
import numpy as np
from labs.rag import DOCS
from labs.toolkit import Tools

tools = Tools()

@tools.register
def count_words(path: str) -> int:
    """Count the words in one course file."""
    return len(Path(path).read_text(encoding="utf8").split())

def worker(name, paths):
    results = {p: tools.call({"tool": "count_words", "args": {"path": p}})["result"] for p in paths}   # the worker sees only its part
    print(f"  {name}: {len(paths)} files, {sum(results.values())} words")
    return results

def orchestrator(modules, workers=3):
    files = sorted(str(p) for m in modules for p in (DOCS / "en" / m).glob("0*.md"))
    shares = [files[i::workers] for i in range(workers)]               # independent parts: they run in parallel in a real system
    merged = {}
    for i, share in enumerate(shares, 1):
        merged.update(worker(f"worker {i}", share))
    return {m: Path(max((p for p in merged if Path(p).parent.name == m), key=merged.get)).stem for m in modules}

print("longest lesson per module:", orchestrator(["13-audio", "14-multimodal", "15-reinforcement-learning"]))

rng = np.random.default_rng(0)
trials, p = 20000, 0.95

def chain(n, review=None):
    correct = np.ones(trials, bool)
    calls = np.zeros(trials)
    for _ in range(n):
        ok = rng.random(trials) < p
        calls += 1
        if review:
            caught = ~ok & (rng.random(trials) < review)                 # the reviewer catches part of the errors
            calls += 1 + caught
            ok = np.where(caught, rng.random(trials) < p, ok)          # redo the step once
        correct &= ok
    return correct.mean(), calls.mean()

print()
for n in (1, 3, 5, 10):
    plain, plain_calls = chain(n)
    reviewed, reviewed_calls = chain(n, review=0.8)
    print(f"chain of {n:2}: alone {plain:.1%} ({plain_calls:.0f} calls), with reviewer {reviewed:.1%} ({reviewed_calls:.1f} calls)")

single = rng.random(trials) < 0.7
votes = (rng.random((trials, 5)) < 0.7).sum(1) >= 3                  # five independent agents, the majority wins
shared = np.repeat(rng.random((trials, 1)) < 0.7, 5, axis=1).sum(1) >= 3   # five copies sharing the same error
print(f"\none agent 70%: {single.mean():.1%}; vote of 5 independent: {votes.mean():.1%}; vote of 5 identical copies: {shared.mean():.1%}")
```

```text
  worker 1: 6 files, 8243 words
  worker 2: 5 files, 6353 words
  worker 3: 5 files, 6572 words
longest lesson per module: {'13-audio': '05-audio-classification', '14-multimodal': '02-clip', '15-reinforcement-learning': '07-rlhf'}

chain of  1: alone 95.0% (1 calls), with reviewer 98.8% (2.0 calls)
chain of  3: alone 85.8% (3 calls), with reviewer 96.4% (6.1 calls)
chain of  5: alone 77.1% (5 calls), with reviewer 94.0% (10.2 calls)
chain of 10: alone 60.1% (10 calls), with reviewer 88.8% (20.4 calls)

one agent 70%: 70.1%; vote of 5 independent: 83.7%; vote of 5 identical copies: 70.1%
```

The orchestrator split 16 files among three workers, each worker saw only its part, then merged the results. In the simulation: the chain alone collapses with length, from 95% for one agent to about 60% for ten, just as in the factory calculation. The reviewer kept it above 88% even with ten agents, at about twice the calls. In voting: five independent agents raised accuracy from 70% to about 84%, while five copies sharing the same error added nothing: independence is the condition of voting.

## Common mistakes

- **A team of agents for a task one agent can handle.** More cost and more handover errors.
- **A long chain without checks.** Errors accumulate exponentially.
- **Voting among identical copies.** A shared error is not fixed by voting.
- **Splitting a task whose parts are interdependent.** The workers need what they cannot see.
- **A reviewer that approves everything.** Review needs an independent method, not just a second read.

## Exercises

**1.** A chain of 4 agents, each right 90% of the time. What is the probability the chain is right?

<details>
<summary>Solution</summary>

$0.9^4 = 0.656$.

</details>

**2.** Three independent agents, each right 80% of the time, majority wins. What is the probability the majority is right?

<details>
<summary>Solution</summary>

$0.8^3 + 3 \times 0.8^2 \times 0.2 = 0.512 + 0.384 = 0.896$.

</details>

**3.** When is splitting a task among workers a bad idea?

<details>
<summary>Solution</summary>

When the parts depend on each other, like the chapters of one story that must be consistent, so each worker needs what the others wrote.

</details>

## Summary

- Orchestrator and workers helps for independent parts, with small contexts and parallelism.
- A chain is right with probability $p^n$; we measured: from 95% to about 60% with ten agents.
- The reviewer kept the chain above 88% at about twice the calls.
- Voting helps only between independent agents.

## References

1. Anthropic (2025), [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
2. Du et al. (2023), [Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://arxiv.org/abs/2305.14325)
3. Cemri et al. (2025), [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/06-multi-agent.md) · [Previous: MCP](../22-agents/05-mcp.md) · [Next: Evaluating agents](../22-agents/07-evaluating-agents.md)
<!-- /nav -->
