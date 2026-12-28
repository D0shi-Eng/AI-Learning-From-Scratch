<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/04-planning.md) · [Previous: The agent loop from scratch](../22-agents/03-agent-loop.md) · [Next: MCP](../22-agents/05-mcp.md)
<!-- /nav -->

# Planning and self-correction

## What you will learn

- Planning ahead: splitting the task into steps ordered by what each depends on.
- Self-correction: checking the result in an independent way, and retrying on error.
- Measuring how much checking raises the success rate, and how many calls it costs.

## The problem

The agent in the previous lesson decides one step at a time. This is enough for a short task, but it gets lost in a long one: it forgets a step, or runs a step before its inputs are ready. Worse: tools and models sometimes err silently. A tool that gives a wrong number raises no error; it just gives a number. And if the agent builds ten steps on it, all of them are wrong. How does the agent plan the whole task, and how does it catch its errors before they pile up?

## An everyday example

Building a house: nobody starts with the roof. There is an order imposed by dependencies: foundation before walls, walls before roof, wiring before paint. And the engineer checks each stage before the next: is the foundation level? Finding a tilt in the foundation before building walls is cheap; after three floors it is a disaster.

## The idea in a picture

```mermaid
flowchart LR
    P["Plan: steps + dependencies"] --> O["Topological order"]
    O --> X["Run the step"]
    X --> V{"Check independently"}
    V -->|"correct"| N["Next step"]
    V -->|"wrong"| X
```

## Explanation

**The plan as a dependency graph.** We first ask the model for a plan: a list of steps, each with the steps it needs before it. This structure is a "directed acyclic graph". A topological sort gives an execution order that respects all the dependencies. And if there is a cycle ("A needs B, and B needs A"), the plan is impossible, and we discover that before running anything. Checking the plan is cheap; running an impossible plan is expensive.

**Plan then execute, or decide step by step?** Planning ahead gives a full picture, easy to check and show to a person before starting. But the world may surprise the plan, so it needs adjusting. Deciding step by step (ReAct) is flexible but short-sighted. Practical systems combine them: an initial plan, then execution that watches results and replans on surprises.

**Independent checking.** Having the model ask itself "are you sure?" helps a little, because the same error may repeat. A strong check uses a method different from the solving method: a product verified by division, code verified by running the tests, an answer from a document verified by searching for it there. Checking is often easier than solving, which is what makes it useful.

**Retrying with a limit.** When the check fails, we redo the step. With a random error of probability $p$, the chance of failing $n$ attempts in a row is $p^n$: it falls fast. But every attempt costs a call, and a systematic error (the same error every time) is not fixed by retrying. So we set a limit, and beyond it we stop and ask for help instead of continuing with wrong data.

## Work it out by hand

A tool that errs 20% of the time. Without checking: 80% success. With a check that catches every error, and three attempts: failure $0.2^3 = 0.008$, so success is 99.2%. And the average number of calls: a first attempt always, a second 20% of the time, and a third 4% of the time: $1 + 0.2 + 0.04 = 1.24$ calls, a 24% cost increase in exchange for cutting errors from 20% to under 1%.

## Try it in code

```python
from graphlib import CycleError, TopologicalSorter
import numpy as np
from labs.toolkit import Tools

plan = {                                                             # each step: what it needs before it
    "download data": [],
    "clean data": ["download data"],
    "split data": ["clean data"],
    "train model": ["split data"],
    "evaluate model": ["train model", "split data"],
    "write report": ["evaluate model"],
}
print("execution order:", list(TopologicalSorter(plan).static_order()))
try:
    list(TopologicalSorter({**plan, "clean data": ["write report"]}).static_order())
except CycleError as error:
    print("impossible plan detected before running anything:", error.args[1])

rng = np.random.default_rng(0)
tools = Tools()

@tools.register
def multiply(a: int, b: int) -> int:
    """Multiply two integers (an unreliable tool that is wrong 20% of the time)."""
    return a * b + (int(rng.integers(1, 9)) if rng.random() < 0.2 else 0)   # a silent error: a wrong number, no exception

def check(a, b, product):
    return product % b == 0 and product // b == a                   # an independent check: division, not multiplication

def solve(a, b, attempts):
    for calls in range(1, attempts + 1):
        product = tools.call({"tool": "multiply", "args": {"a": a, "b": b}})["result"]
        if attempts == 1 or check(a, b, product):
            return product, calls
    return None, attempts                                            # after the limit: stop and ask for help

for attempts in (1, 2, 3):
    correct = stopped = calls = 0
    for _ in range(2000):
        a, b = (int(x) for x in rng.integers(100, 1000, 2))
        product, used = solve(a, b, attempts)
        calls += used
        correct += product == a * b
        stopped += product is None
    label = "no check" if attempts == 1 else f"check + up to {attempts} tries"
    print(f"{label:22} correct {correct / 2000:.1%}, wrong answers {(2000 - correct - stopped) / 2000:.1%}, "
          f"stopped and asked {stopped / 2000:.1%}, calls per task {calls / 2000:.2f}")
```

```text
execution order: ['download data', 'clean data', 'split data', 'train model', 'evaluate model', 'write report']
impossible plan detected before running anything: ['clean data', 'split data', 'train model', 'evaluate model', 'write report', 'clean data']
no check               correct 78.0%, wrong answers 21.9%, stopped and asked 0.0%, calls per task 1.00
check + up to 2 tries  correct 96.4%, wrong answers 0.0%, stopped and asked 3.6%, calls per task 1.20
check + up to 3 tries  correct 99.2%, wrong answers 0.0%, stopped and asked 0.8%, calls per task 1.24
```

The topological sort gave an order respecting all dependencies, and caught the impossible plan (a cycle between cleaning and the report) before running any step. In self-correction, the numbers roughly match the hand calculation: without checking, about a fifth of the answers are wrong, and the agent does not know. With checking and three attempts, wrong answers became zero: every error was either corrected or made the agent stop and ask for help. The price is about a quarter of an extra call per task. Notice that "asking for help" is not failure: it is the agent knowing its limits.

## Common mistakes

- **Running a plan without checking its dependencies.** A step works on inputs that are not ready.
- **Checking with the same method that produced the error.** It repeats the error and approves it.
- **Retrying without a limit.** A systematic error is not fixed by repetition.
- **Continuing after a failed check.** The error accumulates in every later step.
- **A rigid plan.** When the world surprises the plan, replan.

## Exercises

**1.** A tool that errs 10% of the time, with a complete check and two attempts. What is the success probability?

<details>
<summary>Solution</summary>

$1 - 0.1^2 = 0.99$.

</details>

**2.** Order: "publish the site" needs "build the site", and "build the site" needs "write the content" and "design the template".

<details>
<summary>Solution</summary>

Write the content and design the template (in any order), then build the site, then publish it.

</details>

**3.** Suggest an independent check for an agent that translates text.

<details>
<summary>Solution</summary>

For example: a back-translation to the original language and comparing meaning, or checking that the same numbers and names appear in the translation.

</details>

## Summary

- The plan is a dependency graph; a topological sort executes it and catches cycles early.
- Independent checking uses a different method from solving.
- We measured: checking with three attempts removed wrong answers for about a quarter of an extra call.
- Beyond the limit, stop and ask for help.

## References

1. Wang et al. (2023), [Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models](https://arxiv.org/abs/2305.04091)
2. Madaan et al. (2023), [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651)
3. Huang et al. (2023), [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/04-planning.md) · [Previous: The agent loop from scratch](../22-agents/03-agent-loop.md) · [Next: MCP](../22-agents/05-mcp.md)
<!-- /nav -->
