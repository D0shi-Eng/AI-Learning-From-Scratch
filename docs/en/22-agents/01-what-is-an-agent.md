<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/01-what-is-an-agent.md) · [Previous: Assistant memory](../21-prompting-and-rag/08-memory.md) · [Next: Tool calling](../22-agents/02-tool-calling.md)
<!-- /nav -->

# What is an agent?

## What you will learn

- What makes a program an "agent": it perceives, decides, acts, and repeats until it reaches a goal.
- The difference between a chat, a fixed workflow, and an agent.
- Why an agent that plans beats an agent that only reacts, measured on hundreds of maps.

## The problem

You ask a language model to "book me the cheapest flight to Jeddah next Thursday". A text answer alone is not enough: it must search sites, compare, check the date, and may find there are no flights on Thursday and suggest Wednesday. This is a chain of decisions, each depending on the result of the one before. It cannot be written in advance as fixed steps, because you do not know what the search will find. This is the work we want an "agent" to do.

## An everyday example

A new taxi driver in an unfamiliar city: if they drive down any street that seems to head toward the destination, they may enter a dead end and get lost. If instead they look at the map first, plan the route, then drive while watching the road and adjusting at closures, they will arrive. Both "drive", but the second is an agent that plans, watches and corrects.

## The idea in a picture

```mermaid
flowchart TB
    G["Goal"] --> D["Decide: what is the next step?"]
    D --> A["Act: call a tool"]
    A --> O["Observe: what happened?"]
    O --> D
    D -->|"goal reached"| F["Answer"]
```

## Explanation

**The definition.** An agent is a system that perceives its environment, decides on an action, carries it out, then sees the result and decides again, until it reaches a goal. We saw the idea in reinforcement learning (module 15): an agent, an environment and a reward. In the world of language models, the "brain" is a language model, and the "actions" are tool calls: searching, calculating, reading a file, sending a message. The model reads each tool's result and decides the next step.

**Chat, workflow, agent.** A chat: question and answer, no actions. A workflow: fixed steps written by a programmer, possibly using a model in some of them, such as "extract the data, then summarise it, then send it". An agent: the model itself decides the number and order of steps. A workflow is more reliable, cheaper and easier to test, so use it when you know the steps in advance. An agent is more flexible but harder to control. The practical rule: start with the simplest solution that works.

**Reactive agent and planning agent.** A reactive (reflex) agent decides from the current observation alone: "move toward the goal". Fast and simple, but it gets stuck at obstacles. A planning agent builds a model of the world and searches it for a complete path before moving. Language models combine the two: they think of a plan (module 11, reasoning), then react to what happens.

**Levels of autonomy.** Not every agent should do everything alone. The most dangerous actions, such as paying, deleting and sending, need human approval. A well-designed agent knows when to stop and ask. We will measure this in the lesson on evaluating agents.

## Work it out by hand

A 3×3 grid, the start in the top-left corner, the goal in the bottom-right, and a wall in the middle cell. The reactive agent moves right or down toward the goal; both are possible here, so it arrives in 4 steps. But if the wall blocked the nearest way in a bigger map, the reactive agent moves toward the wall and gets stuck. Breadth-first search (BFS), however, tries every cell at distance 1, then 2, then 3, so it finds the shortest path if one exists.

## Try it in code

```python
from collections import deque
import numpy as np

MOVES = [(0, 1), (1, 0), (0, -1), (-1, 0)]

def reflex(grid, start, goal, limit=100):
    position, steps = start, 0
    while position != goal and steps < limit:
        options = [(position[0] + dr, position[1] + dc) for dr, dc in MOVES]
        options = [p for p in options if 0 <= p[0] < len(grid) and 0 <= p[1] < len(grid) and not grid[p]]
        if not options:
            return None
        position = min(options, key=lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1]))   # only the closest to the goal right now
        steps += 1
    return steps if position == goal else None

def planner(grid, start, goal):
    distance, queue = {start: 0}, deque([start])
    while queue:                                                    # BFS: all cells at distance 1, then 2, then 3
        cell = queue.popleft()
        if cell == goal:
            return distance[cell]
        for dr, dc in MOVES:
            nxt = (cell[0] + dr, cell[1] + dc)
            if 0 <= nxt[0] < len(grid) and 0 <= nxt[1] < len(grid) and not grid[nxt] and nxt not in distance:
                distance[nxt] = distance[cell] + 1
                queue.append(nxt)
    return None

grid = np.zeros((3, 3), bool)
grid[1, 1] = True
print("3x3 with a wall in the middle: reflex", reflex(grid, (0, 0), (2, 2)), "steps, planner", planner(grid, (0, 0), (2, 2)), "steps")

rng = np.random.default_rng(0)
results = {"reflex": [], "planner": []}
solvable = 0
for _ in range(500):
    grid = rng.random((12, 12)) < 0.3                              # 30% of cells are walls
    grid[0, 0] = grid[11, 11] = False
    best = planner(grid, (0, 0), (11, 11))
    if best is None:
        continue
    solvable += 1
    results["planner"].append(best)
    results["reflex"].append(reflex(grid, (0, 0), (11, 11)))
reached = [r for r in results["reflex"] if r is not None]
print(f"{solvable} solvable maps out of 500")
print(f"planner reached the goal on {len(results['planner'])}/{solvable} maps")
print(f"reflex reached the goal on {len(reached)}/{solvable} maps ({len(reached) / solvable:.0%})")
print(f"when both arrive, reflex used the shortest path {np.mean([r == b for r, b in zip(results['reflex'], results['planner']) if r is not None]):.0%} of the time")
```

```text
3x3 with a wall in the middle: reflex 4 steps, planner 4 steps
257 solvable maps out of 500
planner reached the goal on 257/257 maps
reflex reached the goal on 17/257 maps (7%)
when both arrive, reflex used the shortest path 100% of the time
```

On the small grid, both arrived in 4 steps. But on real maps with many obstacles, the planner reached the goal on every solvable map, and the reactive agent on only 7% of them: it gets stuck between two walls, or oscillates between two cells until its limit runs out. When it does arrive, it takes the shortest path, because the maps it succeeds on are easy to begin with. The lesson: planning before acting solves problems that reacting cannot, and this is what language models add to agents.

## Common mistakes

- **An agent where a workflow is enough.** Steps known in advance need no model decisions.
- **An agent with no step limit.** It may loop forever and burn money.
- **Dangerous actions without human approval.** Paying, deleting and sending need confirmation.
- **Judging the agent by one example.** Success on an easy map does not mean success on a hard one.
- **Confusing talk with action.** A model that says "I booked it" has not booked anything unless the tool was actually called.

## Exercises

**1.** Classify: a program that extracts invoices every night, then summarises them, then emails them, always in the same order.

<details>
<summary>Solution</summary>

A workflow: the steps are fixed, even if it uses a model for summarising.

</details>

**2.** On a grid without walls, does the reactive agent always arrive by the shortest path?

<details>
<summary>Solution</summary>

Yes: every step reduces the distance to the goal by one.

</details>

**3.** Why does the agent need to "observe" the result of each action?

<details>
<summary>Solution</summary>

Because the world may not respond as expected: a tool fails or a result is unexpected, so it adjusts its plan.

</details>

## Summary

- An agent perceives, decides, acts, and repeats until the goal.
- Workflows for known steps, agents for decisions that depend on results.
- We measured: the planner solved every solvable map, the reactive agent 7% of them.
- Dangerous actions need a limit and human approval.

## References

1. Russell & Norvig (2020), [Artificial Intelligence: A Modern Approach, 4th edition](https://aima.cs.berkeley.edu/)
2. Anthropic (2024), [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
3. Wang et al. (2023), [A Survey on Large Language Model based Autonomous Agents](https://arxiv.org/abs/2308.11432)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/01-what-is-an-agent.md) · [Previous: Assistant memory](../21-prompting-and-rag/08-memory.md) · [Next: Tool calling](../22-agents/02-tool-calling.md)
<!-- /nav -->
