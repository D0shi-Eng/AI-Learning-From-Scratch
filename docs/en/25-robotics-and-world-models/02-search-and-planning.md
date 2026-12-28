<!-- nav -->
[Contents](README.md) · [العربية](../../ar/25-robotics-and-world-models/02-search-and-planning.md) · [Previous: Sense, plan, act](../25-robotics-and-world-models/01-sense-plan-act.md) · [Next: Simulation](../25-robotics-and-world-models/03-simulation.md)
<!-- /nav -->

# Search and path planning

## What you will learn

- Turning a movement problem into search in a graph: cells, edges and costs.
- Breadth-first search, Dijkstra's algorithm, and A* with a heuristic.
- Why A* finds the same shortest path while examining fewer cells, and when it goes wrong, measured.

## The problem

A delivery robot in a warehouse must get from the door to a distant shelf. In front of it are walls, narrow aisles, and a wet area that slows it down. It could try every possible route, but there are enormously many in a large warehouse, and the robot needs the decision in a fraction of a second. How does it find the shortest, or cheapest, route fast?

## An everyday example

You are looking for your friend in a city you do not know. One way: search all nearby streets, then farther ones, then farther, in widening circles. You will find them, but slowly. A smarter way: you know they are to the north, so you start with streets that bring you closer to the north, and postpone those that take you away. This is the difference between Dijkstra and A*: the second knows the target's direction.

## The idea in a picture

```mermaid
flowchart TB
    S["Start"] --> Q["Priority queue: cheapest cell first"]
    Q --> X["Examine the cell: is it the goal?"]
    X -->|"no"| N["Add its neighbours with their cost"]
    N --> Q
    X -->|"yes"| P["Trace the path back"]
```

## Explanation

**The map as a graph.** We divide the warehouse into a grid of cells. Every free cell is a node, and every two neighbouring cells an edge. The edge has a cost: 1 for a normal step, and 5 for a wet cell. And the "shortest route" problem becomes: the cheapest path in the graph from the start node to the goal node.

**Breadth-first and Dijkstra.** Breadth-first search examines cells in order of step count: it finds the fewest steps, but ignores costs, so it may go through the wet area. Dijkstra examines cells in order of the accumulated cost from the start, using a priority queue: cheapest first. It always finds the cheapest, but expands in all directions equally, even those far from the goal.

**A*.** It orders cells by $f = g + h$: $g$ the cost from the start, and $h$ an estimate of the remaining cost to the goal. On a grid with horizontal and vertical steps, a good estimate is the Manhattan distance: $|x_1 - x_2| + |y_1 - y_2|$. If the estimate never overestimates (never says more than the true cost), A* is guaranteed to find the cheapest path, and examines far fewer cells. If it overestimates, it becomes faster but may return a path that is not the cheapest. This is a trade-off the engineer chooses consciously.

## Work it out by hand

The start is (0, 0) and the goal (3, 4). The Manhattan distance is $3 + 4 = 7$. The cell (1, 0) after one step: $g = 1$, and $h = 2 + 4 = 6$, so $f = 7$. If we head away to (−1, 0): $g = 1$, and $h = 4 + 4 = 8$, so $f = 9$. A* examines (1, 0) first, and postpones (−1, 0), because it leads away from the goal. Dijkstra sees both cells as equal ($g = 1$ each), so it examines both.

## Try it in code

```python
import heapq
from collections import deque
import numpy as np

rng = np.random.default_rng(0)
SIZE = 40
walls = rng.random((SIZE, SIZE)) < 0.25
walls[18:22, 5:35] = False
cost = np.ones((SIZE, SIZE))
cost[10:30, 15:25] = 5                                                # a wet area: each step in it costs 5
start, goal = (0, 0), (SIZE - 1, SIZE - 1)
walls[start] = walls[goal] = False

def neighbours(cell):
    r, c = cell
    for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
        if 0 <= nr < SIZE and 0 <= nc < SIZE and not walls[nr, nc]:
            yield (nr, nc)

def path_cost(came_from):
    if goal not in came_from:
        return None
    total, cell = 0.0, goal
    while cell != start:
        total += cost[cell]
        cell = came_from[cell]
    return total

def bfs():
    came_from, queue = {start: None}, deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            break
        for nxt in neighbours(cell):
            if nxt not in came_from:
                came_from[nxt] = cell
                queue.append(nxt)
    return path_cost(came_from), len(came_from)

def best_first(heuristic_weight):
    """weight 0 = Dijkstra, 1 = A*, above 1 = overestimating A*"""
    h = lambda cell: heuristic_weight * (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1]))
    came_from, best, queue, examined = {start: None}, {start: 0.0}, [(h(start), start)], 0
    while queue:
        _, cell = heapq.heappop(queue)                                # lowest f first
        examined += 1
        if cell == goal:
            break
        for nxt in neighbours(cell):
            g = best[cell] + cost[nxt]
            if g < best.get(nxt, float("inf")):
                best[nxt], came_from[nxt] = g, cell
                heapq.heappush(queue, (g + h(nxt), nxt))
    return path_cost(came_from), examined

print(f"by hand: f(1, 0) = {1 + 2 + 4}, f(-1, 0) = {1 + 4 + 4}")
results = {"breadth-first": bfs(), "Dijkstra": best_first(0), "A* (Manhattan)": best_first(1), "A* overestimating x3": best_first(3)}
cheapest = results["Dijkstra"][0]
for name, (total, examined) in results.items():
    print(f"{name:21} path cost {total:5.0f} ({'cheapest' if total == cheapest else f'{total / cheapest - 1:+.0%} vs cheapest'}), cells examined {examined}")
```

```text
by hand: f(1, 0) = 7, f(-1, 0) = 9
breadth-first         path cost   106 (+32% vs cheapest), cells examined 1233
Dijkstra              path cost    80 (cheapest), cells examined 1233
A* (Manhattan)        path cost    80 (cheapest), cells examined 479
A* overestimating x3  path cost    90 (+12% vs cheapest), cells examined 105
```

The hand calculation matches. Breadth-first search found the fewest steps, but its path through the wet area is more expensive than the cheapest. Dijkstra and A* found the same minimum cost, but A* examined fewer cells, because the Manhattan distance steered it toward the goal. And the overestimating A* (estimate times 3) examined far fewer cells, but its path is more expensive: speed against quality. And notice that the number of cells breadth-first search examined is everything it visited, because it stops only at the goal after expanding in every direction.

## Common mistakes

- **Breadth-first search when costs differ.** It finds the fewest steps, not the cheapest route.
- **An unintentionally overestimating heuristic.** A* loses its cheapest-path guarantee.
- **Euclidean distance with only four-way grid moves.** Valid but weaker than Manhattan; choose a heuristic that fits the motion.
- **A grid that is too fine.** The number of cells explodes; choose the resolution by the robot's size.
- **Planning once in a changing world.** Replan when a new obstacle appears.

## Exercises

**1.** The start is (2, 2) and the goal (7, 5). What is the Manhattan distance?

<details>
<summary>Solution</summary>

$|7 - 2| + |5 - 2| = 5 + 3 = 8$.

</details>

**2.** Why does A* with a zero heuristic equal Dijkstra's algorithm?

<details>
<summary>Solution</summary>

Because $f = g + 0 = g$: ordering by the cost from the start only, which is the definition of Dijkstra.

</details>

**3.** If the cheapest step on the map costs 1, does the Manhattan distance overestimate?

<details>
<summary>Solution</summary>

No: every step costs at least 1, and any path needs at least the Manhattan distance in steps, so the true cost is never less than it.

</details>

## Summary

- The map is a graph: cells and edges with costs.
- Breadth-first for fewest steps, Dijkstra for the cheapest path, and A* for the cheapest path with less examination.
- We measured: A* found the cheapest with fewer cells, and the overestimating heuristic was faster with a more expensive path.

## References

1. Dijkstra (1959), [A note on two problems in connexion with graphs](https://doi.org/10.1007/BF01386390)
2. Hart, Nilsson & Raphael (1968), [A Formal Basis for the Heuristic Determination of Minimum Cost Paths](https://doi.org/10.1109/TSSC.1968.300136)
3. LaValle (2006), [Planning Algorithms](https://lavalle.pl/planning/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/25-robotics-and-world-models/02-search-and-planning.md) · [Previous: Sense, plan, act](../25-robotics-and-world-models/01-sense-plan-act.md) · [Next: Simulation](../25-robotics-and-world-models/03-simulation.md)
<!-- /nav -->
