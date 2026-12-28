<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/03-agent-loop.md) · [Previous: Tool calling](../22-agents/02-tool-calling.md) · [Next: Planning and self-correction](../22-agents/04-planning.md)
<!-- /nav -->

# The agent loop from scratch

## What you will learn

- The agent loop: think, act, observe, repeat, then answer.
- Building an agent that uses real tools reading the files of this course.
- Recovering from a tool error, and the step limit when the agent loops.

## The problem

We have working tools (the previous lesson), but the real task needs more than one tool: "what is the longest lesson in the reinforcement learning module?" needs first the list of lessons, then each lesson's word count, then a comparison. The number of calls is not known in advance: it depends on the number of lessons. And each step's result determines the next step. We need a loop that gives the model each tool's result and asks it: what next?

## An everyday example

A detective on a case: reads the file, then decides "I need the call log". Requests and reads it, finds a new name, and decides "I need to interview this person". Every clue determines the next question. When the evidence is enough, they write their report. If they follow a dead end, they go back and try another. And if a month passes without progress, they close the case for now instead of searching forever.

## The idea in a picture

```mermaid
flowchart TB
    T["Task"] --> M["Model reads the task + everything so far"]
    M -->|"tool"| X["Run the tool"]
    X --> O["Add the result or error to the record"]
    O --> L{"Step limit reached?"}
    L -->|"no"| M
    L -->|"yes"| S["Stop without an answer"]
    M -->|"answer"| A["Final answer"]
```

## Explanation

**The loop.** The loop is surprisingly simple: we send the model the task and the record of what has happened so far. The model replies either with a tool request or with the final answer. If it requests a tool, we run it, add the result to the record, and repeat. This is the heart of almost every agent, from coding assistants to research agents. They differ in tools, model and instructions, not in the loop.

**Think, then act (ReAct).** A common method: before each action, the model writes a short "thought" explaining why it picks this tool. Written thinking improves decisions, as we saw with reasoning (module 11), and makes the agent's behaviour readable for us: when it errs, we see where its thinking went astray.

**Errors are part of the loop.** A tool fails because the name is wrong, so the error message comes back in the record like any result. The model reads it and corrects: "no module by that name; available are...". This is why we wrote helpful error messages in the previous lesson. A bare "error" message teaches the model nothing.

**The step limit.** The agent may loop: calling the same tool repeatedly, or bouncing between two tools without progress. Every step costs money and time. So we set a maximum, stop the agent there without an answer, and log the case to understand why it looped. "No answer" is better than an endless loop.

## Work it out by hand

A module with 7 lessons. The steps: one call for the lesson list, then 7 calls to count words, then the answer: 8 tool calls. If the agent first gets the module name wrong, it becomes 9. So a limit of 8 steps is enough for this task without errors, but cuts it off after a single mistake. The limit is chosen from the size of the expected tasks, with a margin.

## Try it in code

```python
import re
from pathlib import Path
from labs.rag import DOCS as ROOT
from labs.toolkit import Tools

DOCS = ROOT / "en"                                                  # an absolute path from the lab, independent of the working folder
tools = Tools()

@tools.register
def list_lessons(module: str) -> list:
    """List the lesson files of a course module."""
    folder = DOCS / module
    if not folder.is_dir():
        available = sorted(p.name for p in DOCS.iterdir() if p.is_dir() and p.name[:2].isdigit())
        raise ValueError(f"no module {module!r}; available: {available}")   # a helpful error naming the right options
    return sorted(p.stem for p in folder.glob("*.md") if p.stem != "README")

@tools.register
def count_words(module: str, lesson: str) -> int:
    """Count the words in one lesson."""
    return len((DOCS / module / f"{lesson}.md").read_text(encoding="utf8").split())

def model(task, record):
    """a deterministic stand-in for a language model: it reads the record and decides as a ReAct model would"""
    if not record:
        return {"thought": "I need the module's lessons.", "tool": "list_lessons", "args": {"module": "15-rl"}}
    action, observation = record[-1]
    if not observation["ok"] and "available" in observation["error"]:
        names = re.findall(r"'([^']+)'", observation["error"].split("available: ")[1])   # read the names with a pattern, not eval
        module = next(m for m in names if m.startswith("15"))
        return {"thought": f"Wrong name; the list says {module}.", "tool": "list_lessons", "args": {"module": module}}
    listed = next(obs["result"] for act, obs in record if act["tool"] == "list_lessons" and obs["ok"])
    module = next(act["args"]["module"] for act, obs in record if act["tool"] == "list_lessons" and obs["ok"])
    counted = {act["args"]["lesson"]: obs["result"] for act, obs in record if act["tool"] == "count_words"}
    missing = [lesson for lesson in listed if lesson not in counted]
    if missing:
        return {"thought": f"Count {missing[0]}.", "tool": "count_words", "args": {"module": module, "lesson": missing[0]}}
    longest = max(counted, key=counted.get)
    return {"answer": f"The longest lesson is {longest} with {counted[longest]} words."}

def run(task, policy, max_steps):
    record = []
    while len(record) < max_steps:
        action = policy(task, record)
        if "answer" in action:
            return action["answer"], record
        observation = tools.call({"tool": action["tool"], "args": action["args"]})   # run, then add the result or error to the record
        record.append((action, observation))
        print(f"  {len(record)}. {action['thought']:44} -> {str(observation.get('result', observation.get('error')))[:60]}")
    return None, record

task = "Which lesson in the reinforcement learning module is the longest?"
answer, record = run(task, model, max_steps=12)
print(f"answer after {len(record)} tool calls: {answer}")

stubborn = lambda task, record: {"thought": "Let me list again to be sure.", "tool": "list_lessons", "args": {"module": "15-reinforcement-learning"}}
answer, record = run(task, stubborn, max_steps=4)
print(f"looping agent stopped after {len(record)} calls, answer: {answer}")
```

```text
  1. I need the module's lessons.                 -> ValueError: no module '15-rl'; available: ['00-start-here',
  2. Wrong name; the list says 15-reinforcement-learning. -> ['01-agent-and-reward', '02-bandits', '03-q-learning', '04-d
  3. Count 01-agent-and-reward.                   -> 1357
  4. Count 02-bandits.                            -> 1096
  5. Count 03-q-learning.                         -> 1287
  6. Count 04-deep-q-networks.                    -> 1371
  7. Count 05-policy-gradients.                   -> 1174
  8. Count 06-ppo.                                -> 1422
  9. Count 07-rlhf.                               -> 1499
answer after 9 tool calls: The longest lesson is 07-rlhf with 1499 words.
  1. Let me list again to be sure.                -> ['01-agent-and-reward', '02-bandits', '03-q-learning', '04-d
  2. Let me list again to be sure.                -> ['01-agent-and-reward', '02-bandits', '03-q-learning', '04-d
  3. Let me list again to be sure.                -> ['01-agent-and-reward', '02-bandits', '03-q-learning', '04-d
  4. Let me list again to be sure.                -> ['01-agent-and-reward', '02-bandits', '03-q-learning', '04-d
looping agent stopped after 4 calls, answer: None
```

The agent first got the module name wrong, so an error came back with the right names, and it corrected itself. Then it counted each lesson's words one after another, then answered. Every decision came from reading the record. And the stubborn agent that repeats the same tool was stopped by the step limit without an answer, instead of looping forever. Note: the "model" here is written rules, so the code runs without a server. A real language model makes the same decisions from reading the record, but the loop, the tools and the record are literally the same.

## Common mistakes

- **No step limit.** A looping agent burns money endlessly.
- **Hiding errors from the model.** It cannot correct what it does not see.
- **A record that grows without limit.** Long tool results fill the context window; shorten them.
- **Trusting the answer without checking the record.** The agent may answer before gathering enough.
- **Tools that do more than one thing.** One tool per clear job is easier for the model.

## Exercises

**1.** A module with 10 lessons. How many tool calls does the agent in the code need without errors?

<details>
<summary>Solution</summary>

11: one list and 10 counts.

</details>

**2.** Why do we add the error message to the record instead of stopping the agent?

<details>
<summary>Solution</summary>

So the model reads it and corrects its request, as the agent corrected the module name.

</details>

**3.** How can you detect that an agent is looping before it reaches the limit?

<details>
<summary>Solution</summary>

For example: if the same request with the same arguments repeats twice in a row, the result will not change; stop it or warn it.

</details>

## Summary

- The agent loop: the model reads the record, then requests a tool or answers.
- ReAct: a written thought before each action, improving the decision and making it readable.
- Helpful error messages let the agent correct itself.
- We measured: the agent corrected a wrong name, and the limit stopped a looping agent.

## References

1. Yao et al. (2022), [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
2. Shinn et al. (2023), [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)
3. Anthropic (2024), [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/03-agent-loop.md) · [Previous: Tool calling](../22-agents/02-tool-calling.md) · [Next: Planning and self-correction](../22-agents/04-planning.md)
<!-- /nav -->
