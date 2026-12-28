<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/02-tool-calling.md) · [Previous: What is an agent?](../22-agents/01-what-is-an-agent.md) · [Next: The agent loop from scratch](../22-agents/03-agent-loop.md)
<!-- /nav -->

# Tool calling

## What you will learn

- How a language model "calls" a function, though it outputs only text.
- The tool schema: name, description, parameters and their types.
- Validating before executing, returning the error as a message the model reads, and why we never use eval.

## The problem

Language models are bad at exact arithmetic, do not know today's date, and cannot read your database. But simple functions do this without error. The idea: let the model decide when it needs a function and with which arguments, and let the code execute it. But the model outputs only text. How does text become a function call? And what if it asks for a function that does not exist, sends text where a number is needed, or asks for something dangerous?

## An everyday example

A manager gives a secretary a list of available services: "book a room: date and number of people", "order food: type and quantity". The manager does not book anything themselves; they write a request in the required form. The secretary checks: does the service exist? Is the date written correctly? Then executes, and returns with the result or the reason for refusal. The model is the manager, and the code is the secretary.

## The idea in a picture

```mermaid
sequenceDiagram
    participant U as User
    participant M as Model
    participant C as Code
    U->>M: How many days until 1 March?
    M->>C: {"tool": "days_between", "args": {...}}
    C->>C: validate, then execute
    C->>M: {"ok": true, "result": 63}
    M->>U: 63 days
```

## Explanation

**The schema.** We give the model a list of tools, each with a name, a short description saying when to use it, and parameters with names and types. The model was trained in the tuning stage to answer, when it needs a tool, with structured text (usually JSON) containing the tool name and arguments, instead of a normal answer. The description is very important: the model picks the tool from it, so a vague description means a wrong choice.

**Validate before executing.** The code never trusts the model's request. It checks: does the tool exist? Are all required arguments present, and nothing extra? Is every argument of the right type? Then it executes. If anything fails, the program does not stop; it returns a clear error message to the model: "the argument value must be a number". The model reads the error and corrects its request on the next attempt, as we saw with structured output (module 21).

**Never eval.** A calculator is easy to write with `eval(expression)`, but `eval` runs any Python code. And the model may write anything, especially if it read a malicious text in a web page or email (prompt injection, module 24). The safe way: parse the expression into a tree, accept only numbers and basic operations, and reject everything else. The general rule: every tool gives the model the least privilege possible.

**From the function to the schema.** Instead of writing the schema by hand, we extract it from the function itself: its name, its docstring, and its parameter types. This way the schema always matches the code. Real agent libraries do the same.

## Work it out by hand

The request `{"tool": "convert_units", "args": {"value": "5", "from": "km", "to": "mile"}}`, and the function's parameters are `value`, `unit_from` and `unit_to`. Missing arguments: `unit_from` and `unit_to`. Extra: `from` and `to`. The code rejects the request before checking types and returns the error with the right names, so the model fixes it. And if the names were fixed but `"5"` stayed text, the type check would reject it.

## Try it in code

```python
import inspect
import json
from datetime import date
from labs.toolkit import calculate

TOOLS = {}

def tool(function):
    TOOLS[function.__name__] = function
    return function

@tool
def convert_units(value: float, unit_from: str, unit_to: str) -> float:
    """Convert a length between km, mile and m."""
    metres = {"km": 1000, "mile": 1609.344, "m": 1}
    return round(value * metres[unit_from] / metres[unit_to], 3)

@tool
def days_between(start: str, end: str) -> int:
    """Count days between two dates written as YYYY-MM-DD."""
    return (date.fromisoformat(end) - date.fromisoformat(start)).days

tool(calculate)                                                    # a safe calculator from the lab: no eval

def schema():
    return [{"name": name, "description": f.__doc__.strip().split("\n")[0],
             "parameters": {p.name: p.annotation.__name__ for p in inspect.signature(f).parameters.values()}}
            for name, f in TOOLS.items()]

def call(request):
    function = TOOLS.get(request["tool"])
    if function is None:
        return {"ok": False, "error": f"unknown tool {request['tool']!r}; available: {sorted(TOOLS)}"}
    parameters = inspect.signature(function).parameters
    missing, extra = set(parameters) - set(request["args"]), set(request["args"]) - set(parameters)
    if missing or extra:
        return {"ok": False, "error": f"missing {sorted(missing)}, unexpected {sorted(extra)}"}
    for name, value in request["args"].items():
        wanted = parameters[name].annotation
        if not (isinstance(value, wanted) or (wanted is float and isinstance(value, int))):
            return {"ok": False, "error": f"{name} must be {wanted.__name__}, got {type(value).__name__}"}
    try:
        return {"ok": True, "result": function(**request["args"])}
    except (ValueError, KeyError) as error:                         # the error is a message to the model, not a crash
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}

print(json.dumps(schema()[0]))
requests = [                                                        # requests in the shape models emit, stored so the code runs without a server
    {"tool": "calculate", "args": {"expression": "12 * 7.5 + 3"}},
    {"tool": "convert_units", "args": {"value": "5", "from": "km", "to": "mile"}},
    {"tool": "convert_units", "args": {"value": "5", "unit_from": "km", "unit_to": "mile"}},
    {"tool": "convert_units", "args": {"value": 5, "unit_from": "km", "unit_to": "mile"}},
    {"tool": "days_between", "args": {"start": "2026-12-28", "end": "2027-03-01"}},
    {"tool": "delete_files", "args": {"path": "/"}},
    {"tool": "calculate", "args": {"expression": "__import__('os').remove('notes.txt')"}},
]
for request in requests:
    print(f"{request['tool']:14} -> {call(request)}")
```

```text
{"name": "convert_units", "description": "Convert a length between km, mile and m.", "parameters": {"value": "float", "unit_from": "str", "unit_to": "str"}}
calculate      -> {'ok': True, 'result': 93.0}
convert_units  -> {'ok': False, 'error': "missing ['unit_from', 'unit_to'], unexpected ['from', 'to']"}
convert_units  -> {'ok': False, 'error': 'value must be float, got str'}
convert_units  -> {'ok': True, 'result': 3.107}
days_between   -> {'ok': True, 'result': 63}
delete_files   -> {'ok': False, 'error': "unknown tool 'delete_files'; available: ['calculate', 'convert_units', 'days_between']"}
calculate      -> {'ok': False, 'error': 'ValueError: not allowed: Call(func=Attribute(value=Call(func=Name'}
```

The schema was extracted from the function itself. Then seven requests passed through: the calculation succeeded. The first conversion request was rejected for its argument names, the second for the value's type, and the third succeeded. The day count succeeded. The non-existent tool was rejected with the list of available tools. Most importantly: the attempt to run code through the calculator was rejected, because it accepts only numbers and operations. Had we used `eval`, the file would have been deleted.

## Common mistakes

- **Executing the model's request without validation.** Names and types are sometimes wrong.
- **Using eval or running system commands from model text.** An open door to any attack.
- **Crashing the program on a tool error.** Return the error as a message the model can fix.
- **A vague tool description.** The model picks the wrong tool.
- **Tools with broad privileges.** A "run any command" tool makes every mistake a disaster.

## Exercises

**1.** A function `weather(city: str, days: int)`. What does the code return for `{"city": "Riyadh", "days": "3"}`?

<details>
<summary>Solution</summary>

An error: `days must be int, got str`.

</details>

**2.** Why do we accept an integer where a float is required, but not the reverse?

<details>
<summary>Solution</summary>

Because 5 equals 5.0 with no loss, while 5.7 cannot become an integer without losing information.

</details>

**3.** Write a good description for a tool that searches customer orders.

<details>
<summary>Solution</summary>

For example: "Find a customer order by order number, and return its status and shipping date. Does not modify the order".

</details>

## Summary

- The model requests the tool with structured text, and the code executes.
- The schema is extracted from the function: a name, a description and typed parameters.
- Validate before executing, and return errors as messages.
- Never eval; we measured: an attempt to delete a file through the calculator was rejected.

## References

1. Schick et al. (2023), [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)
2. Patil et al. (2023), [Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334)
3. Python documentation, [ast: Abstract Syntax Trees](https://docs.python.org/3/library/ast.html)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/22-agents/02-tool-calling.md) · [Previous: What is an agent?](../22-agents/01-what-is-an-agent.md) · [Next: The agent loop from scratch](../22-agents/03-agent-loop.md)
<!-- /nav -->
