<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/03-structured-output.md) · [Previous: System prompts](../21-prompting-and-rag/02-system-prompts.md) · [Next: Vector search](../21-prompting-and-rag/04-vector-search.md)
<!-- /nav -->

# Structured output

## What you will learn

- Why programs need structured output such as JSON, not free text.
- Validating the output against a schema, and the repair loop when it fails.
- Constrained decoding: stopping the model from writing any token that breaks the required format.

## The problem

You want your program to read thousands of customer messages and extract from each: the problem type, the order number and the urgency, then put them in a database. The model answers with pleasant sentences like "Certainly! It seems the customer is upset...". The program does not understand pleasant sentences. It needs a fixed shape: fields with known names and known types, every time, without exception. And one format error stops the whole program.

## An everyday example

A government form: a free letter explaining your situation is not accepted, only fixed boxes: name, date in a certain format, ID number of ten digits. The clerk returns the form if a box is empty or filled wrongly. The schema is the form, validation is the clerk, and repair is refilling the wrong box.

## The idea in a picture

```mermaid
flowchart LR
    P["Prompt + schema"] --> M["Model"]
    M --> V{"Validate against schema"}
    V -->|"valid"| D["Program uses the data"]
    V -->|"error"| R["Retry with the error message"]
    R --> M
```

## Explanation

**JSON and the schema.** JSON is a simple text format for objects and lists, understood by every programming language. The schema describes the required shape: the mandatory fields, each field's type, and the allowed values. We put the schema in the prompt and ask for the answer in JSON only, with no text around it.

**Validate, then repair.** The model sometimes errs despite the request: it adds "Certainly!" before the JSON, forgets a field, or writes a disallowed value. So we always validate in code: extract the JSON and check it against the schema. If it fails, we retry with the specific error message: "the field urgency is missing". A clear error message usually makes the second attempt succeed. And we cap the attempts, then log the failed case instead of looping forever.

**Constrained decoding.** A stronger method: we do not wait for the error and then fix it; we prevent it. At each generation step, the model outputs a score for every token in the vocabulary. Before choosing, we remove every token that would make the text break the format, by setting its score to minus infinity. So the choice is only among valid tokens. The result is always well-formed, by construction rather than by hope. Many libraries and servers do this with JSON schemas or full grammars.

**A correct shape does not mean correct content.** Constrained decoding guarantees the answer is valid JSON with the required fields, not that the order number is correct. The model may confidently fill the boxes with wrong values. So check the content too where you can: does the order number actually exist in the database?

## Work it out by hand

Allowed: `positive`, `negative` and `neutral`. The model has written `ne`. The possible next tokens are only `g` (toward negative) and `u` (toward neutral); every other letter is removed. If the highest score is for the letter `x`, it is removed, and we take the higher of `g` and `u`. After `neg` only one path remains to the end.

## Try it in code

```python
import json
import re
import numpy as np

SCHEMA = {"problem": str, "order": int, "urgency": ["low", "medium", "high"]}

def validate(text):
    found = re.search(r"\{.*\}", text, re.S)                  # ignore any text around the JSON
    if not found:
        return None, "no JSON object found"
    try:
        data = json.loads(found.group())
    except json.JSONDecodeError as error:
        return None, f"invalid JSON: {error.msg}"
    for field, rule in SCHEMA.items():
        if field not in data:
            return None, f"the field {field} is missing"
        if isinstance(rule, list) and data[field] not in rule:
            return None, f"{field} must be one of {rule}"
        if isinstance(rule, type) and not isinstance(data[field], rule):
            return None, f"{field} must be {rule.__name__}"
    return data, None

replies = iter([                                                 # realistic model replies, stored here so the code runs without a server
    'Sure! Here is the data: {"problem": "broken item", "order": "4411"}',
    '{"problem": "broken item", "order": 4411}',
    '{"problem": "broken item", "order": 4411, "urgency": "high"}',
])
prompt = "Extract the fields as JSON."
for attempt in range(1, 4):
    data, error = validate(next(replies))
    print(f"attempt {attempt}: {'valid ' + str(data) if data else 'error: ' + error}")
    if data:
        break
    prompt += f"\nYour previous answer was rejected: {error}. Answer with JSON only."

labels, letters = ["positive", "negative", "neutral"], "abcdefghijklmnopqrstuvwxyz"

def decode(scores_for, constrained):
    text = ""
    while text not in labels and len(text) < 8:
        scores = scores_for(text).copy()
        if constrained:
            allowed = {label[len(text)] for label in labels if label.startswith(text)}
            scores[[i for i, ch in enumerate(letters) if ch not in allowed]] = -np.inf   # remove every letter that breaks the format
        text += letters[int(np.argmax(scores))]
    return text

valid = {False: 0, True: 0}
for seed in range(200):
    rng = np.random.default_rng(seed)
    table = {}
    model = lambda text: table.setdefault(text, rng.normal(size=26))   # a random model: the worst possible case
    for constrained in (False, True):
        valid[constrained] += decode(model, constrained) in labels
print(f"valid labels from 200 random models: free decoding {valid[False]}, constrained decoding {valid[True]}")
```

```text
attempt 1: error: order must be int
attempt 2: error: the field urgency is missing
attempt 3: valid {'problem': 'broken item', 'order': 4411, 'urgency': 'high'}
valid labels from 200 random models: free decoding 0, constrained decoding 200
```

The first attempt failed because the order number was written as text, not a number (notice the code ignored "Sure!" and extracted the JSON). The second fixed the number but forgot the urgency field, and the third is valid. In the second experiment we used the worst possible "model": completely random scores. Without constraints it very rarely writes an allowed word. With constraints, every answer is well-formed, although the model knows nothing. This is the power of constrained decoding: the guarantee comes from the code, not from the model's intelligence.

## Common mistakes

- **Trusting the model to always respect the format.** Validate in code every time.
- **Retrying without the error message.** The model repeats the same mistake.
- **Unlimited attempts.** Set a cap and log failed cases.
- **Confusing a correct shape with correct content.** Check the values too.
- **An overly complex schema.** Many nested fields increase errors; split the task.

## Exercises

**1.** Allowed: `yes` and `no`. The model has written nothing yet. Which letters are allowed?

<details>
<summary>Solution</summary>

Only `y` and `n`.

</details>

**2.** What error will the validator in the code return for `{"problem": "late", "order": 7, "urgency": "urgent"}`?

<details>
<summary>Solution</summary>

`urgency must be one of ['low', 'medium', 'high']`.

</details>

**3.** Why is constrained decoding alone not enough to extract the order number?

<details>
<summary>Solution</summary>

Because it guarantees the field is an integer, not that it is the right number; we check it against the database.

</details>

## Summary

- Programs need a fixed shape: JSON with a schema.
- Validate in code, and retry with the error message, up to a cap.
- Constrained decoding prevents errors by construction; we measured: every answer well-formed even from a random model.
- A correct shape is not correct content.

## References

1. Willard & Louf (2023), [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702)
2. JSON Schema, [Getting started](https://json-schema.org/learn/getting-started-step-by-step)
3. llama.cpp, [GBNF grammars](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/03-structured-output.md) · [Previous: System prompts](../21-prompting-and-rag/02-system-prompts.md) · [Next: Vector search](../21-prompting-and-rag/04-vector-search.md)
<!-- /nav -->
