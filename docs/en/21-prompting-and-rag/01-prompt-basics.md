<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/01-prompt-basics.md) · [Previous: Energy and monitoring](../20-infrastructure/06-energy-and-monitoring.md) · [Next: System prompts](../21-prompting-and-rag/02-system-prompts.md)
<!-- /nav -->

# How to write a good prompt

## What you will learn

- Why the text of a request (a prompt) changes the quality of the answer, though the model itself did not change.
- The parts of a good prompt: role, task, context, constraints, answer format and examples.
- What examples cost in tokens, and when they are worth it.

## The problem

A language model continues the text in front of it with the most likely continuation. If you write "summarise this", every summary is possible: a line or a page, for a manager or a child, in Arabic or in English. The model does not read your mind; it reads only your text. Every piece of information you did not write, it will guess. A guess may hit, but it does not repeat reliably. Writing a good prompt is the art of reducing guessing.

## An everyday example

Imagine sending a new employee who is very smart but knows nothing about your company. If you tell them "prepare a report", they will come back with something, but probably not what you wanted. If you say "prepare a one-page report for the sales manager, on last quarter's sales, with three points and a table, and leave the recommendations for the end", they will come back with what you want the first time. The language model is this employee: smart, and knowing only what you tell it.

## The idea in a picture

```mermaid
flowchart LR
    R["Role: who is speaking?"] --> P["The full prompt"]
    T["Task: a clear verb"] --> P
    C["Context: what it needs to know"] --> P
    F["Answer format and constraints"] --> P
    E["Examples when needed"] --> P
    P --> M["The model"]
```

## Explanation

**The task as a clear verb.** Start with a verb that defines the work: summarise, classify, extract, translate, compare. Then specify the subject and the audience. "Summarise the following email for the support manager" is far clearer than "what do you make of this?". The audience matters: a summary for a doctor differs from one for a patient.

**Context.** The model does not know your files, your company or what happened yesterday. Put in the prompt only what it needs: the text to summarise, special terms, previous decisions. And separate the context from the instructions with clear markers, such as a "Context:" heading or tags, so the model does not confuse text it processes with text it obeys.

**Answer format and constraints.** Say how you want the answer: three bullets, a table, under a hundred words, in Arabic. And say what to avoid: "do not invent numbers; if you cannot find the information, say you do not know". Explicit constraints are stronger than implicit wishes. And a positive request is clearer than a negation: "write in short sentences" is better than "do not write long sentences".

**Examples (few-shot).** When the required format is hard to describe in words, give one to three examples: an input and its output. The model imitates the pattern with surprising precision. But examples cost: they are sent with every request, adding tokens, price and time. And the model may imitate unintended details of the examples, such as their length or topic. So choose varied examples, and add them only when the description alone fails.

**Iterate and measure.** There is no perfect prompt on the first try. Write, try on several real inputs, notice where the model errs, and revise. Most importantly: evaluate on a fixed set of examples (module 18), not on one example you liked. A small change may improve one case and spoil three.

## Work it out by hand

A base prompt of 40 tokens, and each example adds 30 tokens. With three examples: $40 + 3 \times 30 = 130$ tokens, over three times as many. If you send the prompt 10,000 times a day, the examples alone add $90 \times 10000 = 900{,}000$ tokens a day. This is why we first try without examples, and add them only if they actually improve the result.

## Try it in code

```python
import re

def count_tokens(text):
    return len(re.findall(r"\w+|[^\w\s]", text))              # approximation: one word or mark per token

def build_prompt(task, role=None, context=None, output=None, examples=()):
    parts = [f"You are {role}."] if role else []
    if context:
        parts.append(f"Context:\n<<<\n{context}\n>>>")           # markers separate processed text from instructions
    parts.append(f"Task: {task}")
    for given, wanted in examples:
        parts.append(f"Example input: {given}\nExample output: {wanted}")
    if output:
        parts.append(f"Answer format: {output}")
    return "\n".join(parts)

CHECKS = {
    "clear verb": r"\b(summari[sz]e|classify|extract|translate|compare|list)\b",
    "audience": r"\bfor (a|an|the) \w+",
    "context given": r"Context:",
    "answer format": r"Answer format:",
    "fallback when unsure": r"(don't|do not) know",
}

def review(prompt):
    return [name for name, pattern in CHECKS.items() if not re.search(pattern, prompt, re.I)]

email = "Hi, my order #4411 arrived broken. I want a refund, not a replacement. Please reply soon."
vague = "What do you make of this? " + email
clear = build_prompt(
    "Summarize the customer email for the support manager. If the request is unclear, say you do not know.",
    role="an assistant for a customer support team",
    context=email,
    output="three bullets: problem, what the customer wants, urgency",
)
print(clear)
print("missing in the vague prompt:", review(vague))
print("missing in the clear prompt:", review(clear))

shots = [("The app crashes on login.", "- problem: crash at login\n- wants: a fix\n- urgency: high"),
         ("Can I change my delivery address?", "- problem: none\n- wants: address change\n- urgency: low"),
         ("Charged twice this month!", "- problem: double charge\n- wants: refund\n- urgency: high")]
for n in (0, 1, 3):
    print(f"{n} examples: {count_tokens(build_prompt('Summarize the customer email.', context=email, examples=shots[:n]))} tokens")
```

```text
You are an assistant for a customer support team.
Context:
<<<
Hi, my order #4411 arrived broken. I want a refund, not a replacement. Please reply soon.
>>>
Task: Summarize the customer email for the support manager. If the request is unclear, say you do not know.
Answer format: three bullets: problem, what the customer wants, urgency
missing in the vague prompt: ['clear verb', 'audience', 'context given', 'answer format', 'fallback when unsure']
missing in the clear prompt: []
0 examples: 37 tokens
1 examples: 64 tokens
3 examples: 114 tokens
```

The vague prompt lacks everything on our list, and the clear prompt lacks nothing. And notice the token counts: each example adds dozens of tokens to every request. This checklist is simple, but it catches the most common mistakes before you even try the prompt on a model.

## Common mistakes

- **A prompt with no audience and no format.** The model guesses, and the guess changes between runs.
- **Mixing context with instructions.** The model may obey a sentence inside the processed text.
- **Examples that are too similar.** The model imitates their length and topic, not just the rule.
- **Judging a prompt by one example.** Evaluate on a fixed set.
- **A needlessly long prompt.** Many unimportant details distract attention and cost tokens.

## Exercises

**1.** Rewrite "write about the weather" as a clear prompt.

<details>
<summary>Solution</summary>

For example: "Write a 60-word paragraph for primary school pupils explaining why it rains, in short sentences with an everyday example".

</details>

**2.** A base prompt of 50 tokens, each example 25 tokens. How many tokens with five examples?

<details>
<summary>Solution</summary>

$50 + 5 \times 25 = 175$ tokens.

</details>

**3.** Why do we put markers around the text to be summarised?

<details>
<summary>Solution</summary>

So the model knows where the processed text ends and the instructions begin, and does not obey a sentence inside the text.

</details>

## Summary

- The model knows only what you write; every gap becomes a guess.
- A good prompt: a role, a task with a clear verb, separated context, an answer format, and constraints.
- Examples are powerful but cost tokens with every request.
- Try and measure on a fixed set, not on one example.

## References

1. Brown et al. (2020), [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
2. Anthropic, [Prompt engineering overview](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview)
3. OpenAI, [Prompt engineering guide](https://platform.openai.com/docs/guides/prompt-engineering)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/21-prompting-and-rag/01-prompt-basics.md) · [Previous: Energy and monitoring](../20-infrastructure/06-energy-and-monitoring.md) · [Next: System prompts](../21-prompting-and-rag/02-system-prompts.md)
<!-- /nav -->
