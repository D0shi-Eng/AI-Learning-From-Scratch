<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/04-build-your-eval.md) · [Previous: Benchmarks and how they mislead](../18-evaluation/03-benchmarks.md) · [Next: LLM as judge](../18-evaluation/05-llm-as-judge.md)
<!-- /nav -->

# Build your own eval

## What you will learn

- How to build an evaluation set for your own task, not for a published benchmark.
- Normalising answers before comparing them, especially in Arabic.
- Error analysis: reading and grouping errors before any improvement.

## The problem

Published benchmarks measure general abilities. Your task has its own shape: your customers' questions, your field's terms, their language. A model that excels at MMLU may fail your company's questions. The evaluation you build yourself is what tells you whether the model is ready. But building one is easy to get wrong: a literal comparison that counts a spelling variant as wrong, examples that are all easy, and a single number that hides where the model fails.

## An everyday example

A restaurant manager wants to know whether the new chef is good. Tasting one dish is not enough. They choose dishes from every section of the menu, some easy and some hard, and note for each dish what is wrong, if anything: too much salt, undercooked. After twenty dishes they know where the chef needs training.

## The idea in a picture

```mermaid
flowchart TB
    U["Real use"] --> C["Categories covering it"]
    C --> E["Examples per category"]
    E --> N["Normalise answers"]
    N --> S["Accuracy per category"]
    S --> A["Read and group errors"]
    A -->|"new examples"| E
```

## Explanation

**Start from use.** Write a list of the kinds of question the model will actually face, then give each kind examples. In our task the kinds are the language task and the counting task, each asked in Arabic and English: four categories. In a real task the categories might be billing questions, complaints, and out-of-scope questions the model must decline.

**Size.** 300 examples give a margin of about four points on overall accuracy, and the margin per category is larger because it has fewer examples. We compute this precisely in lesson six. The rule of thumb: dozens of examples per category at least, and hundreds if you want to tell two close systems apart.

**Normalisation.** Before comparing the model's answer with the correct one, we normalise both: remove extra spaces and unify the case of English letters. In Arabic: unify the hamza forms (أ إ آ to ا), taa marbuta and haa, yaa and alif maqsura, and remove diacritics and tatweel. Every normalisation rule is a decision: the same Arabic letters with different diacritics can be different words. Do not normalise what changes the meaning in your task.

**Error analysis.** The number says how often the model fails; the errors themselves say why. Read at least twenty errors and group them. In our counting task: is it off by one or by a lot? Does it count too low or too high? Are large counts harder? This steers the next step more than any overall number.

## Work it out by hand

300 examples, 150 for counting at 70% and 150 for language at 99%. Overall accuracy is $(105 + 148.5) / 300 = 84.5\%$. A good number that hides a third of counting questions being wrong. If real use were 90% counting, the expected accuracy would be $0.9 \times 70 + 0.1 \times 99 = 72.9\%$. The weight of categories in the overall number must match use.

## Try it in code

```python
import re
from collections import Counter

DIACRITICS = re.compile(r"[\u064b-\u0652\u0640]")
def normalise(text):
    text = DIACRITICS.sub("", text.strip().lower())
    text = re.sub("[أإآ]", "ا", text).replace("ة", "ه").replace("ى", "ي")
    return " ".join(text.split())

pairs = [("العربية", "العربيه"), ("الإنجليزية", "الانجليزية"), (" English ", "english"), ("مُوسى", "موسي"), ("Arabic", "English")]
for expected, got in pairs:
    print(f"literal={expected == got!s:5} normalised={normalise(expected) == normalise(got)!s:5} {expected!r} vs {got!r}")

errors = [(5, 4), (3, 3), (6, 5), (2, 3), (6, 4), (4, 4), (5, 6), (6, 5)]   # (correct, model answer)
wrong = [(a, b) for a, b in errors if a != b]
print("off by:", Counter(b - a for a, b in wrong))
print("errors by true count:", Counter(a for a, _ in wrong))
```

```text
literal=False normalised=True  'العربية' vs 'العربيه'
literal=False normalised=True  'الإنجليزية' vs 'الانجليزية'
literal=False normalised=True  ' English ' vs 'english'
literal=False normalised=True  'مُوسى' vs 'موسي'
literal=False normalised=False 'Arabic' vs 'English'
off by: Counter({-1: 3, 1: 2, -2: 1})
errors by true count: Counter({6: 3, 5: 2, 2: 1})
```

Normalisation rescued four correct answers that a literal comparison would count as wrong, and did not confuse "Arabic" with "English". Now the error analysis of the real tuned model on 300 examples:

> This block needs the 10M model on your computer. Train it first with the commands in [Train a 10M model](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import torch
from collections import Counter
from pathlib import Path
from labs.llm.finetune import add_lora, answer, by_task, task_data, tune
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
model, _ = load("runs/10m/best.pt", "cuda")
torch.manual_seed(0)
tune(model, add_lora(model), train, tok, lr=1e-3, device="cuda")
model.eval()
print("per category:", by_task(model, tok, test, "cuda"))
counting = [(q, int(a), answer(model, tok, q, device="cuda")) for q, a in test if q.startswith(("كم", "How"))]
wrong = [(q, a, got) for q, a, got in counting if got != str(a)]
print(f"counting errors: {len(wrong)} of {len(counting)}")
print("not a number:", sum(not got.isdigit() for _, _, got in wrong))
print("off by:", sorted(Counter(int(got) - a for _, a, got in wrong if got.isdigit()).items()))
print("error rate by true count:", {n: f"{sum(a == n for _, a, _ in wrong)}/{sum(a == n for _, a, _ in counting)}" for n in range(2, 7)})
```

```text
per category: {'count-ar': 0.73, 'count-en': 0.64, 'language-ar': 1.0, 'language-en': 1.0}
counting errors: 49 of 159
not a number: 0
off by: [(-1, 16), (1, 30), (2, 3)]
error rate by true count: {2: '6/29', 3: '14/39', 4: '11/32', 5: '15/26', 6: '3/33'}
```

These numbers set the next step: every counting error is a real number, so the model understood the answer's format. Most are off by one, and counting one too many is about twice as common as one too few. The error rate grows from a count of 2 to 5, then drops at 6. The reason is that 6 is the largest count in training: one too many gives 7, an answer the model never saw, so it does not say it. The model leans towards overcounting, and the ceiling in the data protects it at 6 alone. If we wanted to improve counting, extra examples should include counts above 6 and longer sentences.

## Common mistakes

- **Literal comparison in Arabic.** Hamza and taa marbuta forms make correct answers wrong.
- **Normalisation that changes meaning.** Normalise only what does not matter in your task.
- **An overall number without categories.** It hides the failing category.
- **Only easy examples.** Accuracy is high and the model is not ready.
- **Improving before reading the errors.** You fix what needs no fixing.

## Exercises

**1.** A model answers "الأنجليزية" and the correct answer is "الإنجليزية". Should it count as correct?

<details>
<summary>Solution</summary>

In our task yes, since what matters is knowing the language, not spelling, and normalisation makes them equal. In a spelling-check task, no.

</details>

**2.** Design evaluation categories for an assistant that answers clinic appointment questions.

<details>
<summary>Solution</summary>

Booking, cancelling, rescheduling, opening-hours questions, medical questions it must refer to a doctor, and off-topic questions, each in Arabic and English.

</details>

**3.** Why read the errors ourselves instead of settling for statistics?

<details>
<summary>Solution</summary>

Because reading reveals patterns we did not expect and so wrote no counter for, such as an answer in the wrong language or a sentence with digits that confuse counting.

</details>

## Summary

- Build the evaluation from real-use categories, with enough examples per category.
- Normalise answers before comparing, without normalising what changes meaning.
- Read and group errors before any improvement.
- Our counting errors are mostly one too many, and drop at 6 because it is the largest count the model saw.

## References

1. Ribeiro et al. (2020), [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://arxiv.org/abs/2005.04118)
2. Rajpurkar et al. (2016), [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250)
3. Hamel Husain, [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/18-evaluation/04-build-your-eval.md) · [Previous: Benchmarks and how they mislead](../18-evaluation/03-benchmarks.md) · [Next: LLM as judge](../18-evaluation/05-llm-as-judge.md)
<!-- /nav -->
