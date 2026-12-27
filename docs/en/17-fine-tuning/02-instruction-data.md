<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/02-instruction-data.md) · [Previous: When should you fine-tune?](../17-fine-tuning/01-when-to-fine-tune.md) · [Next: SFT: instruction tuning](../17-fine-tuning/03-sft.md)
<!-- /nav -->

# Prepare instruction data

## What you will learn

- The shape of instruction examples: question, answer and an end marker.
- The mask that puts the loss on the answer alone.
- How to build instruction data that is clean, balanced and does not leak.

## The problem

A model learns whatever the loss is computed on. If we computed it on question and answer together, the model would spend most of its effort learning to write questions, because they are longer. If we forgot the end marker, it would not know when to stop and would continue after the answer with a new question of its own. This lesson builds the data so the model learns exactly the right thing.

## An everyday example

A teacher marks an exam paper. No marks are given for copying the question, only for the answer. If the student writes the answer and then keeps writing unrelated text, marks are lost. The mask is the first marking rule, and the end marker is the second.

## The idea in a picture

```mermaid
flowchart LR
    Q["### Q question ### A"] -->|"mask 0"| L["No loss"]
    A["Answer"] -->|"mask 1"| M["Loss"]
    E["End token"] -->|"mask 1"| M
```

## Explanation

**The template.** We write each example as `### Q`, then the question, then `### A`, then the answer, then the end token. We chose as the end token the same token 0 that separated documents in pre-training, so the model already knows that text stops there. Large models use chat templates with special tokens, and the idea is the same.

**The mask.** We encode the question with the template, encode the answer with the end token, then build a mask: zero for every question token and one for every answer token. When computing the loss we multiply each position's loss by the mask, and divide the sum by the number of ones. The model sees the whole question but is only judged on what it writes after `### A`.

**The shift.** Remember the model predicts the next token. The input is the tokens from the first to the one before last, the target from the second to the last, and the mask is shifted with the target. The first position with a mask of one is where the model must predict the first token of the answer, that is, the last token of `### A\n`.

**Padding.** The examples in a batch have different lengths, so we fill the short ones with token 0 up to the longest, and padding has a mask of zero. Note that the real end token has a mask of one and the padding after it has zero, even though they are the same number.

**Balance and leakage.** Building examples automatically makes two mistakes easy. The first is imbalance: if 90% of examples were English, the model would learn that "English" is a safe answer. So we pick the text's language, the question's language and the task with equal chances. The second is leakage: if training and test examples came from the same sentences, the model would memorise them. So we split the sentences in two first, then build training examples from the first half and test examples from the second.

## Work it out by hand

The question with the template is 5 tokens, and the answer one token plus the end token: 7 in total. The input is tokens 1 to 6, the target tokens 2 to 7. The original mask is $[0,0,0,0,0,1,1]$, and after the shift $[0,0,0,0,1,1]$. If the losses at the last two positions are 0.4 and 0.2, the loss is $(0.4 + 0.2)/2 = 0.3$, whatever the losses at the question positions.

## Try it in code

```python
from collections import Counter
from labs.llm.finetune import batch, encode, make_tasks
from labs.llm.tokenizer import Tokenizer

text = "### Q\nما لغة هذا النص؟ Which language is this text? How many words in: كم كلمة في:\n### A\nالعربية English Arabic الإنجليزية 2 3 4 5 6\n" * 20
tok = Tokenizer.train(text, 320)

ids, mask = encode(tok, "How many words in: one two three", "3", context=64)
print([tok.decode([i]) for i in ids])
print(mask)

x, y, m = batch([("How many words in: one two three", "3"), ("كم كلمة في: نعم لا", "2")], tok, context=64)
print("input", tuple(x.shape), "target", tuple(y.shape), "answer tokens per row", m.sum(1).tolist())

sentences = {"ar": ["جملة عربية فيها عدة كلمات مختلفة هنا"] * 3, "en": ["an English sentence with several different words here"] * 3}
tasks = make_tasks(sentences, 2000, seed=0)
print(Counter(("language" if q.startswith(("ما لغة", "Which")) else "count", "ar" if q[0] > "z" else "en") for q, _ in tasks))
```

```text
['###', ' Q', '\n', 'H', 'ow', ' m', 'an', 'y', ' w', 'or', 'ds', ' i', 'n', ':', ' ', 'o', 'n', 'e', ' t', 'w', 'o', ' t', 'h', 'r', 'e', 'e', '\n', '###', ' A', '\n', '3', '\x00']
[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
input (2, 31) target (2, 31) answer tokens per row [2.0, 2.0]
Counter({('language', 'en'): 524, ('count', 'ar'): 512, ('language', 'ar'): 490, ('count', 'en'): 474})
```

The ones in the mask fall only on "3" and the end token. In the batch both examples now have the same length through padding, and each has two counted tokens. The tasks and question languages are roughly balanced.

## Common mistakes

- **Loss on the question.** The model learns to write questions.
- **Forgetting the end token.** The model does not stop.
- **A mask of one on padding.** The model learns to write zeros after the answer.
- **Not shifting the mask with the target.** The loss is computed one token off.
- **Test examples from training sentences.**

## Exercises

**1.** A question of 40 tokens and an answer of 2. If you computed the loss on every token, what percentage would be for the answer?

<details>
<summary>Solution</summary>

$3/42 \approx 7\%$ with the end token. Over 90% of the signal goes to learning questions.

</details>

**2.** Why do we divide by the number of ones in the mask and not the number of all tokens?

<details>
<summary>Solution</summary>

So the loss is the mean over answer tokens. Dividing by everything would make the loss size depend on question length, changing the effective learning rate from batch to batch.

</details>

**3.** Add a "what is the first word?" task to `make_tasks` while keeping the balance.

<details>
<summary>Solution</summary>

Choose the task with `rng.choice` among three instead of `rng.random() < 0.5`, and write a function returning `(f"What is the first word in: {text}", text.split()[0])` or its Arabic form.

</details>

## Summary

- The template: `### Q`, the question, `### A`, the answer, the end token.
- The mask is one on the answer and end token only, and is shifted with the target.
- Padding has a mask of zero.
- Balance tasks and languages, and split the sentences before building examples.

## References

1. Hugging Face, [Chat Templates](https://huggingface.co/docs/transformers/main/en/chat_templating)
2. Taori et al. (2023), [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca)
3. Zhou et al. (2023), [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/02-instruction-data.md) · [Previous: When should you fine-tune?](../17-fine-tuning/01-when-to-fine-tune.md) · [Next: SFT: instruction tuning](../17-fine-tuning/03-sft.md)
<!-- /nav -->
