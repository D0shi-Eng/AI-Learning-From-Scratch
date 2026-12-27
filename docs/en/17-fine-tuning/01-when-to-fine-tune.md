<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/01-when-to-fine-tune.md) · [Previous: When training fails](../16-train-from-scratch/12-training-failures.md) · [Next: Prepare instruction data](../17-fine-tuning/02-instruction-data.md)
<!-- /nav -->

# When should you fine-tune?

## What you will learn

- The difference between pre-training and fine-tuning.
- When better instructions or added information are enough, and when you need fine-tuning.
- The two tasks we will tune our model on in this module, and how we measure them.

## The problem

The ten-million-parameter model we trained continues text the way Wikipedia writes. Ask it "which language is this text?" and it will not answer but continue as if the question were the start of an article. That is not a flaw: it has never seen a question followed by a short answer. You have three ways to change its behaviour: improve how you ask, give it the information it needs along with the question, or change its weights by fine-tuning. The most common mistake is starting with the third when the first is what is needed.

## An everyday example

A smart new employee joins from another company. If you want a report in a certain format, an example is enough. If they need information about your clients, you hand them the file. But if you want them to master a new job that repeats every day in a fixed style, you train them for weeks. Training costs more, but its effect stays without repeating the explanation every time.

## The idea in a picture

```mermaid
flowchart TB
    Q{"What is the model missing?"} -->|"Understands but not the format"| P["Examples in the prompt"]
    Q -->|"Information it does not have"| R["Give it the information: RAG"]
    Q -->|"Fixed behaviour or a new skill"| F["Fine-tuning"]
    F --> L["LoRA first, full if needed"]
```

## Explanation

**Pre-training and fine-tuning.** Pre-training teaches the model language from a huge amount of general text and takes most of the compute. Fine-tuning continues from its weights with a small set of chosen examples, changing its behaviour on a specific task. In our case pre-training took 9 minutes on 115 million tokens, and fine-tuning will take about 20 seconds on 4000 examples.

**Start with the cheapest.** With large models, first try clearer instructions and examples inside the prompt: they may be enough. If the problem is missing or changing information, such as today's prices or your company's documents, give it to the model with the question, which is what the RAG module explains. Fine-tuning suits three cases: a fixed behaviour you want in every answer, a task that repeats over thousands of examples, or a small cheap model you want to do the work of a large one.

**Our model is a special case.** A ten-million-parameter model cannot learn from examples inside the prompt: that ability appears in much larger models. So fine-tuning is our only route here, which suits learning: we will see the effect of each tuning method in numbers.

**Our two tasks.** We build examples automatically from Wikipedia sentences the model did not train on. Task one: "which language is this text?", answered in the language of the question: "العربية" or "الإنجليزية" when asked in Arabic, "Arabic" or "English" when asked in English. Task two: "how many words in: ..." with two to six words. We chose them because their answers are known exactly, so we measure accuracy without human judgement, and because they differ: the model knows the material of the first from pre-training, while the second needs counting it never learned.

**The metric before tuning.** We compute accuracy on 300 examples from sentences not used in training. We also record the model's loss on Wikipedia text, to know whether it forgot anything it knew. We judge every tuning method by both numbers together.

## Try it in code

```python
from labs.llm.finetune import make_tasks, prompt

sentences = {
    "ar": ["تقع مدينة الرياض في وسط شبه الجزيرة العربية وهي عاصمة المملكة", "يعد نهر النيل أطول أنهار العالم حسب أغلب المصادر الحديثة"],
    "en": ["The Nile is one of the longest rivers in the world and flows north", "Riyadh is located in the centre of the Arabian Peninsula"],
}
for question, answer in make_tasks(sentences, 6, seed=3):
    print(repr(prompt(question) + answer))
```

```text
'### Q\nكم كلمة في: الحديثة نهر يعد حسب أطول\n### A\n5'
'### Q\nكم كلمة في: in north rivers longest is\n### A\n5'
'### Q\nكم كلمة في: النيل يعد\n### A\n2'
'### Q\nما لغة هذا النص؟ Riyadh is located in the centre of the Arabian Peninsula\n### A\nالإنجليزية'
'### Q\nHow many words in: the located centre Riyadh of is\n### A\n6'
'### Q\nكم كلمة في: the of Arabian Peninsula located\n### A\n5'
```

Every example is a question marked `### Q` and an answer marked `### A`. We will teach the model this format in the next lesson, and compute the loss on the answer alone.

## Common mistakes

- **Fine-tuning to add information that changes.** You will need to tune again with every change. Give the information with the question.
- **Fine-tuning before trying clearer instructions** on a large model.
- **A task without a metric.** You will not know whether tuning helped or hurt.
- **Measuring only the new task.** The model may forget what it knew.
- **Test examples from the training sentences.** The model looks better than it is.

## Exercises

**1.** A company wants an assistant that answers questions about leave policies, which change every three months. Fine-tuning or RAG?

<details>
<summary>Solution</summary>

RAG. The information changes, and the assistant should cite its source. Light tuning can be added later for the style of answers only.

</details>

**2.** Why did we choose two tasks whose answers are known exactly?

<details>
<summary>Solution</summary>

So we can measure accuracy automatically on hundreds of examples in seconds, and compare tuning methods with numbers, not opinion.

</details>

**3.** Design a third task whose answer is known exactly from Wikipedia sentences.

<details>
<summary>Solution</summary>

For example "what is the first word in: ..." or "does this text contain a number?" with "yes" or "no". What matters is that a clear rule extracts the answer from the text.

</details>

## Summary

- Pre-training teaches language, and fine-tuning changes behaviour on a task.
- Try instructions and information before tuning on large models.
- Choose a task with an automatic metric, and measure forgetting too.
- Our tasks: the text's language in the question's language, and word count.

## References

1. Ouyang et al. (2022), [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
2. Wei et al. (2021), [Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652)
3. Brown et al. (2020), [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/17-fine-tuning/01-when-to-fine-tune.md) · [Previous: When training fails](../16-train-from-scratch/12-training-failures.md) · [Next: Prepare instruction data](../17-fine-tuning/02-instruction-data.md)
<!-- /nav -->
