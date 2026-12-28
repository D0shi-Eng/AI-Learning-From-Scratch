<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/01-what-is-an-llm.md) · [السابق: الانتباه الفعال](../10-transformers/08-efficient-attention.md) · [التالي: Temperature وطرق أخذ العينات](../11-llms/02-sampling-and-temperature.md)
<!-- /nav -->

# ما هو النموذج اللغوي الكبير؟

## ماذا ستتعلم

- ما هو النموذج اللغوي الكبير بالضبط: آلة تعطي توزيع احتمال للرمز التالي، تُستدعى مرة بعد مرة.
- مراحل صنعه الثلاث: التدريب المسبق، والضبط على التعليمات، والضبط على التفضيل.
- ماذا «يعرف» نموذجنا الصغير فعلًا، وماذا لا يعرف.

## المشكلة

يبدو ChatGPT وClaude وGemini كأنها تفكر وتتحدث. لكن من الداخل، كل واحد منها يفعل شيئًا واحدًا متكررًا: يقرأ النص حتى الآن، ويعطي لكل رمز في مفرداته احتمالًا أن يكون التالي، ثم يُختار رمز ويُضاف، وتعاد العملية. فهم هذه الحقيقة البسيطة يفسر قدراتها، ويفسر أيضًا أخطاءها الغريبة.

## مثال من الحياة

لعبة إكمال الجمل: أقول «في الصباح أشرب كوبًا من...» فتقول «القهوة» أو «الشاي». لم تفكر طويلًا، لكنك رأيت آلاف الجمل المشابهة. الآن تخيل لاعبًا قرأ تريليونات الكلمات: سيكمل الجمل بدقة مذهلة، حتى جمل مثل «حل المعادلة 2س + 3 = 7: س =». ليكمل هذه، يجب أن يكون قد تعلم شيئًا يشبه الحساب.

## الفكرة بالرسم

```mermaid
flowchart TB
    P["التدريب المسبق: الرمز التالي على تريليونات الرموز"] --> S["الضبط على التعليمات: سؤال وجواب"]
    S --> R["الضبط على التفضيل: أي جواب أفضل؟"]
    R --> A["مساعد"]
```

## الشرح

**التدريب المسبق.** محول مفكك، كالذي بنيناه في الوحدة 10، يُدرب على هدف واحد: الرمز التالي، على أكبر كمية نص ممكنة. هنا يتعلم اللغة والحقائق والأسلوب وأنماط الاستدلال. هذه المرحلة تستهلك أغلب الحساب: أسابيع على آلاف البطاقات. الناتج «نموذج أساسي» يكمل النصوص، لكنه لا يجيب عن الأسئلة بالضرورة: اسأله سؤالًا، فقد يكمله بأسئلة أخرى.

**الضبط على التعليمات.** نكمل التدريب على أمثلة بصيغة محادثة: سؤال من المستخدم وجواب جيد. البيانات أصغر بكثير، لكنها تعلّم النموذج دور المساعد. فعلنا هذا في الوحدة 17 بـLoRA على نموذجنا.

**الضبط على التفضيل.** نعرض جوابين للسؤال نفسه، ويختار بشر أو نموذج الأفضل، ثم ندرب النموذج على أن يفضل مثله: RLHF أو DPO. هنا يتعلم أن يكون مفيدًا وصادقًا ويرفض الضار. سنفصل هذا في الوحدة 15.

**ما معنى «كبير»؟** لا يوجد حد رسمي. نموذجنا 10 ملايين معامل، وGPT-2 كان 1.5 مليار، وأكبر النماذج المفتوحة اليوم مئات المليارات. الكبر يأتي معه قدرات لا تظهر في الصغير: اتباع تعليمات معقدة، والترجمة دون تدريب خاص، والبرمجة. لكن الآلية هي نفسها، ونموذجنا الصغير يكفي لنرى كل أجزائها.

## احسبها بيدك

كم مرة يُستدعى النموذج لجواب من 200 رمز؟ مرة لكل رمز جديد: 200 مرة. نموذج بـ8 مليارات معامل يحتاج نحو $2 \times 8 \times 10^9 = 1.6 \times 10^{10}$ عملية لكل رمز، فالجواب كله نحو $3.2 \times 10^{12}$ عملية. بطاقة تحقق 50 تريليون عملية في الثانية تنهيه نظريًا في أقل من عُشر ثانية، لكن قراءة 16 GB من الأوزان لكل رمز هي التي تبطئ فعلًا، كما رأينا في الوحدة 20.

## جرّبها بالكود

```python
import numpy as np

# نموذج لغوي صغير جدًا مكتوب يدويًا: لكل كلمة احتمالات الكلمة التالية
model = {
    "<start>": {"the": 0.7, "a": 0.3},
    "the": {"cat": 0.5, "dog": 0.3, "sun": 0.2},
    "a": {"cat": 0.4, "dog": 0.6},
    "cat": {"sleeps": 0.6, "eats": 0.4},
    "dog": {"barks": 0.7, "eats": 0.3},
    "sun": {"shines": 1.0},
    "sleeps": {"<end>": 1.0}, "eats": {"<end>": 1.0}, "barks": {"<end>": 1.0}, "shines": {"<end>": 1.0},
}

def generate(choose):
    word, words = "<start>", []
    while True:
        options = model[word]
        word = choose(options)
        if word == "<end>":
            return " ".join(words)
        words.append(word)

greedy = lambda options: max(options, key=options.get)
print("greedy, always the most likely:", generate(greedy))
rng = np.random.default_rng(0)
sample = lambda options: rng.choice(list(options), p=list(options.values()))
print("sampled five times:", [generate(sample) for _ in range(5)])

def probability(sentence):
    words = ["<start>"] + sentence.split() + ["<end>"]
    return np.prod([model[a].get(b, 0.0) for a, b in zip(words, words[1:])])
for s in ("the cat sleeps", "a dog barks", "the sun barks"):
    print(f"P('{s}') = {probability(s):.3f}")
```

```text
greedy, always the most likely: the cat sleeps
sampled five times: ['the cat sleeps', 'a dog barks', 'the sun shines', 'a cat eats', 'a dog barks']
P('the cat sleeps') = 0.210
P('a dog barks') = 0.126
P('the sun barks') = 0.000
```

هذا كل ما يفعله النموذج اللغوي، لكن بجدول صغير مكتوب يدويًا بدل محول بمليارات المعاملات. الاختيار الجشع يعطي دائمًا الجملة نفسها، وأخذ العينات يعطي تنوعًا. والنموذج يعطي احتمالًا لأي جملة، وجملة «the sun barks» احتمالها صفر لأنها لم ترد في جدوله. والآن نموذجنا الحقيقي ذو العشرة ملايين معامل:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model on the author's machine -->
```python
import torch
from pathlib import Path
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
llm, _ = load("runs/10m/best.pt", "cpu")
print(f"parameters: {llm.count():,}, vocabulary: {llm.config.vocab}, context: {llm.config.context}")
prompt = "The city of"
tokens = torch.tensor([tokenizer.encode(prompt)])
with torch.no_grad():
    probabilities = llm(tokens)[0, -1].softmax(-1)
top = probabilities.topk(5)
print("next-token candidates:", [(tokenizer.decode([i]), round(p, 3)) for p, i in zip(top.values.tolist(), top.indices.tolist())])
print("greedy continuation:", repr(tokenizer.decode(llm.generate(tokens, 25, temperature=0)[0].tolist())))
```

```text
parameters: 10,101,760, vocabulary: 8192, context: 256
next-token candidates: [(' S', 0.072), (' B', 0.053), (' L', 0.047), (' K', 0.039), (' N', 0.036)]
greedy continuation: 'The city of Santa Cruz de la Loire in the northwest of France.\nThe city of Sant'
```

النموذج أعطى توزيعًا على 8192 رمزًا، وأعلى خمسة منها حروف أولى لأسماء مدن مثل S وB وL، لأن أغلب أسماء المدن نادرة فيقسمها الـtokenizer إلى قطع تبدأ بحرف. ولا يتجاوز أي منها 8%: بعد «The city of» خيارات كثيرة معقولة. والإكمال الجشع جملة إنجليزية سليمة الشكل بأسلوب ويكيبيديا، لكن محتواها مخترع: النموذج تعلم كيف تبدو الجمل، لا ما هو صحيح منها. هذا هو الفرق بين نموذج بعشرة ملايين معامل ونموذج بعشرات المليارات.

## أخطاء شائعة

- **ظن أن النموذج يبحث في قاعدة بيانات.** يولد من أوزانه، ولا يستعيد نصًا مخزنًا.
- **معاملة النموذج الأساسي كمساعد.** بدون ضبط على التعليمات، يكمل النص فقط.
- **ظن أن الجواب يُكتب دفعة واحدة.** يُكتب رمزًا بعد رمز، وكل رمز يؤثر على ما بعده.
- **قياس الذكاء بعدد المعاملات وحده.** البيانات وجودة الضبط مهمة بالقدر نفسه.
- **نسيان أن «الرمز» ليس كلمة.** الحدود والأسعار والسياق كلها بالرموز.

## تمارين

**1.** ما احتمال «a cat eats» في نموذجنا اليدوي؟

<details>
<summary>الحل</summary>

$0.3 \times 0.4 \times 0.4 \times 1.0 = 0.048$.

</details>

**2.** كم استدعاء يحتاج النموذج لكتابة جواب من 500 رمز؟

<details>
<summary>الحل</summary>

500 استدعاء، واحد لكل رمز، بعد مرور أولي على السؤال.

</details>

**3.** لماذا يكمل النموذج الأساسي سؤالك بأسئلة أخرى أحيانًا؟

<details>
<summary>الحل</summary>

لأنه رأى في التدريب قوائم أسئلة كثيرة، وأكثر ما يتبع سؤالًا في تلك النصوص سؤال آخر. الضبط على التعليمات يغير ذلك.

</details>

## الخلاصة

- النموذج اللغوي يعطي توزيعًا للرمز التالي ويُستدعى لكل رمز.
- يُصنع على مراحل: تدريب مسبق، ثم ضبط على التعليمات، ثم ضبط على التفضيل.
- نموذجنا الصغير يتقن شكل اللغة ويخترع المحتوى.
- القدرات تكبر مع الحجم والبيانات، والآلية واحدة.

## المراجع

1. Radford et al. (2019)، [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
2. Brown et al. (2020)، [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
3. Ouyang et al. (2022)، [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/01-what-is-an-llm.md) · [السابق: الانتباه الفعال](../10-transformers/08-efficient-attention.md) · [التالي: Temperature وطرق أخذ العينات](../11-llms/02-sampling-and-temperature.md)
<!-- /nav -->
