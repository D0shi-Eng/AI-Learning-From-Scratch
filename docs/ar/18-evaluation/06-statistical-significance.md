<!-- nav -->
[الفهرس](README.md) · [English](../../en/18-evaluation/06-statistical-significance.md) · [السابق: النموذج حَكمًا](../18-evaluation/05-llm-as-judge.md) · [التالي: FP32 وFP16 وINT4](../19-optimization/01-number-formats.md)
<!-- /nav -->

# هل الفرق حقيقي؟

## ماذا ستتعلم

- فترة الثقة: كم يمكن أن يتغير الرقم لو أعدنا القياس بأمثلة أخرى.
- المقارنة المزدوجة: نظامان على الأمثلة نفسها.
- اختبار ماكنمار، والفرق بين «لا فرق» و«لم نجد فرقًا».

## المشكلة

نموذج A دقته 84% ونموذج B دقته 82% على 300 مثال. هل A أفضل؟ لو أعدنا القياس على 300 مثال آخر، فقد ينقلب الترتيب. الفرق الصغير قد يكون صدفة في اختيار الأمثلة. في هذه الدورة رأينا ذلك مرارًا: اختلاف البذور غيّر الدقة بنقطتين أو ثلاث. هذا الدرس يعطيك أدوات تقول متى يكون الفرق حقيقيًا.

## مثال من الحياة

استطلاع رأي سأل 300 شخص فقال 52% منهم «نعم». الصحف تكتب «الأغلبية تقول نعم»، لكن هامش الخطأ في 300 شخص نحو ست نقاط، فالحقيقة قد تكون 46% أو 58%. الرقم وحده بلا هامشه نصف معلومة.

## الفكرة بالرسم

```mermaid
flowchart TB
    T["300 نتيجة: صح أو خطأ"] --> R["أعد السحب مع الإرجاع 2000 مرة"]
    R --> D["2000 دقة"]
    D --> I["المئين 2.5 و97.5 = فترة 95%"]
```

## الشرح

**فترة الثقة بالـbootstrap.** عندنا 300 نتيجة صح أو خطأ. نسحب منها 300 نتيجة مع الإرجاع، فبعضها يتكرر وبعضها يغيب، ونحسب الدقة. نكرر ذلك 2000 مرة، ونرتب الدقات، ونأخذ القيمة عند 2.5% وعند 97.5%. هذه فترة ثقة 95%: تقريبًا، إذا كررنا التجربة كلها بأمثلة جديدة من التوزيع نفسه، فستقع الدقة الحقيقية داخل فترات بهذا الشكل في 95% من المرات. الطريقة لا تحتاج إلى معادلات، وتعمل مع أي مقياس.

**المقارنة المزدوجة.** عندما نقارن نظامين على الأمثلة نفسها، لا نقارن فترتيهما. بعض الأمثلة صعبة على الاثنين وبعضها سهل على الاثنين، وهذا لا يخبرنا شيئًا عن الفرق بينهما. نسحب الأمثلة نفسها للنظامين معًا ونحسب فرق الدقة، فنحصل على فترة للفرق. إذا لم تشمل الصفر، فالفرق حقيقي بثقة 95%.

**اختبار ماكنمار.** ينظر فقط إلى الأمثلة التي اختلف فيها النظامان: كم مرة أصاب A وأخطأ B، وكم مرة العكس. إذا كان النظامان متساويين فعلًا، فهذان العددان مثل رمي عملة. الاختبار يحسب احتمال رؤية فرق بهذا الحجم أو أكبر بالصدفة: قيمة p. إذا كانت أقل من 0.05 نقول إن الفرق دال.

**لم نجد فرقًا لا يعني لا فرق.** إذا كانت الفترة من $-4$ إلى $+4$ نقاط، فنحن لا نعرف هل الفرق صفر أم ثلاث نقاط. نحتاج إلى أمثلة أكثر لنعرف. والبذور مصدر تذبذب آخر: النظام نفسه بتدريب مختلف يعطي رقمًا مختلفًا، فمقارنة تشغيل واحد بتشغيل واحد تخلط الاثنين.

## احسبها بيدك

الدقة $p = 0.84$ على $n = 300$. الخطأ المعياري $\sqrt{p(1-p)/n} = \sqrt{0.84 \times 0.16 / 300} = 0.021$. فترة 95% تقريبًا $0.84 \pm 1.96 \times 0.021 = [0.80, 0.88]$. ولتصغير الهامش إلى النصف تحتاج إلى أربعة أضعاف الأمثلة، لأن الهامش يتناسب مع $1/\sqrt{n}$.

## جرّبها بالكود

```python
import math, random
from labs.llm.evaluate import bootstrap, mcnemar, paired_bootstrap

random.seed(0)
a = [int(random.random() < 0.84) for _ in range(300)]
low, high = bootstrap(a)
p = sum(a) / len(a)
margin = 1.96 * math.sqrt(p * (1 - p) / len(a))
print(f"accuracy={p:.3f} bootstrap=[{low:.3f}, {high:.3f}] formula=[{p - margin:.3f}, {p + margin:.3f}]")

# نظام ثانٍ يصيب نفس الأمثلة إلا 12 مثالًا أصابها الأول وحده و4 أصابها هو وحده
b = list(a)
right, wrong = [i for i, x in enumerate(a) if x], [i for i, x in enumerate(a) if not x]
for i in right[:12]:
    b[i] = 0
for i in wrong[:4]:
    b[i] = 1
print("difference:", (sum(a) - sum(b)) / 300, "paired interval:", paired_bootstrap(a, b))
only_a, only_b, p_value = mcnemar(a, b)
print(f"only A right={only_a} only B right={only_b} p={p_value:.3f}")
```

```text
accuracy=0.823 bootstrap=[0.783, 0.867] formula=[0.780, 0.866]
difference: 0.02666666666666667 paired interval: (0.0, 0.05333333333333334)
only A right=12 only B right=4 p=0.077
```

الطريقتان تعطيان فترة متقاربة. والفرق بين النظامين 2.7 نقطة. فترته المزدوجة لا تشمل الصفر إلا بالكاد أو تلمسه، وقيمة p لماكنمار قريبة من 0.05: حالة حدية لا نحسم فيها. والآن المقارنة الحقيقية من الوحدة 17: الضبط الكامل وLoRA على الأمثلة نفسها.

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, torch
from pathlib import Path
from labs.llm.evaluate import bootstrap, mcnemar, paired_bootstrap
from labs.llm.finetune import add_lora, answer, task_data, tune
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
base, _ = load("runs/10m/best.pt", "cuda")
results = {}
for method in ("full", "lora"):
    torch.manual_seed(0)
    model = copy.deepcopy(base)
    params = list(model.parameters()) if method == "full" else add_lora(model)
    tune(model, params, train, tok, lr=1e-4 if method == "full" else 1e-3, device="cuda")
    model.eval()
    results[method] = [int(answer(model, tok, q, device="cuda") == a) for q, a in test]
    low, high = bootstrap(results[method])
    print(f"{method}: accuracy={sum(results[method]) / len(test):.3f} interval=[{low:.3f}, {high:.3f}]")
low, high = paired_bootstrap(results["full"], results["lora"])
only_full, only_lora, p = mcnemar(results["full"], results["lora"])
print(f"difference interval=[{low:.3f}, {high:.3f}] only full right={only_full} only LoRA right={only_lora} p={p:.2f}")
```

```text
full: accuracy=0.837 interval=[0.793, 0.877]
lora: accuracy=0.837 interval=[0.797, 0.877]
difference interval=[-0.040, 0.040] only full right=20 only LoRA right=20 p=1.00
```

الدقة متساوية تمامًا، لكن الطريقتين اختلفتا في عشرات الأمثلة: كل واحدة أصابت أمثلة أخطأتها الأخرى بالعدد نفسه. الفرق الحقيقي قد يكون في أي مكان بين حدي الفترة. لا نستطيع أن نقول إن الطريقتين متساويتان، بل إن هذا الاختبار لا يفرق بينهما.

## أخطاء شائعة

- **رقم بلا فترة ثقة.**
- **مقارنة فترتين بدل المقارنة المزدوجة.** تضيع قوة الاختبار.
- **«لا فرق» من فترة واسعة.** قل «لم نجد فرقًا بهذا الحجم من الأمثلة».
- **تجربة عشرين مقارنة والإعلان عن الدالة منها.** بالصدفة تظهر واحدة دالة من كل عشرين.
- **تشغيل واحد لكل نظام.** تذبذب البذور يدخل في الفرق.

## تمارين

**1.** دقة 90% على 100 مثال. ما الفترة التقريبية؟ وكم مثالًا تحتاج لهامش نقطتين؟

<details>
<summary>الحل</summary>

الخطأ المعياري $\sqrt{0.9 \times 0.1 / 100} = 0.03$، والفترة $0.90 \pm 0.059$. لهامش 0.02: $n = 1.96^2 \times 0.09 / 0.02^2 \approx 864$ مثالًا.

</details>

**2.** نظامان اختلفا في 10 أمثلة: أصاب A في 8 وB في 2. هل الفرق دال؟

<details>
<summary>الحل</summary>

احتمال 2 أو أقل من 10 رميات عملة $56/1024$، والقيمة الثنائية الطرف $0.11$. غير دال عند 0.05، رغم أن A فاز بأربعة أضعاف.

</details>

**3.** لماذا لا تكفي الأمثلة الكثيرة إذا كان عندك تشغيل واحد لكل نظام؟

<details>
<summary>الحل</summary>

لأن الأمثلة تحل تذبذب الاختبار فقط. تذبذب التدريب نفسه، أي البذور، لا يظهر إلا بتكرار التدريب.

</details>

## الخلاصة

- لكل رقم فترة ثقة، والـbootstrap يحسبها لأي مقياس.
- قارن النظامين على الأمثلة نفسها: فترة مزدوجة واختبار ماكنمار.
- «لم نجد فرقًا» ليست «لا فرق».
- الضبط الكامل وLoRA: دقة متساوية واختلاف في عشرات الأمثلة، فلا نحكم بينهما بهذا الاختبار.

## المراجع

1. Efron & Tibshirani (1994)، [An Introduction to the Bootstrap](https://doi.org/10.1201/9780429246593)
2. Dror et al. (2018)، [The Hitchhiker's Guide to Testing Statistical Significance in NLP](https://aclanthology.org/P18-1128/)
3. Dietterich (1998)، [Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms](https://doi.org/10.1162/089976698300017197)
4. Madaan et al. (2024)، [Quantifying Variance in Evaluation Benchmarks](https://arxiv.org/abs/2406.10229)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/18-evaluation/06-statistical-significance.md) · [السابق: النموذج حَكمًا](../18-evaluation/05-llm-as-judge.md) · [التالي: FP32 وFP16 وINT4](../19-optimization/01-number-formats.md)
<!-- /nav -->
