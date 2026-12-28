<!-- nav -->
[الفهرس](README.md) · [English](../../en/18-evaluation/04-build-your-eval.md) · [السابق: المعايير وكيف تخدعك](../18-evaluation/03-benchmarks.md) · [التالي: النموذج حَكمًا](../18-evaluation/05-llm-as-judge.md)
<!-- /nav -->

# ابنِ اختبارك الخاص

## ماذا ستتعلم

- كيف تبني مجموعة تقييم لمهمتك أنت، لا لمقياس منشور.
- توحيد الأجوبة قبل مقارنتها، خصوصًا في العربية.
- تحليل الأخطاء: قراءة الأخطاء وتصنيفها قبل أي تحسين.

## المشكلة

المقاييس المنشورة تقيس قدرات عامة. أما مهمتك فلها شكلها: أسئلة عملائك، ومصطلحات مجالك، ولغتهم. نموذج متفوق في MMLU قد يفشل في أسئلة شركتك. والتقييم الذي تبنيه بنفسك هو الذي يخبرك هل النموذج جاهز. لكن بناءه سهل الخطأ: مقارنة حرفية تعد «العربيه» خطأ، وأمثلة كلها سهلة، ورقم واحد يخفي أين يفشل النموذج.

## مثال من الحياة

مدير مطعم يريد أن يعرف هل الطاهي الجديد جيد. لا يكفي أن يتذوق طبقًا واحدًا. يختار أطباقًا من كل قسم في القائمة، بعضها سهل وبعضها صعب، ويكتب لكل طبق ما المشكلة إن وجدت: ملح زائد، أو طهي ناقص. بعد عشرين طبقًا يعرف أين يحتاج الطاهي إلى تدريب.

## الفكرة بالرسم

```mermaid
flowchart TB
    U["الاستخدام الحقيقي"] --> C["فئات تغطيه"]
    C --> E["أمثلة لكل فئة"]
    E --> N["توحيد الأجوبة"]
    N --> S["دقة لكل فئة"]
    S --> A["اقرأ الأخطاء وصنفها"]
    A -->|"أمثلة جديدة"| E
```

## الشرح

**ابدأ من الاستخدام.** اكتب قائمة بأنواع الأسئلة التي سيواجهها النموذج فعلًا، ثم اجعل لكل نوع أمثلة. في مهمتنا الأنواع: مهمة اللغة ومهمة العد، وكل منهما بسؤال عربي وإنجليزي، فأربع فئات. وفي مهمة حقيقية قد تكون الفئات: أسئلة الفواتير، والشكاوى، والأسئلة خارج النطاق التي يجب أن يرفضها النموذج.

**الحجم.** 300 مثال تعطي هامشًا بنحو أربع نقاط على الدقة الكلية، والهامش لكل فئة أكبر لأن أمثلتها أقل. سنحسب ذلك بدقة في الدرس السادس. القاعدة العملية: عشرات الأمثلة لكل فئة على الأقل، ومئات إذا أردت أن تفرق بين نظامين متقاربين.

**التوحيد.** قبل مقارنة جواب النموذج بالجواب الصحيح نوحدهما: نحذف المسافات الزائدة، ونوحد حالة الأحرف الإنجليزية. وفي العربية: نوحد الهمزات (أ إ آ إلى ا)، والتاء المربوطة والهاء، والياء والألف المقصورة، ونحذف التشكيل والتطويل. كل قاعدة توحيد قرار: «كتب» و«كتب» بتشكيلين مختلفين قد يكونان كلمتين مختلفتين. لا توحد ما يغير المعنى في مهمتك.

**تحليل الأخطاء.** الرقم يقول كم يخطئ النموذج، والأخطاء نفسها تقول لماذا. اقرأ عشرين خطأ على الأقل وصنفها. في مهمة العد عندنا: هل يخطئ بواحد أم بكثير؟ هل يعد أقل أم أكثر؟ هل تصعب عليه الأعداد الكبيرة؟ هذا يوجه الخطوة التالية أكثر من أي رقم إجمالي.

## احسبها بيدك

300 مثال، منها 150 للعد بدقة 70%، و150 للغة بدقة 99%. الدقة الكلية $(105 + 148.5) / 300 = 84.5\%$. رقم جيد يخفي أن ثلث أسئلة العد خاطئة. ولو كان الاستخدام الحقيقي 90% عدًا، فالدقة المتوقعة $0.9 \times 70 + 0.1 \times 99 = 72.9\%$. وزن الفئات في الرقم الكلي يجب أن يطابق الاستخدام.

## جرّبها بالكود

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

errors = [(5, 4), (3, 3), (6, 5), (2, 3), (6, 4), (4, 4), (5, 6), (6, 5)]   # (الصحيح، جواب النموذج)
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

التوحيد أنقذ أربعة أجوبة صحيحة كانت المقارنة الحرفية ستعدها خطأ، ولم يخلط بين «Arabic» و«English». والآن تحليل أخطاء النموذج المضبوط الحقيقي على 300 مثال:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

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

هذه الأرقام تحدد الخطوة التالية: كل أخطاء العد أعداد حقيقية، فالنموذج فهم شكل الجواب. وأغلبها بفارق واحد، والزيادة بواحد ضعف النقص بواحد تقريبًا. ونسبة الخطأ تكبر من العدد 2 إلى 5، ثم تهبط عند 6. السبب أن 6 أكبر عدد في التدريب: الزيادة بواحد تعطي 7، جوابًا لم يره النموذج قط، فلا يقوله. فالنموذج يميل إلى العد زيادة، والحد الأعلى في البيانات يحميه عند 6 فقط. لو أردنا تحسين العد، فالأمثلة الإضافية يجب أن تشمل أعدادًا أكبر من 6 وجملًا أطول.

## أخطاء شائعة

- **مقارنة حرفية في العربية.** الهمزات والتاء المربوطة تجعل أجوبة صحيحة خاطئة.
- **توحيد يغير المعنى.** وحد فقط ما لا يهم في مهمتك.
- **رقم إجمالي بلا فئات.** يخفي الفئة الفاشلة.
- **أمثلة سهلة فقط.** الدقة عالية والنموذج غير جاهز.
- **تحسين قبل قراءة الأخطاء.** تصلح ما لا يحتاج إلى إصلاح.

## تمارين

**1.** نموذج يجيب «الأنجليزية» والصحيح «الإنجليزية». هل يجب أن يُعد صحيحًا؟

<details>
<summary>الحل</summary>

في مهمتنا نعم، فالمطلوب معرفة اللغة لا الإملاء، والتوحيد يجعلهما متطابقين. وفي مهمة تدقيق إملائي لا.

</details>

**2.** صمم فئات تقييم لمساعد يجيب عن أسئلة مواعيد عيادة.

<details>
<summary>الحل</summary>

حجز موعد، وإلغاء، وتغيير، وأسئلة عن ساعات العمل، وأسئلة طبية يجب أن يحيلها إلى طبيب، وأسئلة خارج الموضوع، كل منها بالعربية والإنجليزية.

</details>

**3.** لماذا نقرأ الأخطاء بأنفسنا بدل الاكتفاء بالإحصاء؟

<details>
<summary>الحل</summary>

لأن القراءة تكشف أنماطًا لم نتوقعها فلم نكتب لها عدادًا، مثل جواب بلغة خاطئة أو جملة فيها أرقام تربك العد.

</details>

## الخلاصة

- ابن التقييم من فئات الاستخدام الحقيقي، بأمثلة كافية لكل فئة.
- وحد الأجوبة قبل المقارنة، ولا توحد ما يغير المعنى.
- اقرأ الأخطاء وصنفها قبل أي تحسين.
- أخطاء العد عندنا أغلبها زيادة بواحد، وتقل عند 6 لأنه أكبر عدد رآه النموذج.

## المراجع

1. Ribeiro et al. (2020)، [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://arxiv.org/abs/2005.04118)
2. Rajpurkar et al. (2016)، [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250)
3. Hamel Husain، [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/18-evaluation/04-build-your-eval.md) · [السابق: المعايير وكيف تخدعك](../18-evaluation/03-benchmarks.md) · [التالي: النموذج حَكمًا](../18-evaluation/05-llm-as-judge.md)
<!-- /nav -->
