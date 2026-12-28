<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/04-planning.md) · [السابق: حلقة الوكيل من الصفر](../22-agents/03-agent-loop.md) · [التالي: MCP](../22-agents/05-mcp.md)
<!-- /nav -->

# التخطيط والتصحيح

## ماذا ستتعلم

- التخطيط المسبق: تقسيم المهمة إلى خطوات مرتبة حسب ما يعتمد عليه كل منها.
- التصحيح الذاتي: فحص النتيجة بطريقة مستقلة، وإعادة المحاولة عند الخطأ.
- قياس كم يرفع الفحص نسبة النجاح، وكم يكلف من استدعاءات.

## المشكلة

الوكيل في الدرس السابق يقرر خطوة واحدة في كل مرة. هذا يكفي لمهمة قصيرة، لكنه يتوه في مهمة طويلة: ينسى خطوة، أو ينفذ خطوة قبل أن تجهز مدخلاتها. والأخطر: الأدوات والنماذج تخطئ أحيانًا بصمت. أداة تعطي رقمًا خاطئًا لا ترفع خطأ؛ تعطي رقمًا فقط. وإذا بنى الوكيل عليه عشر خطوات، فكلها خاطئة. كيف يخطط الوكيل للمهمة كلها، وكيف يكتشف أخطاءه قبل أن تتراكم؟

## مثال من الحياة

بناء بيت: لا يبدأ أحد بالسقف. هناك ترتيب يفرضه الاعتماد: الأساس قبل الجدران، والجدران قبل السقف، والكهرباء قبل الدهان. والمهندس يفحص كل مرحلة قبل التالية: هل الأساس مستوٍ؟ اكتشاف ميل في الأساس قبل بناء الجدران رخيص، وبعد بناء ثلاثة طوابق كارثة.

## الفكرة بالرسم

```mermaid
flowchart TB
    P["خطة: خطوات + اعتماديات"] --> O["ترتيب طوبولوجي"]
    O --> X["نفذ الخطوة"]
    X --> V{"افحص بطريقة مستقلة"}
    V -->|"صحيحة"| N["الخطوة التالية"]
    V -->|"خاطئة"| X
```

## الشرح

**الخطة كرسم اعتماديات.** نطلب من النموذج أولًا خطة: قائمة خطوات، ولكل خطوة ما تحتاجه من خطوات قبلها. هذه بنية «رسم موجه بلا دورات». الترتيب الطوبولوجي يعطي ترتيب تنفيذ يحترم كل الاعتماديات. وإذا وُجدت دورة («أ تحتاج ب، وب تحتاج أ»)، فالخطة مستحيلة، ونكتشف ذلك قبل تنفيذ أي شيء. فحص الخطة رخيص؛ تنفيذ خطة مستحيلة مكلف.

**خطط ثم نفذ، أم قرر خطوة بخطوة؟** التخطيط المسبق يعطي صورة كاملة، ويسهل فحصها وعرضها على إنسان قبل البدء. لكن العالم قد يفاجئ الخطة، فتحتاج تعديلًا. والتقرير خطوة بخطوة (ReAct) مرن، لكنه قصير النظر. الأنظمة العملية تجمعهما: خطة أولية، ثم تنفيذ يراقب النتائج ويعيد التخطيط عند المفاجآت.

**الفحص المستقل.** أن يسأل النموذج نفسه «هل أنت متأكد؟» يفيد قليلًا، لأن الخطأ نفسه قد يتكرر. الفحص القوي يستعمل طريقة مختلفة عن طريقة الحل: ناتج ضرب نتحقق منه بالقسمة، وكود نتحقق منه بتشغيل الاختبارات، وجواب من وثيقة نتحقق منه بالبحث عنه فيها. الفحص أسهل غالبًا من الحل نفسه، وهذا ما يجعله مفيدًا.

**إعادة المحاولة بحد.** عند فشل الفحص، نعيد الخطوة. ومع خطأ عشوائي باحتمال $p$، احتمال فشل $n$ محاولات متتالية $p^n$: ينخفض بسرعة. لكن كل محاولة تكلف استدعاءً، والخطأ المنهجي (نفس الخطأ كل مرة) لا تصلحه الإعادة. لذلك نضع حدًا، وعند تجاوزه نتوقف ونطلب مساعدة بدل أن نكمل ببيانات خاطئة.

## احسبها بيدك

أداة تخطئ في 20% من المرات. بلا فحص: النجاح 80%. مع فحص يكتشف كل خطأ، وثلاث محاولات: الفشل $0.2^3 = 0.008$، فالنجاح 99.2%. ومتوسط الاستدعاءات: محاولة أولى دائمًا، وثانية بنسبة 0.2، وثالثة بنسبة 0.04: $1 + 0.2 + 0.04 = 1.24$ استدعاء، أي زيادة 24% في التكلفة مقابل خفض الأخطاء من 20% إلى أقل من 1%.

## جرّبها بالكود

```python
from graphlib import CycleError, TopologicalSorter
import numpy as np
from labs.toolkit import Tools

plan = {                                                             # كل خطوة: ما تحتاجه قبلها
    "download data": [],
    "clean data": ["download data"],
    "split data": ["clean data"],
    "train model": ["split data"],
    "evaluate model": ["train model", "split data"],
    "write report": ["evaluate model"],
}
print("execution order:", list(TopologicalSorter(plan).static_order()))
try:
    list(TopologicalSorter({**plan, "clean data": ["write report"]}).static_order())
except CycleError as error:
    print("impossible plan detected before running anything:", error.args[1])

rng = np.random.default_rng(0)
tools = Tools()

@tools.register
def multiply(a: int, b: int) -> int:
    """Multiply two integers (an unreliable tool that is wrong 20% of the time)."""
    return a * b + (int(rng.integers(1, 9)) if rng.random() < 0.2 else 0)   # خطأ صامت: رقم خاطئ بلا استثناء

def check(a, b, product):
    return product % b == 0 and product // b == a                   # فحص مستقل: القسمة لا الضرب

def solve(a, b, attempts):
    for calls in range(1, attempts + 1):
        product = tools.call({"tool": "multiply", "args": {"a": a, "b": b}})["result"]
        if attempts == 1 or check(a, b, product):
            return product, calls
    return None, attempts                                            # بعد الحد: توقف واطلب مساعدة

for attempts in (1, 2, 3):
    correct = stopped = calls = 0
    for _ in range(2000):
        a, b = (int(x) for x in rng.integers(100, 1000, 2))
        product, used = solve(a, b, attempts)
        calls += used
        correct += product == a * b
        stopped += product is None
    label = "no check" if attempts == 1 else f"check + up to {attempts} tries"
    print(f"{label:22} correct {correct / 2000:.1%}, wrong answers {(2000 - correct - stopped) / 2000:.1%}, "
          f"stopped and asked {stopped / 2000:.1%}, calls per task {calls / 2000:.2f}")
```

```text
execution order: ['download data', 'clean data', 'split data', 'train model', 'evaluate model', 'write report']
impossible plan detected before running anything: ['clean data', 'split data', 'train model', 'evaluate model', 'write report', 'clean data']
no check               correct 78.0%, wrong answers 21.9%, stopped and asked 0.0%, calls per task 1.00
check + up to 2 tries  correct 96.4%, wrong answers 0.0%, stopped and asked 3.6%, calls per task 1.20
check + up to 3 tries  correct 99.2%, wrong answers 0.0%, stopped and asked 0.8%, calls per task 1.24
```

الترتيب الطوبولوجي أعطى ترتيبًا يحترم كل الاعتماديات، واكتشف الخطة المستحيلة (دورة بين التنظيف والتقرير) قبل تنفيذ أي خطوة. وفي التصحيح الذاتي، الأرقام تطابق الحساب اليدوي تقريبًا: بلا فحص، نحو خمس الأجوبة خاطئة، والوكيل لا يعرف. ومع الفحص وثلاث محاولات، صارت الأجوبة الخاطئة صفرًا: كل خطأ إما صُحح، وإما أوقف الوكيل وطلب المساعدة. والثمن نحو ربع استدعاء إضافي لكل مهمة. لاحظ أن «طلب المساعدة» ليس فشلًا: هو الوكيل يعرف حدوده.

## أخطاء شائعة

- **تنفيذ خطة دون فحص اعتمادياتها.** خطوة تعمل على مدخلات لم تجهز.
- **فحص بالطريقة نفسها التي أنتجت الخطأ.** يكرر الخطأ ويوافق عليه.
- **إعادة بلا حد.** الخطأ المنهجي لا يصلحه التكرار.
- **الإكمال بعد فشل الفحص.** الخطأ يتراكم في كل خطوة لاحقة.
- **خطة جامدة.** حين يفاجئ العالم الخطة، أعد التخطيط.

## تمارين

**1.** أداة تخطئ في 10% من المرات، ومع فحص كامل ومحاولتين. ما احتمال النجاح؟

<details>
<summary>الحل</summary>

$1 - 0.1^2 = 0.99$.

</details>

**2.** رتب: «انشر الموقع» تحتاج «ابنِ الموقع»، و«ابنِ الموقع» تحتاج «اكتب المحتوى» و«صمم القالب».

<details>
<summary>الحل</summary>

اكتب المحتوى وصمم القالب (بأي ترتيب)، ثم ابنِ الموقع، ثم انشره.

</details>

**3.** اقترح فحصًا مستقلًا لوكيل يترجم نصًا.

<details>
<summary>الحل</summary>

مثلًا: ترجمة عكسية إلى اللغة الأصلية ومقارنة المعنى، أو التأكد من أن الأرقام والأسماء نفسها موجودة في الترجمة.

</details>

## الخلاصة

- الخطة رسم اعتماديات؛ الترتيب الطوبولوجي ينفذه، ويكشف الدورات مبكرًا.
- الفحص المستقل يستعمل طريقة مختلفة عن الحل.
- قسنا: الفحص مع ثلاث محاولات أزال الأجوبة الخاطئة بنحو ربع استدعاء إضافي.
- عند تجاوز الحد، توقف واطلب المساعدة.

## المراجع

1. Wang et al. (2023)، [Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models](https://arxiv.org/abs/2305.04091)
2. Madaan et al. (2023)، [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651)
3. Huang et al. (2023)، [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/04-planning.md) · [السابق: حلقة الوكيل من الصفر](../22-agents/03-agent-loop.md) · [التالي: MCP](../22-agents/05-mcp.md)
<!-- /nav -->
