<!-- nav -->
[الفهرس](README.md) · [English](../../en/26-research/04-reproducibility.md) · [السابق: تصميم التجربة وAblation](../26-research/03-experiment-design.md) · [التالي: كيف تبتكر معمارية؟](../26-research/05-new-architectures.md)
<!-- /nav -->

# إعادة النتائج

## ماذا ستتعلم

- مصادر العشوائية في تجربة تعلم آلي، وكيف تثبتها كلها.
- لماذا لا يكفي تثبيت البذرة: ترتيب الجمع العشري يغير النتائج بين الأجهزة.
- ما الذي تنشره كي يعيد غيرك نتيجتك: الكود، والبيئة، والبيانات، والبذور، والمخرجات.

## المشكلة

نشرت ورقة بنتيجة 94.3%. باحث آخر شغّل كودك فحصل على 92.1%. هل غششت؟ هل أخطأ هو؟ ربما لا هذا ولا ذاك: بذرة مختلفة، أو إصدار مختلف من مكتبة، أو بطاقة رسوميات مختلفة، أو ترتيب مختلف للبيانات. «أزمة إعادة النتائج» حقيقية في العلم كله، وفي التعلم الآلي خصوصًا. وفي هذا المرجع نفسه، اكتشفنا أن درسًا يطبع «−0.00» على لينكس و«0.00» على ويندوز.

## مثال من الحياة

وصفة خبز من جدتك: «قليل من الطحين، وفرن ساخن». تحاول إعادتها فتفشل. الوصفة القابلة للإعادة تقول: «250 غرامًا من طحين نوع كذا، و180 درجة لمدة 35 دقيقة في فرن بمروحة». وحتى مع هذا، فرنك يختلف قليلًا عن فرنها، فتكتب الوصفة أيضًا ما يجب أن تراه: «حتى يصير ذهبيًا ويخرج العود نظيفًا». الوصفة الجيدة تذكر المقادير، وتقبل فرقًا صغيرًا، وتحدد ما يُعد نجاحًا.

## الفكرة بالرسم

```mermaid
flowchart TB
    R["نتيجة قابلة للإعادة"] --> C["الكود: إصدار محدد (commit)"]
    R --> E["البيئة: إصدارات المكتبات"]
    R --> D["البيانات: البصمة"]
    R --> S["البذور: كل مصدر عشوائية"]
    R --> T["التسامح: كم فرقًا مقبولًا؟"]
```

## الشرح

**مصادر العشوائية.** تهيئة الأوزان، وترتيب خلط البيانات، وDropout، وتقسيم البيانات، وتكثيرها. ولكل مكتبة مولدها: `random` في بايثون، و`numpy`، و`torch`. ثبّت كلها ببذرة مسجلة. وبعدها، نفس الكود بنفس البذرة على نفس الجهاز يعطي غالبًا النتيجة نفسها بتًا ببت. لكن على جهاز آخر أو بطاقة أخرى، قد لا يحدث ذلك.

**الجمع العشري ليس تجميعيًا.** في الحاسوب، $(a + b) + c$ لا تساوي دائمًا $a + (b + c)$، لأن كل عملية تقرّب الناتج. والمكتبات تجمع بترتيبات مختلفة حسب المعالج وعدد الخيوط وتعليمات SIMD المتاحة. الفرق صغير جدًا، في الخانة السابعة لأرقام float32، لكنه يتضخم: في التدريب الطويل يتراكم، وحول عتبة قرار (إشارة تدرج قريب من الصفر، أو قيمة قرب حد التقريب) يقلب النتيجة. لذلك في هذا المرجع، كل قيمة تتغير بين الأجهزة تُطبع حكمًا («أكبر من 0.9: True») لا رقمًا.

**ما تنشره.** الكود بإصدار محدد، وملف بإصدارات المكتبات مثبتة (`requirements.txt` بأرقام دقيقة)، والبيانات أو طريقة الحصول عليها مع بصمتها، والبذور، وأوامر التشغيل كما هي، والمخرجات الخام لا الملخص فقط. وأفضل من كل ذلك: نتيجة مع تشتتها على عدة بذور (الدرس 03)، كي يعرف من يعيدها هل فرقه داخل المتوقع. ونظام CI الذي يعيد تشغيل كل كود في هذا المرجع على لينكس وويندوز مثال عملي: كل اختلاف بين الأجهزة يُكتشف تلقائيًا.

## احسبها بيدك

في float32 نحو 7 أرقام معنوية. $10^8 + 1 - 10^8$: إذا جمعنا أولًا $10^8 + 1$، يُقرّب الناتج إلى $10^8$ (لا يتسع الرقم للـ1)، ثم نطرح فنحصل على 0. وإذا رتبنا $10^8 - 10^8 + 1$، نحصل على 1. المعادلة نفسها، وترتيبان، ونتيجتان. ومع ملايين الأرقام، يعطي كل ترتيب فرقًا صغيرًا مختلفًا.

## جرّبها بالكود

```python
import hashlib
import json
import platform
import random
import numpy as np
import torch

big, one = np.float32(1e8), np.float32(1)
print(f"by hand: (1e8 + 1) - 1e8 = {(big + one) - big}, (1e8 - 1e8) + 1 = {(big - big) + one}")

values = np.random.default_rng(0).normal(0, 1, 1_000_000).astype(np.float32)
forward = np.float32(0)
for chunk in values.reshape(1000, 1000):
    forward += chunk.sum(dtype=np.float32)                            # ترتيب: كتل بالتسلسل
pairwise = values.sum(dtype=np.float32)                               # ترتيب آخر: جمع زوجي داخل numpy
exact = values.astype(np.float64).sum()
print("same numbers, different order, identical float32 sums:", forward == pairwise)
print("both within 1e-3 of the float64 sum:", abs(forward - exact) < 1e-3 and abs(pairwise - exact) < 1e-3)

def set_seed(seed):
    """ثبّت كل مولد عشوائية مستعمل"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def train(seed):
    set_seed(seed)
    torch.set_num_threads(1)
    x = torch.randn(256, 10)
    y = (x[:, 0] - x[:, 1] > 0).long()
    model = torch.nn.Sequential(torch.nn.Linear(10, 16), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(16, 2))
    optimiser = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(50):
        order = torch.randperm(256)                                   # خلط البيانات: مصدر عشوائية آخر
        for batch in order.split(32):
            optimiser.zero_grad()
            torch.nn.functional.cross_entropy(model(x[batch]), y[batch]).backward()
            optimiser.step()
    return torch.cat([p.flatten() for p in model.parameters()])

first, again, other = train(0), train(0), train(1)
print("same seed, same machine: bit-identical weights:", torch.equal(first, again))
print("different seed: weights differ:", not torch.equal(first, other))

record = {"seed": 0, "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
          "weights_sha256": hashlib.sha256(first.detach().numpy().tobytes()).hexdigest()[:12]}
print("record to publish with the result:", sorted(record))
```

```text
by hand: (1e8 + 1) - 1e8 = 0.0, (1e8 - 1e8) + 1 = 1.0
same numbers, different order, identical float32 sums: False
both within 1e-3 of the float64 sum: True
same seed, same machine: bit-identical weights: True
different seed: weights differ: True
record to publish with the result: ['numpy', 'python', 'seed', 'torch', 'weights_sha256']
```

الحساب اليدوي ظهر كما هو: الترتيب نفسه يقرر هل يضيع الواحد. ومع مليون رقم، الترتيبان أعطيا مجموعين مختلفين في float32، وكلاهما قريب من المجموع الدقيق: لا أحد منهما «خاطئ»، لكنهما ليسا متطابقين. وتثبيت كل البذور جعل تدريبين على الجهاز نفسه متطابقين بتًا ببت، رغم Dropout وخلط البيانات. والبذرة المختلفة أعطت أوزانًا مختلفة. ثم سجلنا ما يُنشر مع النتيجة: البذرة، وإصدارات البيئة، وبصمة الأوزان، فيعرف من يعيد التجربة هل حصل على النموذج نفسه بالضبط. ولم نطبع الإصدارات ولا البصمة نفسها هنا، لأنها تختلف بين الأجهزة، وهذا بالضبط الدرس.

## أخطاء شائعة

- **تثبيت بذرة واحدة ونسيان الأخرى.** `torch` ثابت و`numpy` لا.
- **توقع تطابق بتي بين الأجهزة.** الجمع العشري يختلف؛ حدد تسامحًا.
- **مكتبات بلا أرقام إصدارات.** إصدار جديد يغير النتائج بصمت.
- **نشر الملخص فقط.** المخرجات الخام تكشف ما يخفيه المتوسط.
- **رقم واحد من بذرة واحدة.** انشر التشتت.

## تمارين

**1.** في float32، هل $(10^8 + 1) + 1 = 10^8 + (1 + 1)$؟

<details>
<summary>الحل</summary>

لا غالبًا: الأولى تضيع كل 1 بالتقريب فتعطي $10^8$، والثانية تضيف 2 مرة واحدة فقد تُقرّب إلى $10^8 + 8$ أو $10^8$ حسب المسافة بين الأرقام الممثلة.

</details>

**2.** باحث أعاد تجربتك فحصل على 93.8% بدل 94.3%، وتشتتك عبر 5 بذور 0.4. هل أعاد النتيجة؟

<details>
<summary>الحل</summary>

نعم تقريبًا: الفرق 0.5 قريب من انحراف واحد، داخل المتوقع من العشوائية.

</details>

**3.** اذكر ثلاثة أشياء تضعها في ملف README لتجربة.

<details>
<summary>الحل</summary>

مثلًا: أمر التشغيل بالضبط، وملف الإصدارات المثبتة، وطريقة الحصول على البيانات مع بصمتها؛ وأيضًا البذور والزمن المتوقع والجهاز.

</details>

## الخلاصة

- ثبّت كل مصادر العشوائية، وسجل البذرة.
- الجمع العشري يختلف بترتيبه؛ قسنا: مجموعان مختلفان لنفس المليون رقم.
- التطابق البتي ممكن على الجهاز نفسه فقط؛ بين الأجهزة حدد تسامحًا.
- انشر الكود، والإصدارات، والبيانات، والبذور، والتشتت.

## المراجع

1. Goldberg (1991)، [What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://doi.org/10.1145/103162.103163)
2. PyTorch، [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
3. Gundersen & Kjensmo (2018)، [State of the Art: Reproducibility in Artificial Intelligence](https://doi.org/10.1609/aaai.v32i1.11503)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/26-research/04-reproducibility.md) · [السابق: تصميم التجربة وAblation](../26-research/03-experiment-design.md) · [التالي: كيف تبتكر معمارية؟](../26-research/05-new-architectures.md)
<!-- /nav -->
