<!-- nav -->
[الفهرس](README.md) · [English](../../en/16-train-from-scratch/06-estimate-memory-and-time.md) · [السابق: صمّم المعمارية](../16-train-from-scratch/05-design-the-architecture.md) · [التالي: اكتب المحول سطرًا سطرًا](../16-train-from-scratch/07-write-the-model.md)
<!-- /nav -->

# احسب الذاكرة والوقت

## ماذا ستتعلم

- تقسيم ذاكرة التدريب إلى أوزان وتدرجات ومحسّن ونشاطات.
- حساب الذاكرة قبل التشغيل، ثم مقارنته بالقياس.
- تقدير زمن التدريب من سرعة مقيسة لا من المواصفات.

## المشكلة

أسوأ لحظة في التدريب أن يتوقف بعد ساعة بخطأ «نفدت الذاكرة»، أو أن تكتشف بعد يوم أن التدريب سيستغرق أسبوعًا. والبطاقة التي نستخدمها في هذا المسار يعمل عليها نموذج آخر في الوقت نفسه، فالمتاح منها نحو 6 جيجابايت من 16. نحتاج إلى أن نعرف قبل التشغيل هل يتسع النموذج، وكم سيستغرق.

## مثال من الحياة

قبل رحلة طويلة تحسب الوقود: المسافة مقسومة على استهلاك السيارة. لكنك لا تأخذ استهلاك الكتيب، بل ما قسته في رحلاتك السابقة مع الزحام والحمولة. وتترك هامشًا. حساب التدريب مثله: نحسب الذاكرة بالصيغة، ونقيس السرعة بتجربة قصيرة، ونضرب، ثم نترك هامشًا.

## الفكرة بالرسم

```mermaid
flowchart TB
    W["أوزان 4 بايت"] --> T["ذاكرة ثابتة 16 بايت لكل معامل"]
    G["تدرجات 4 بايت"] --> T
    A["Adam: عزمان 8 بايت"] --> T
    T --> M["المجموع"]
    X["نشاطات: تكبر مع الدفعة والسياق"] --> M
```

## الشرح

**الذاكرة الثابتة.** كل معامل يحتاج 4 بايت لوزنه بـ`float32`، و4 لتدرجه، و8 لعزمي Adam. المجموع 16 بايت لكل معامل، مهما كانت الدفعة. نموذج 10M يحتاج إذن 160 ميجابايت فقط. هذا الجزء صغير في نماذجنا وكبير جدًا في النماذج الكبيرة: نموذج بسبعة مليارات معامل يحتاج 112 جيجابايت لهذا الجزء وحده.

**النشاطات.** في المرور الأمامي يحفظ PyTorch نواتج الطبقات كي يستخدمها في المرور الخلفي. حجمها يتناسب مع الدفعة $B$ وطول السياق $T$ والعرض $d$ وعدد الطبقات $L$: كل كتلة تحفظ نحو $34BTd$ بايت بـ`bfloat16`، ومصفوفة الخروج تحفظ $BTV$ رقمًا. لاحظ أن الأخيرة كبيرة: الدفعة 32 والسياق 256 والقاموس 8192 تعطي 67 مليون رقم، أي 268 ميجابايت بـ`float32`، وهي أكبر من النموذج كله.

**لا تثق بالصيغة وحدها.** المكتبات تحجز ذاكرة إضافية للعمليات المؤقتة، وتحتفظ بذاكرة محررة لتعيد استخدامها. لهذا نقيس الذروة بـ`torch.cuda.max_memory_allocated` بعد بضع خطوات، ونقارنها بالحساب. إذا اختلفا كثيرًا ففي فهمنا خطأ.

**الزمن.** نشغل 60 خطوة، ونتجاهل أول 10 لأنها تشمل التهيئة، ونقيس متوسط الباقي. من ذلك نحسب الرموز في الثانية، ثم نقسم عدد الرموز المطلوب عليه. والعمليات في الثانية تساوي $6N$ مضروبة في الرموز في الثانية، وبقسمتها على أقصى ما تستطيعه البطاقة نعرف نسبة استخدامها. في النماذج الصغيرة تكون هذه النسبة منخفضة، لأن الوقت يضيع في تشغيل عمليات صغيرة كثيرة لا في الحساب نفسه.

**الهامش.** أضف 20% للتقييم والحفظ، واترك ذاكرة للنظام وللبرامج الأخرى. وعلى بطاقة مشتركة مع نموذج آخر قد تتغير السرعة بين ساعة وأخرى، فقِس مرة ثانية في منتصف التدريب.

## احسبها بيدك

نموذج 10M بدفعة 32 وسياق 256. الثابت: $10^7 \times 16 = 160$ ميجابايت. النشاطات في الكتل: $34 \times 32 \times 256 \times 320 \times 6 = 535$ ميجابايت. الخروج: $32 \times 256 \times 8192 = 67$ مليون رقم، نحفظه مرتين تقريبًا (القيم ثم Softmax) بـ`float32`: نحو 540 ميجابايت. المجموع نحو 1.2 جيجابايت. يتسع بسهولة في 6 جيجابايت.

## جرّبها بالكود

```python
from labs.llm.model import GPT, SIZES

def estimate(config, batch, n):
    fixed = 16 * n
    blocks = 34 * batch * config.context * config.width * config.layers
    output = 2 * 4 * batch * config.context * config.vocab
    return fixed / 1e6, blocks / 1e6, output / 1e6

for name, batch in (("1m", 64), ("10m", 32)):
    config = SIZES[name]
    n = GPT(config).count()
    fixed, blocks, output = estimate(config, batch, n)
    print(f"{name:>3}: fixed={fixed:.0f} MB blocks={blocks:.0f} MB output={output:.0f} MB total={fixed + blocks + output:.0f} MB")

tokens_needed = 115e6
for tokens_per_second in (100e3, 300e3):
    print(f"at {tokens_per_second / 1e3:.0f}k tokens/s: {tokens_needed / tokens_per_second / 60:.0f} minutes")
```

```text
 1m: fixed=16 MB blocks=89 MB output=537 MB total=642 MB
10m: fixed=162 MB blocks=535 MB output=537 MB total=1233 MB
at 100k tokens/s: 19 minutes
at 300k tokens/s: 6 minutes
```

والآن القياس على البطاقة. هذه الكتلة تحتاج إلى بطاقة رسومية، وقيست على RTX 5060 Ti كان يعمل عليها نموذج آخر يستخدم أغلب طاقتها.

<!-- skip: needs a graphics card -->
```python
import time, torch
from labs.llm.model import GPT, SIZES

for name, batch in (("1m", 64), ("10m", 32)):
    config = SIZES[name]
    torch.manual_seed(0)
    model = GPT(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    x = torch.randint(0, config.vocab, (batch, config.context + 1), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for step in range(60):
        if step == 10:
            torch.cuda.synchronize(); start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x[:, :-1], x[:, 1:])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / 50
    rate = batch * config.context / seconds
    print(f"{name:>3}: peak={torch.cuda.max_memory_allocated() / 1e6:.0f} MB step={seconds * 1e3:.0f} ms "
          f"tokens/s={rate / 1e3:.0f}k flops/s={6 * model.count() * rate / 1e12:.1f}T")
```

```text
 1m: peak=1160 MB step=14 ms tokens/s=584k flops/s=3.4T
10m: peak=1687 MB step=28 ms tokens/s=296k flops/s=18.0T
```

القياس أعلى من الحساب بنحو 450 إلى 520 ميجابايت في الحالتين. الفرق شبه ثابت لأن الحالتين فيهما العدد نفسه من الرموز في الدفعة (8192)، فمصفوفة الخروج بالحجم نفسه. السبب أن الخروج يُحفظ بأكثر من نسختين: بـ`bfloat16`، ثم بـ`float32` قبل الخسارة، ثم تدرجه. هذا بالضبط ما يكشفه القياس: صيغتنا قللت عدد النسخ. والسرعة 3.4 ثم 18 تريليون عملية في الثانية، وهي جزء صغير مما تكتبه مواصفات البطاقة. النموذج الأكبر يشغل البطاقة أفضل بخمس مرات، لأن عملياته أكبر.

## أخطاء شائعة

- **حساب الأوزان فقط.** التدرجات والمحسّن تضاعف الذاكرة الثابتة أربع مرات.
- **نسيان مصفوفة الخروج.** مع قاموس كبير تكون أكبر نشاط في النموذج.
- **قياس الزمن من الخطوة الأولى.** تشمل التهيئة وتجميع العمليات، فتعطي رقمًا أبطأ كثيرًا.
- **قياس الزمن دون `synchronize`.** البطاقة تعمل بلا انتظار، فتقيس زمن إرسال الأوامر لا تنفيذها.
- **الحساب من مواصفات البطاقة.** استخدم السرعة المقيسة.

## تمارين

**1.** كم ذاكرة ثابتة يحتاج نموذج بمليار معامل؟ وهل يتسع تدريبه في 16 جيجابايت؟

<details>
<summary>الحل</summary>

16 جيجابايت للثابت وحده، فلا يتسع مع النشاطات. الحلول: محسّن بثمانية بتات، أو تقسيم المحسّن على عدة بطاقات، أو ضبط جزء صغير من النموذج فقط كما في LoRA.

</details>

**2.** ضاعفت الدفعة من 32 إلى 64. ماذا يحدث للذاكرة الثابتة وللنشاطات؟

<details>
<summary>الحل</summary>

الثابتة لا تتغير، والنشاطات تتضاعف.

</details>

**3.** السرعة المقيسة 250 ألف رمز في الثانية. كم يستغرق 200 مليون رمز مع هامش 20%؟

<details>
<summary>الحل</summary>

$2 \times 10^8 / 2.5 \times 10^5 = 800$ ثانية، ومع الهامش 960 ثانية، أي 16 دقيقة.

</details>

## الخلاصة

- الذاكرة الثابتة 16 بايت لكل معامل مع Adam و`float32`.
- النشاطات تكبر مع الدفعة والسياق، ومصفوفة الخروج كبيرة مع القاموس الكبير.
- قِس الذروة والسرعة بتجربة قصيرة، وتجاهل الخطوات الأولى.
- احسب الزمن من الرموز في الثانية، وأضف هامشًا.

## المراجع

1. Korthikanti et al. (2022)، [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)
2. Rajbhandari et al. (2019)، [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
3. PyTorch، [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/16-train-from-scratch/06-estimate-memory-and-time.md) · [السابق: صمّم المعمارية](../16-train-from-scratch/05-design-the-architecture.md) · [التالي: اكتب المحول سطرًا سطرًا](../16-train-from-scratch/07-write-the-model.md)
<!-- /nav -->
