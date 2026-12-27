<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/06-gpu-and-mixed-precision.md) · [السابق: Dataset وDataLoader](../07-pytorch/05-datasets-and-loaders.md) · [التالي: حفظ النماذج وإعادة النتائج](../07-pytorch/07-saving-and-reproducibility.md)
<!-- /nav -->

# بطاقة الرسوميات والدقة المختلطة

## ماذا ستتعلم

- متى تسرّع البطاقة الرسومية عملك ومتى لا تسرّعه.
- قياس الزمن والذاكرة على البطاقة قياسًا صحيحًا.
- الدقة المختلطة: `bfloat16` و`float16` والفرق بينهما.

## المشكلة

اشتريت بطاقة قوية ونقلت نموذجك إليها، فأصبح أبطأ! أو ظهرت لك `CUDA out of memory` في الدقيقة الأولى. أو قست الزمن فوجدت أن الضرب الضخم يستغرق صفرًا تقريبًا. البطاقة أداة لها طباعها، وفهم ثلاثة أشياء عنها يحل معظم المشكلات: النقل، والعمل غير المتزامن، والذاكرة.

## مثال من الحياة

المعالج أستاذ بارع يحل أي مسألة بسرعة، مسألة بعد أخرى. والبطاقة ملعب فيه عشرة آلاف طالب، يعرف كل منهم الجمع والضرب فقط. إذا كان لديك مليون عملية ضرب فالملعب يفوز بفارق هائل. أما لخمس مسائل فستضيع وقتك في المشي إلى الملعب وتوزيع الأوراق وجمعها. والورق المطبوع يجب أن يتسع له الملعب: هذه هي الذاكرة.

## الفكرة بالرسم

```mermaid
flowchart LR
    C["المعالج"] -->|"نقل البيانات: بطيء"| M["ذاكرة البطاقة"]
    M --> G["آلاف الوحدات بالتوازي"]
    G --> M
    C -.->|"يضع الأوامر في طابور ولا ينتظر"| G
```

## الشرح

**النقل.** بين ذاكرة الجهاز وذاكرة البطاقة طريق أبطأ بكثير من ذاكرة البطاقة نفسها. انقل النموذج مرة واحدة، والدفعة مرة في كل خطوة، ولا تتنقل ذهابًا وإيابًا داخل الحلقة.

**العمل غير المتزامن.** عندما تكتب `a @ b` على البطاقة يضع المعالج الأمر في طابور ويكمل فورًا. لذلك القياس بـ`time` وحده خاطئ: يقيس زمن وضع الأمر لا تنفيذه. استدع `torch.cuda.synchronize()` قبل قراءة الساعة وبعدها.

**الذاكرة في أثناء التدريب** تتوزع على أربعة أشياء: الأوزان، والتدرجات (بحجم الأوزان)، وحالة Adam (ضعف الأوزان)، والقيم الوسيطة التي تكبر مع حجم الدفعة. إذا امتلأت الذاكرة فجرب بالترتيب: دفعة أصغر مع تجميع التدرجات، ثم الدقة المختلطة، ثم **Gradient checkpointing** الذي يعيد حساب القيم الوسيطة بدل حفظها.

**الدقة المختلطة.** معظم حسابات الشبكات لا تحتاج إلى 32 بتًا. النوعان من 16 بتًا يوزعان البتات توزيعًا مختلفًا:

| | أكبر قيمة | الأرقام المهمة | ملاحظة |
|---|---|---|---|
| `float32` | $3.4 \times 10^{38}$ | نحو 7 | المرجع |
| `bfloat16` | $3.4 \times 10^{38}$ | 2 إلى 3 | المدى نفسه وتفاصيل أقل، والأسهل |
| `float16` | 65504 | 3 إلى 4 | يحتاج إلى GradScaler كي لا تضيع التدرجات الصغيرة |

تختار `torch.autocast` النوع المناسب لكل عملية: ضرب المصفوفات بـ16 بتًا، والعمليات الحساسة مثل Softmax بـ32. وتبقى الأوزان بـ`float32`. إذا دعمت بطاقتك `bfloat16` فاستخدمه، فلا يحتاج إلى GradScaler عادة.

## احسبها بيدك

نموذج فيه 100 مليون معامل، مع Adam و`float32`: الأوزان 0.4 جيجابايت، والتدرجات 0.4، وحالة Adam 0.8. المجموع 1.6 جيجابايت **قبل** أي قيمة وسيطة. وهذا الجزء لا يتغير مع حجم الدفعة.

## جرّبها بالكود

نبدأ بما يعمل على أي جهاز: حدود كل نوع.

```python
import torch

for name, dtype in [("float32", torch.float32), ("bfloat16", torch.bfloat16), ("float16", torch.float16)]:
    print(f"{name:8} largest={torch.finfo(dtype).max:.3g}  1 + 0.001 = {(torch.tensor(1.0, dtype=dtype) + 0.001).item():.6f}")
print("70000 in float16:", torch.tensor(70000.0).half().item(), "  1e-8 in float16:", torch.tensor(1e-8).half().item())
```

```text
float32  largest=3.4e+38  1 + 0.001 = 1.001000
bfloat16 largest=3.39e+38  1 + 0.001 = 1.000000
float16  largest=6.55e+04  1 + 0.001 = 1.000977
70000 in float16: inf   1e-8 in float16: 0.0
```

تحتاج الكتلتان التاليتان إلى بطاقة رسومية. المخرجات من بطاقة RTX 5060 Ti كان يعمل عليها نموذج آخر في الوقت نفسه، وتختلف أرقام السرعة من تشغيل إلى آخر، فخذ منها الاتجاه لا القيمة.

<!-- skip: needs a graphics card -->
```python
import time

def seconds(work, on_card, repeat=50):
    times = []
    for _ in range(repeat):
        if on_card: torch.cuda.synchronize()
        start = time.perf_counter()
        work()
        if on_card: torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return sorted(times)[repeat // 2]                 # الوسيط

for n in (16, 2048):
    a = torch.randn(n, n)
    b = a.to("cuda")
    cpu, card = seconds(lambda: a @ a, False), seconds(lambda: b @ b, True)
    print(f"{n:4}x{n:<4} faster on the {'card' if card < cpu else 'processor'} by {max(cpu, card) / min(cpu, card):.0f}x")
```

```text
16x16   faster on the processor by 9x
2048x2048 faster on the card by 5x
```

المصفوفة الصغيرة أسرع على المعالج، والكبيرة أسرع بكثير على البطاقة. والآن الذاكرة والدقة المختلطة في خطوات تدريب حقيقية:

<!-- skip: needs a graphics card -->
```python
from torch import nn

def training(use_bf16, steps=5, batch=8192):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 10)).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.randn(batch, 512, device="cuda"), torch.randint(0, 10, (batch,), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for _ in range(steps):
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    return sum(p.numel() for p in model.parameters()), loss.item(), torch.cuda.max_memory_allocated() / 1e6

for use_bf16 in (False, True):
    count, loss, peak = training(use_bf16)
    print(f"bfloat16={use_bf16!s:5} loss={loss:.3f} peak memory={peak:.0f} MB")
print(f"weights + gradients + Adam = {count * 4 * 4 / 1e6:.0f} MB")
```

```text
bfloat16=False loss=1.994 peak memory=451 MB
bfloat16=True  loss=1.994 peak memory=303 MB
weights + gradients + Adam = 84 MB
```

وصلت الخسارة إلى المستوى نفسه مع ذاكرة وسيطة أقل. والجزء الثابت (الأوزان والتدرجات وAdam) لم يتغير، لذلك يكون التوفير أكبر كلما كبرت الدفعة.

## أخطاء شائعة

- **قياس الزمن دون `synchronize`.**
- **الاحتفاظ بالخسارة في قائمة دون `.item()`** فتمتلئ الذاكرة ببطء.
- **استخدام `float16` دون GradScaler.** تصبح التدرجات الصغيرة أصفارًا.
- **الاعتماد على `empty_cache()` لحل امتلاء الذاكرة.** تعيد الذاكرة غير المستخدمة إلى النظام، ولا تقلل حاجة نموذجك.

## تمارين

**1.** كم ذاكرة ثابتة يحتاج تدريب نموذج فيه 1.5 مليار معامل بـAdam و`float32`؟ وهل يتسع في 16 جيجابايت؟

<details>
<summary>الحل</summary>

$1.5 \times 16 = 24$ جيجابايت. لا يتسع. نحتاج إلى طرق مثل LoRA أو تخزين أقل دقة أو عدة بطاقات.

</details>

**2.** تتسع ذاكرتك لدفعة 16 وتريد أثر دفعة 128. ماذا تفعل؟

<details>
<summary>الحل</summary>

اجمع التدرجات على 8 دفعات مع قسمة الخسارة على 8، ثم حدّث مرة واحدة.

</details>

**3.** استخدام البطاقة 30% فقط في أثناء التدريب. ما أول ما تفحصه؟

<details>
<summary>الحل</summary>

خط البيانات: قس DataLoader وحده. ثم حجم الدفعة، ثم وجود `.item()` أو نقل متكرر داخل الحلقة.

</details>

## الخلاصة

- البطاقة قوية في الأعمال الكبيرة المتوازية فقط.
- استخدم `synchronize` قبل أي قياس للزمن.
- الجزء الثابت من ذاكرة التدريب مع Adam نحو 16 بايتًا لكل معامل.
- ابدأ بـ`bfloat16` إذا دعمته بطاقتك.

## المراجع

1. PyTorch، [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
2. PyTorch، [Automatic Mixed Precision package](https://docs.pytorch.org/docs/stable/amp.html)
3. Micikevicius et al. (2017)، [Mixed Precision Training](https://arxiv.org/abs/1710.03740)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/06-gpu-and-mixed-precision.md) · [السابق: Dataset وDataLoader](../07-pytorch/05-datasets-and-loaders.md) · [التالي: حفظ النماذج وإعادة النتائج](../07-pytorch/07-saving-and-reproducibility.md)
<!-- /nav -->
