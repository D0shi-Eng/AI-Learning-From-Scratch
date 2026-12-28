<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/02-quantization.md) · [السابق: FP32 وFP16 وINT4](../19-optimization/01-number-formats.md) · [التالي: GPTQ وAWQ](../19-optimization/03-gptq-and-awq.md)
<!-- /nav -->

# التكميم من الصفر

## ماذا ستتعلم

- التكميم إلى أعداد صحيحة: مقياس، ثم تقريب، ثم قص.
- لماذا يفسد وزن كبير واحد تكميم مصفوفة كاملة، وكيف تحل المجموعات ذلك.
- أثر 8 و4 و3 بتات على خسارة نموذجنا.

## المشكلة

رأينا أن ستة عشر بتًا مجانية. ماذا عن ثمانية أو أربعة؟ تحت ثمانية بتات لا تكفي الأرقام العشرية، فنستخدم أعدادًا صحيحة: بأربعة بتات 16 قيمة فقط من $-8$ إلى $7$. نحتاج إلى طريقة تحول آلاف الأوزان المختلفة إلى هذه القيم الست عشرة مع أقل خطأ، ثم نقيس كم يكلف ذلك النموذج.

## مثال من الحياة

مسطرة عليها 16 علامة فقط. إذا كانت أطول قطعة تقيسها مترًا، فالعلامات كل 6 سنتيمترات تقريبًا. لكن إذا كان بين القطع قطعة واحدة طولها عشرة أمتار، فستمد المسطرة لتشملها، وتصبح العلامات كل 60 سنتيمترًا، فتصير كل القطع الصغيرة صفرًا. الحل: مسطرة لكل مجموعة صغيرة من القطع.

## الفكرة بالرسم

```mermaid
flowchart TB
    W["أوزان المجموعة"] --> M["أكبر قيمة مطلقة"]
    M --> S["المقياس = الأكبر ÷ 7"]
    S --> R["قرّب w ÷ المقياس"]
    R --> C["عدد صحيح من -8 إلى 7"]
    C -->|"عند الاستخدام × المقياس"| D["وزن تقريبي"]
```

## الشرح

**التكميم المتماثل.** لكل مجموعة من الأوزان نجد أكبر قيمة مطلقة، ونقسمها على أكبر عدد صحيح متاح، 7 بأربعة بتات أو 127 بثمانية، فنحصل على المقياس. ثم نقسم كل وزن على المقياس ونقربه لأقرب عدد صحيح. عند الاستخدام نضرب العدد في المقياس. هذه الطريقة اسمها RTN، أي التقريب لأقرب قيمة، وهي أبسط طرق التكميم.

**حجم المجموعة.** مقياس واحد للمصفوفة كلها رخيص، لكن قيمة كبيرة واحدة تجعل خطوة التكميم كبيرة على الجميع. مقياس لكل صف أفضل. ومقياس لكل 64 أو 128 وزنًا متجاورًا أفضل من الاثنين، بتكلفة مقياس إضافي لكل مجموعة. هذا ما رأيناه في NF4 في الوحدة السابقة.

**القيم الشاذة.** في النماذج الكبيرة تظهر في بعض القنوات قيم أكبر من غيرها بمئات المرات، خصوصًا في التفعيلات. هذا ما جعل تكميم النماذج الكبيرة صعبًا في البداية، وما دفع إلى طرق مثل LLM.int8 التي تفصل القنوات الشاذة وتحسبها بدقة أعلى، وطرق الدرس التالي.

**ماذا نكمم؟** نكمم الأوزان الخطية داخل الكتل، وهي أغلب حساب النموذج. نترك مصفوفة الرموز المربوطة بالإخراج، لأن أي خطأ فيها يمس كل رمز يدخل ويخرج، وهذا ما تفعله أغلب الأدوات. ونسمي هذا تكميم الأوزان وحدها: التفعيلات تبقى بـ16 بتًا، والأوزان تُفك قبل الضرب.

## احسبها بيدك

مجموعة $[0.12, -0.03, 0.05, -0.20]$ بأربعة بتات. المقياس $0.20 / 7 = 0.0286$. القسمة: $[4.2, -1.05, 1.75, -7]$. التقريب: $[4, -1, 2, -7]$. الفك: $[0.114, -0.029, 0.057, -0.200]$. أكبر خطأ 0.007. ولو أضفنا إلى المجموعة وزنًا قيمته 2.0، لصار المقياس 0.286، ولصارت أول ثلاثة أوزان $[0, 0, 0]$.

## جرّبها بالكود

```python
import torch
from labs.llm.compress import quantize_rtn

group = torch.tensor([[0.12, -0.03, 0.05, -0.20]])
print("decoded:", quantize_rtn(group, bits=4, group=4).round(decimals=3).tolist())
print("with an outlier:", quantize_rtn(torch.tensor([[0.12, -0.03, 0.05, 2.0]]), bits=4, group=4).round(decimals=3).tolist())

torch.manual_seed(0)
w = torch.randn(256, 256) * 0.02
w[3, 7] = 1.0                       # قيمة شاذة واحدة
for group_size in (256 * 256, 256, 64):
    q = quantize_rtn(w.reshape(1, -1) if group_size > 256 else w, 4, group_size).reshape(w.shape)
    error = ((q - w).pow(2).mean().sqrt() / w.std()).item()
    zeros = (q == 0).float().mean().item()
    print(f"group={group_size:6} relative error={error:.3f} weights rounded to zero={zeros:.0%}")
```

```text
decoded: [[0.11400000005960464, -0.028999999165534973, 0.05700000002980232, -0.20000000298023224]]
with an outlier: [[0.0, -0.0, 0.0, 2.0]]
group= 65536 relative error=0.981 weights rounded to zero=100%
group=   256 relative error=0.139 weights rounded to zero=18%
group=    64 relative error=0.110 weights rounded to zero=15%
```

مقياس واحد للمصفوفة كلها حول أغلب الأوزان إلى أصفار بسبب وزن واحد. والمجموعات الصغيرة حصرت أثر القيمة الشاذة في مجموعتها. والآن نموذجنا بالبتات الثلاثة:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from labs.llm.compress import linears, quantize_rtn
from labs.llm.report import load
from labs.llm.train import evaluate

valid = np.fromfile(Path("datasets/tokens/valid.bin"), dtype=np.uint16)
model, _ = load("runs/10m/best.pt", "cuda")
print(f"original: {evaluate(model, valid, 256, 'cuda'):.4f}")
quantised = sum(layer.weight.numel() for _, layer in linears(model))
for bits in (8, 4, 3):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for _, layer in linears(m):
            layer.weight.data = quantize_rtn(layer.weight.data, bits, 64)
    size = (model.count() - quantised) * 2 + quantised * (bits + 16 / 64) / 8
    print(f"{bits} bits: validation loss={evaluate(m, valid, 256, 'cuda'):.4f} size with bf16 for the rest={size / 1e6:.1f} MB")
```

```text
original: 3.3129
8 bits: validation loss=3.3131 size with bf16 for the rest=13.1 MB
4 bits: validation loss=3.3547 size with bf16 for the rest=9.4 MB
3 bits: validation loss=3.5784 size with bf16 for the rest=8.5 MB
```

ثمانية بتات بلا خسارة تذكر. أربعة بتات ترفع الخسارة بنحو 0.04، أي نحو 4% في احتمال الرمز الصحيح. وثلاثة بتات ترفعها بأكثر من 0.25، وهذا ضرر واضح. والحجم لا ينخفض بنسبة البتات، لأن مصفوفة الرموز تبقى بـ16 بتًا، وهي ربع نموذجنا. في النماذج الكبيرة تكون هذه المصفوفة نسبة صغيرة، فيقترب التوفير من نسبة البتات.

## أخطاء شائعة

- **مقياس واحد للمصفوفة.** قيمة شاذة واحدة تفسدها.
- **نسيان حجم المقاييس.** بمجموعات 64 ومقياس 16 بت، يضيف ربع بت لكل وزن.
- **تكميم مصفوفة الرموز مثل غيرها دون قياس.** خطؤها يمس كل الرموز.
- **الحكم على التكميم من خطأ الأوزان.** المهم خطأ المخرج وخسارة النموذج.
- **ادعاء التسريع من التكميم وحده.** يحتاج إلى نواة حساب تقرأ الأعداد الصحيحة مباشرة.

## تمارين

**1.** كمم $[0.9, -0.3, 0.6]$ بثلاثة بتات (من $-4$ إلى $3$).

<details>
<summary>الحل</summary>

المقياس $0.9 / 3 = 0.3$. القسمة $[3, -1, 2]$، بلا تقريب. الفك يعيد الأرقام كما هي.

</details>

**2.** نموذج بسبعين مليار معامل بأربعة بتات ومجموعات 128 ومقياس 16 بت. كم حجمه؟

<details>
<summary>الحل</summary>

$4 + 16/128 = 4.125$ بت لكل وزن: $70 \times 10^9 \times 4.125 / 8 = 36$ جيجابايت.

</details>

**3.** لماذا لم يصغر نموذجنا إلى ربع حجمه بأربعة بتات؟

<details>
<summary>الحل</summary>

لأن مصفوفة الرموز، 2.6 مليون من 10.1 مليون معامل، بقيت بـ16 بتًا، وللمقاييس حجم أيضًا.

</details>

## الخلاصة

- التكميم المتماثل: المقياس من أكبر قيمة، ثم تقريب لأقرب عدد صحيح.
- المجموعات الصغيرة تحصر أثر القيم الشاذة.
- نموذجنا: 8 بتات بلا خسارة، و4 بتات بخسارة صغيرة، و3 بتات بضرر واضح.
- قِس خسارة النموذج لا خطأ الأوزان.

## المراجع

1. Jacob et al. (2017)، [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877)
2. Dettmers et al. (2022)، [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)
3. Dettmers & Zettlemoyer (2022)، [The case for 4-bit precision: k-bit Inference Scaling Laws](https://arxiv.org/abs/2212.09720)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/02-quantization.md) · [السابق: FP32 وFP16 وINT4](../19-optimization/01-number-formats.md) · [التالي: GPTQ وAWQ](../19-optimization/03-gptq-and-awq.md)
<!-- /nav -->
