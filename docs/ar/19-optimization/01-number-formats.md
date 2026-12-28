<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/01-number-formats.md) · [السابق: هل الفرق حقيقي؟](../18-evaluation/06-statistical-significance.md) · [التالي: التكميم من الصفر](../19-optimization/02-quantization.md)
<!-- /nav -->

# FP32 وFP16 وINT4

## ماذا ستتعلم

- كيف يُخزن الرقم العشري: الإشارة والأس والكسر.
- الفرق بين float32 وfloat16 وbfloat16 وfloat8 في المدى والدقة.
- ماذا يحدث لنموذجنا إذا خزنا أوزانه بستة عشر بتًا.

## المشكلة

كل وزن في نموذجنا رقم من 32 بتًا، أي 4 بايتات. نموذج بسبعة مليارات معامل يحتاج إذن إلى 28 جيجابايت للأوزان وحدها، أكثر من ذاكرة أغلب البطاقات. وكل بايت يُنقل من الذاكرة إلى المعالج يأخذ وقتًا، وتوليد الرموز محدود بسرعة هذا النقل أكثر من سرعة الحساب. فكل بت نوفره يصغر النموذج ويسرعه. السؤال: كم بتًا يحتاجه الوزن فعلًا؟ هذه الوحدة تجيب، وتبدأ بفهم الأرقام نفسها.

## مثال من الحياة

الكتابة العلمية: 6.02 × 10²³. عندك مساحة محدودة لكتابة الرقم. إذا خصصت خانات أكثر للأس، تستطيع كتابة أرقام ضخمة جدًا وصغيرة جدًا، لكن بخانات أقل بعد الفاصلة. وإذا خصصت خانات أكثر بعد الفاصلة، تكتب أرقامًا أدق في مدى أضيق. كل صيغة رقمية هي اختيار لهذا التوازن.

## الفكرة بالرسم

```mermaid
flowchart TB
    F32["float32: إشارة 1 · أس 8 · كسر 23"]
    F16["float16: 1 · 5 · 10"]
    BF16["bfloat16: 1 · 8 · 7"]
    F8["float8 e4m3: 1 · 4 · 3"]
    F32 -->|"نفس المدى، دقة أقل"| BF16
    F32 -->|"مدى أضيق، دقة أفضل من bf16"| F16
    F16 --> F8
```

## الشرح

**ثلاثة أجزاء.** الرقم العشري الثنائي يُكتب $(-1)^s \times 1.f \times 2^{e - bias}$. بت الإشارة $s$، وبتات الأس $e$ تحدد المدى، أي كم يكبر الرقم أو يصغر، وبتات الكسر $f$ تحدد الدقة، أي كم رقمًا متقاربًا نستطيع التمييز بينها.

**float16.** خمسة بتات للأس تعطي مدى حتى 65504 فقط، وعشرة بتات للكسر تعطي نحو ثلاث خانات عشرية. الأوزان صغيرة فتناسبها، لكن التدرجات والمجاميع داخل التدريب قد تتجاوز المدى فتصبح لانهاية، أو تصغر حتى تصبح صفرًا. لهذا احتاج التدريب بـfloat16 إلى ضرب الخسارة في مقياس، كما رأينا في الوحدة السابعة.

**bfloat16.** صممته Google للتعلم العميق: ثمانية بتات للأس مثل float32، فالمدى نفسه، وسبعة بتات فقط للكسر، فالدقة نحو خانتين عشريتين. التجربة أثبتت أن الشبكات تتحمل نقص الدقة أكثر بكثير من نقص المدى. لهذا صار bfloat16 الاختيار الافتراضي للتدريب على البطاقات الحديثة، ودربنا به نموذجنا.

**float8.** صيغتان: e4m3 بدقة أكبر ومدى حتى 448، وe5m2 بمدى أكبر ودقة أقل. البطاقات الحديثة تحسب بهما مباشرة، وتستخدمان في تدريب النماذج الكبيرة وتشغيلها، مع مقياس لكل مصفوفة يضع أرقامها داخل المدى الضيق. وتحت ثمانية بتات ننتقل من الأرقام العشرية إلى الأعداد الصحيحة مع مقياس، وهذا موضوع الدرس التالي.

## احسبها بيدك

الرقم 1000.3 بـbfloat16. $1000.3 = 1.9537 \times 2^9$. لدينا سبعة بتات للكسر، أي 128 خطوة بين $2^9 = 512$ و$2^{10} = 1024$، فالخطوة $512 / 128 = 4$. أقرب مضاعف لـ4 هو 1000، فيُخزن 1000 بخطأ 0.3. وبـfloat16 عشرة بتات: الخطوة $512 / 1024 = 0.5$، فيُخزن 1000.5. وبـfloat32 الخطوة $512 / 2^{23} \approx 0.00006$، فيكاد يُخزن كما هو.

## جرّبها بالكود

```python
import struct
import torch

for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):
    info = torch.finfo(dtype)
    print(f"{str(dtype):20} bits={info.bits:2} max={info.max:<12.4g} smallest normal={info.tiny:<10.3g} step at 1={info.eps:.3g}")

bits = format(struct.unpack(">I", struct.pack(">f", -6.5))[0], "032b")
print("-6.5 in float32:", bits[0], bits[1:9], bits[9:])

for value in (1000.3, 0.1, 70000.0, 1e-8):
    row = {str(d).split(".")[1]: torch.tensor(value).to(d).float().item() for d in (torch.float16, torch.bfloat16, torch.float8_e4m3fn)}
    print(value, row)
```

```text
torch.float32        bits=32 max=3.403e+38    smallest normal=1.18e-38   step at 1=1.19e-07
torch.float16        bits=16 max=6.55e+04     smallest normal=6.1e-05    step at 1=0.000977
torch.bfloat16       bits=16 max=3.39e+38     smallest normal=1.18e-38   step at 1=0.00781
torch.float8_e4m3fn  bits= 8 max=448          smallest normal=0.0156     step at 1=0.125
torch.float8_e5m2    bits= 8 max=5.734e+04    smallest normal=6.1e-05    step at 1=0.25
-6.5 in float32: 1 10000001 10100000000000000000000
1000.3 {'float16': 1000.5, 'bfloat16': 1000.0, 'float8_e4m3fn': nan}
0.1 {'float16': 0.0999755859375, 'bfloat16': 0.10009765625, 'float8_e4m3fn': 0.1015625}
70000.0 {'float16': inf, 'bfloat16': 70144.0, 'float8_e4m3fn': nan}
1e-08 {'float16': 0.0, 'bfloat16': 1.0011717677116394e-08, 'float8_e4m3fn': 0.0}
```

لاحظ أن 70000 تصبح لانهاية في float16 ويبقى قريبًا منها في bfloat16، وأن float8 لا يحمل 1000.3 ولا 70000 أصلًا: يتجاوزان مداه فيتحولان إلى nan. والرقم $10^{-8}$ يصبح صفرًا في float16 ويبقى في bfloat16. والآن نموذجنا: ماذا يحدث لخسارته لو خزنا أوزانه بستة عشر بتًا؟

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, numpy as np, torch
from pathlib import Path
from labs.llm.report import load
from labs.llm.train import evaluate

valid = np.fromfile(Path("datasets/tokens/valid.bin"), dtype=np.uint16)
model, _ = load("runs/10m/best.pt", "cuda")
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    stored = copy.deepcopy(model).to(dtype).float()      # نخزن ثم نعيد إلى float32 لنقيس أثر التخزين وحده
    size = sum(p.numel() for p in model.parameters()) * torch.finfo(dtype).bits / 8 / 1e6
    print(f"{str(dtype):15} size={size:5.1f} MB validation loss={evaluate(stored, valid, 256, 'cuda'):.4f}")
```

```text
torch.float32   size= 40.4 MB validation loss=3.3129
torch.float16   size= 20.2 MB validation loss=3.3129
torch.bfloat16  size= 20.2 MB validation loss=3.3128
```

الخسارة لم تتغير في الخانة الرابعة. تخزين الأوزان بستة عشر بتًا مجاني تقريبًا: نصف الحجم بلا خسارة تذكر. لهذا تُنشر أغلب النماذج اليوم بـbfloat16. السؤال الحقيقي يبدأ تحت ثمانية بتات.

## أخطاء شائعة

- **التدريب بـfloat16 دون مقياس للخسارة.** التدرجات الصغيرة تصبح أصفارًا.
- **جمع أرقام كثيرة بـbfloat16.** الأخطاء تتراكم. المجاميع داخل المعالج تُحسب بـfloat32.
- **الخلط بين المدى والدقة.** bfloat16 أوسع مدى من float16 وأقل دقة منه.
- **حساب الحجم بعدد المعاملات فقط.** اضرب في عدد البايتات لكل رقم.
- **float8 بلا مقياس.** الأرقام خارج المدى تصبح nan أو تُقص.

## تمارين

**1.** نموذج بثلاثة عشر مليار معامل. كم ذاكرة لأوزانه بـfloat32 وbfloat16 وfloat8؟

<details>
<summary>الحل</summary>

52 و26 و13 جيجابايت.

</details>

**2.** ما الخطوة بين الأرقام المتجاورة قرب 100 في bfloat16؟

<details>
<summary>الحل</summary>

$100$ بين $64 = 2^6$ و$128$. الخطوة $64 / 128 = 0.5$.

</details>

**3.** لماذا يحتمل التدريب بـbfloat16 ما لا يحتمله بـfloat16؟

<details>
<summary>الحل</summary>

لأن مدى bfloat16 مثل float32، فلا تصبح التدرجات الصغيرة صفرًا ولا المجاميع الكبيرة لانهاية. ونقص الدقة يتحمله التدريب لأن الخطوات صغيرة وكثيرة.

</details>

## الخلاصة

- الرقم العشري: إشارة وأس للمدى وكسر للدقة.
- bfloat16 بمدى float32 ودقة خانتين، وهو الافتراضي للتدريب.
- float8 يحتاج إلى مقياس لكل مصفوفة.
- تخزين نموذجنا بستة عشر بتًا نصّف حجمه دون تغير في الخسارة.

## المراجع

1. IEEE، [IEEE 754-2019 Standard for Floating-Point Arithmetic](https://standards.ieee.org/ieee/754/6210/)
2. Kalamkar et al. (2019)، [A Study of BFLOAT16 for Deep Learning Training](https://arxiv.org/abs/1905.12322)
3. Micikevicius et al. (2022)، [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/19-optimization/01-number-formats.md) · [السابق: هل الفرق حقيقي؟](../18-evaluation/06-statistical-significance.md) · [التالي: التكميم من الصفر](../19-optimization/02-quantization.md)
<!-- /nav -->
