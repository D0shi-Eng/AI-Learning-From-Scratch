<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/01-tensors.md) · [السابق: تشخيص تدريب لا يعمل](../06-neural-networks/10-debugging-training.md) · [التالي: الاشتقاق التلقائي](../07-pytorch/02-autograd.md)
<!-- /nav -->

# الموترات

## ماذا ستتعلم

- التعامل مع Tensor: الشكل والنوع والجهاز.
- نقل ما تعرفه من NumPy إلى PyTorch.
- الفخاخ الثلاثة: الذاكرة المشتركة، والنوع، والجهاز.

## المشكلة

بنيت شبكة كاملة بـNumPy، واشتقت التدرجات بيدك، وعملت على المعالج فقط. لو أضفت طبقة لأعدت الاشتقاق كله. ولو أردت البطاقة الرسومية لأعدت الكتابة كلها. PyTorch يحل المشكلتين، وأول ما تتعلمه فيه هو وحدة البيانات الأساسية: **Tensor**.

## مثال من الحياة

صندوق شحن عليه بطاقة تقول ثلاثة أشياء: أبعاده، ونوع محتواه، والمستودع الذي يوجد فيه. لا تستطيع أن تجمع صندوقين في مستودعين مختلفين دون أن تنقل أحدهما أولًا، ولا أن تخلط السوائل بالكتب. الـTensor صندوق أرقام له بطاقة مماثلة: الشكل `shape`، والنوع `dtype`، والجهاز `device`. ومعظم أخطاء المبتدئين اختلاف في إحدى هذه الثلاث.

## الفكرة بالرسم

```mermaid
flowchart TB
    N["مصفوفة NumPy"] -->|"from_numpy"| T["Tensor<br/>shape · dtype · device"]
    T -->|".to('cuda')"| G["على البطاقة الرسومية"]
    G -->|".cpu()"| T
    T -->|".numpy()"| N
```

## الشرح

**ما الـTensor؟** مصفوفة بأي عدد من الأبعاد، مثل مصفوفة NumPy، مع إضافتين: تستطيع أن تعيش على البطاقة الرسومية، وتستطيع أن تتذكر كيف حُسبت كي تعرف تدرجها. ومعظم ما تعلمته ينتقل كما هو: التقطيع، و`@`، وBroadcasting، و`sum` و`mean` مع كتابة `dim` بدل `axis`.

**الأنواع التي ستقابلها:**

| dtype | الاستخدام | بايت لكل رقم |
|---|---|---|
| `float32` | الأوزان والحسابات، وهو الافتراضي | 4 |
| `bfloat16`, `float16` | تدريب أسرع بذاكرة أقل | 2 |
| `int64` | أرقام الأصناف والكلمات | 8 |
| `bool` | الأقنعة | 1 |

**فخ النوع.** تستخدم NumPy النوع `float64` افتراضيًا، وPyTorch النوع `float32`. إذا حولت مصفوفة NumPy مباشرة ثم ضربتها في أوزان نموذج ظهر خطأ اختلاف الأنواع. حولها بـ`.float()`. أما أرقام الأصناف فيجب أن تكون `int64`، أي `.long()`.

**فخ الذاكرة المشتركة.** `torch.from_numpy(a)` لا تنسخ: الاثنان ينظران إلى الأرقام نفسها، وتعديل أحدهما يعدل الآخر. أما `torch.tensor(a)` فتنسخ دائمًا. وكذلك التقطيع و`view` لا ينسخان.

**تغيير الشكل:** `reshape` يغير الشكل، و`unsqueeze` يضيف بُعدًا مقداره 1، و`squeeze` يحذفه، و`permute` يعيد ترتيب الأبعاد. لاحظ أن `reshape` و`permute` مختلفان تمامًا: الأول يعيد تقسيم الأرقام بترتيبها نفسه، والثاني يقلب المحاور.

**متى تفشل `view`؟** تحتاج `view` إلى أن تكون الأرقام متتالية في الذاكرة. بعد `permute` لا تكون كذلك، فيظهر خطأ يقترح `reshape`. الفرق أن `reshape` تنسخ البيانات عندما تضطر إلى ذلك. استخدم `reshape` في البداية، ولا تفكر في `view` إلا عندما تريد أن تضمن عدم النسخ.

**الأرقام العشوائية** لها بذرة مستقلة عن NumPy: اكتب `torch.manual_seed(0)` في أول البرنامج. وإذا استخدمت المكتبتين فثبت البذرتين معًا.

**الجهاز.** يبدأ كل Tensor على المعالج. اكتب سطرًا واحدًا في أول برنامجك يختار الجهاز، ثم انقل إليه النموذج والبيانات. بهذا يعمل الكود نفسه على أي جهاز.

## جرّبها بالكود

```python
import numpy as np
import torch

x = torch.tensor([[1.0, 2, 3], [4, 5, 6]])
print(x.shape, x.dtype, x.device)
print("column means", x.mean(dim=0), " product", x @ torch.ones(3))

print("reshape", x.reshape(3, 2).tolist())
print("permute", x.permute(1, 0).tolist())
print("add a batch dimension", x.unsqueeze(0).shape)

a = np.zeros(3)
shared, copied = torch.from_numpy(a), torch.tensor(a)
a[0] = 7
print("shared", shared.tolist(), "copied", copied.tolist(), shared.dtype)
```

```text
torch.Size([2, 3]) torch.float32 cpu
column means tensor([2.5000, 3.5000, 4.5000])  product tensor([ 6., 15.])
reshape [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
permute [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
add a batch dimension torch.Size([1, 2, 3])
shared [7.0, 0.0, 0.0] copied [0.0, 0.0, 0.0] torch.float64
```

والآن الفخاخ التي ستقابلها في أسبوعك الأول، مع علاجها:

```python
weights = torch.ones(3)
try:
    shared @ weights
except RuntimeError as error:
    print("RuntimeError:", str(error)[:70])
print("fixed:", shared.float() @ weights)

device = "cuda" if torch.cuda.is_available() else "cpu"
y = x.to(device)
print("same numbers after moving:", torch.equal(y.cpu(), x))

big = torch.zeros(1000, 1000)
print("float32:", big.numel() * big.element_size() / 1e6, "MB  bfloat16:", big.bfloat16().element_size() * big.numel() / 1e6, "MB")
print("one number out:", x.sum().item(), type(x.sum().item()).__name__)
```

```text
RuntimeError: dot : expected both vectors to have same dtype, but found Double and F
fixed: tensor(7.)
same numbers after moving: True
float32: 4.0 MB  bfloat16: 2.0 MB
one number out: 21.0 float
```

## أخطاء شائعة

- **الجمع بين Tensor على المعالج وآخر على البطاقة.** الرسالة: `Expected all tensors to be on the same device`.
- **استخدام `reshape` بدل `permute`** لتبديل المحاور. لا يظهر خطأ وتختلط البيانات.
- **استدعاء `.item()` في كل خطوة على البطاقة.** ينتظر المعالج البطاقة كل مرة فيبطؤ التدريب.
- **نسيان `.float()`** بعد القدوم من NumPy.

## تمارين

**1.** لديك صورة بشكل (28, 28)، والنموذج يتوقع (دفعة، قناة، ارتفاع، عرض). كيف تحولها؟

<details>
<summary>الحل</summary>

`image[None, None]` أو `image.unsqueeze(0).unsqueeze(0)`، والناتج (1, 1, 28, 28).

</details>

**2.** تخزن مكتبة صور البيانات بترتيب (ارتفاع، عرض، قناة). كيف تنقلها إلى ترتيب PyTorch؟

<details>
<summary>الحل</summary>

`image.permute(2, 0, 1)`، وليس `reshape`.

</details>

**3.** كم ميجابايت تأخذ دفعة من 64 صورة ملونة 224×224 بدقة `float32`؟

<details>
<summary>الحل</summary>

$64 \times 3 \times 224 \times 224 \times 4 \approx 38.5$ مليون بايت، أي 38.5 ميجابايت.

</details>

## الخلاصة

- لكل Tensor شكل ونوع وجهاز، ومعظم الأخطاء اختلاف في أحدها.
- تشارك `from_numpy` الذاكرة، وتنسخ `torch.tensor`.
- الأوزان `float32` وأرقام الأصناف `int64`.
- اختر الجهاز في سطر واحد أول البرنامج.

## المراجع

1. PyTorch، [Tensors tutorial](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)
2. PyTorch، [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html)
3. PyTorch، [Broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/01-tensors.md) · [السابق: تشخيص تدريب لا يعمل](../06-neural-networks/10-debugging-training.md) · [التالي: الاشتقاق التلقائي](../07-pytorch/02-autograd.md)
<!-- /nav -->
