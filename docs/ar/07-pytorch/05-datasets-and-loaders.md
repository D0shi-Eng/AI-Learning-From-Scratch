<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/05-datasets-and-loaders.md) · [السابق: حلقة التدريب الكاملة](../07-pytorch/04-training-loop.md) · [التالي: بطاقة الرسوميات والدقة المختلطة](../07-pytorch/06-gpu-and-mixed-precision.md)
<!-- /nav -->

# Dataset وDataLoader

## ماذا ستتعلم

- فصل «كيف أقرأ مثالًا» عن «كيف أجمع دفعة».
- كتابة Dataset خاص بك وتجميع أمثلة مختلفة الأطوال.
- معرفة هل البيانات هي التي تبطئ تدريبك.

## المشكلة

في الدروس الماضية كانت البيانات كلها في Tensor واحد في الذاكرة. لديك الآن 100,000 صورة على القرص حجمها أكبر من ذاكرتك. وجمل مختلفة الأطوال لا تصطف في مصفوفة. وبطاقة رسومية سريعة تنتظر معالجًا بطيئًا يفتح الملفات واحدًا واحدًا. نحتاج إلى خط إمداد منظم بين القرص والنموذج.

## مثال من الحياة

مطعم مزدحم. **أمين المخزن** يعرف أين كل صنف، ويحضر واحدًا عندما تعطيه رقمه: هذا هو Dataset. و**النادل** يجمع الطلبات في صينية، ويغير الترتيب، ويرسل مساعدين كي تكون الصينية التالية جاهزة قبل أن يطلبها أحد: هذا هو DataLoader. والطاهي (البطاقة الرسومية) لا ينتظر أبدًا إذا عمل الاثنان جيدًا.

## الفكرة بالرسم

```mermaid
flowchart LR
    D["القرص"] --> S["Dataset<br/>__getitem__(i)"]
    S --> W1["عامل 1"]
    S --> W2["عامل 2"]
    W1 --> C["collate_fn<br/>يكوّن الدفعة"]
    W2 --> C
    C --> G["البطاقة الرسومية"]
```

## الشرح

**Dataset** صنف فيه دالتان: `__len__` تعطي العدد، و`__getitem__(i)` تعطي المثال رقم `i`. لا يعرف شيئًا عن الدفعات أو الخلط. اقرأ قائمة الملفات في `__init__`، وافتح كل ملف في `__getitem__` فقط، كي لا تمتلئ الذاكرة.

**DataLoader** يتولى الباقي:

| الإعداد | معناه |
|---|---|
| `batch_size` | عدد الأمثلة في الدفعة |
| `shuffle=True` | خلط جديد كل دورة، للتدريب فقط |
| `num_workers` | عمليات مساعدة تحضر الدفعات مسبقًا |
| `pin_memory=True` | نقل أسرع إلى البطاقة الرسومية |
| `drop_last=True` | تجاهل الدفعة الأخيرة الناقصة |
| `collate_fn` | كيف تتحول قائمة أمثلة إلى دفعة |

**الأطوال المختلفة.** الجمل لا تتساوى. نكمل القصيرة بقيمة حشو (Padding) حتى تساوي الأطول في **دفعتها**، ونحتفظ بقناع يقول أي الأماكن حقيقية. ومن المهم أن تتجاهل الخسارة أماكن الحشو، ولهذا يوجد `ignore_index` في Cross-Entropy. ووضع الجمل المتقاربة الطول معًا يقلل الحساب الضائع.

**هل البيانات هي عنق الزجاجة؟** قس زمن المرور على DataLoader وحده دون نموذج، وقارنه بزمن الدورة كاملة. إذا تقاربا فالبطاقة تنتظر. العلاج بالترتيب: جهز البيانات مسبقًا واحفظها بصيغة سريعة، ثم زد `num_workers`، ثم انقل التحويلات إلى البطاقة.

**ملاحظة لمستخدمي Windows وmacOS.** يبدأ كل عامل نسخة جديدة من البرنامج، فضع الكود الرئيسي تحت `if __name__ == "__main__":` وإلا أعاد كل عامل تشغيل التدريب. ابدأ بـ`num_workers=0` حتى يعمل كل شيء، فرسائل الخطأ فيه أوضح بكثير.

## جرّبها بالكود

```python
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

class Reviews(Dataset):
    def __init__(self, rows):
        self.rows = rows
        words = sorted({w for text, _ in rows for w in text.split()})
        self.numbers = {w: i for i, w in enumerate(words, start=1)}       # الصفر محجوز للحشو

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text, label = self.rows[i]
        return torch.tensor([self.numbers[w] for w in text.split()]), label

def collate(examples):
    texts, labels = zip(*examples)
    padded = pad_sequence(texts, batch_first=True, padding_value=0)
    return padded, padded != 0, torch.tensor(labels)

data = Reviews([("good food", 1), ("very bad service", 0), ("good", 1), ("bad food and very bad service", 0), ("very good", 1)])
print("one example:", data[1])
for tokens, mask, labels in DataLoader(data, batch_size=2, collate_fn=collate):
    print(tuple(tokens.shape), "real words", int(mask.sum()), "of", mask.numel(), "labels", labels.tolist())
```

```text
one example: (tensor([6, 2, 5]), 0)
(2, 3) real words 5 of 6 labels [1, 0]
(2, 6) real words 7 of 12 labels [1, 0]
(1, 2) real words 2 of 2 labels [1]
```

لكل دفعة عرضها الخاص بحسب أطول جملة فيها. والآن نتأكد من الخلط، ومن أن الحشو لا يفسد المتوسط:

```python
torch.manual_seed(0)
loader = DataLoader(range(6), batch_size=2, shuffle=True)
for epoch in (1, 2):
    print("epoch", epoch, [b.tolist() for b in loader])

vectors = torch.tensor([[1.0], [3.0], [0.0], [0.0]])                      # كلمتان حقيقيتان وموضعا حشو
mask = torch.tensor([True, True, False, False])
print("wrong mean", vectors.mean().item(), " right mean", (vectors[:, 0] * mask).sum().item() / mask.sum().item())

logits, target = torch.zeros(4, 5), torch.tensor([2, 3, 0, 0])
logits[2:, 1] = 9.0                                                       # النموذج يهذي في مواضع الحشو
f = torch.nn.functional.cross_entropy
print(f"loss with padding {f(logits, target):.2f}  ignoring it {f(logits, target, ignore_index=0):.2f}")
```

```text
epoch 1 [[0, 4], [3, 5], [2, 1]]
epoch 2 [[2, 3], [1, 5], [4, 0]]
wrong mean 1.0  right mean 2.0
loss with padding 5.30  ignoring it 1.61
```

## أخطاء شائعة

- **خلط بيانات التحقق.** لا يفسد المتوسط، لكنه يصعّب مقارنة الأمثلة بين تجربة وأخرى.
- **إدخال مواضع الحشو في المتوسط أو في الخسارة.**
- **فتح كل الملفات في `__init__`.** تمتلئ الذاكرة قبل أول خطوة.
- **التوسيع العشوائي ببذرة NumPy واحدة لكل العمال.** في بعض الإعدادات تتكرر التغييرات نفسها عند كل عامل. تأكد بطباعة عينات.

## تمارين

**1.** 1,000 مثال وحجم الدفعة 64. كم دفعة في الدورة مع `drop_last=False` ومع `True`؟

<details>
<summary>الحل</summary>

16 (الأخيرة فيها 40)، ثم 15.

</details>

**2.** دفعة من 32 جملة: 31 منها طولها 10 وواحدة طولها 500. كم نسبة الحشو؟ وما الحل؟

<details>
<summary>الحل</summary>

الأماكن $32 \times 500 = 16000$ والحقيقي 810، فالحشو 95%. ضع الجمل المتقاربة معًا، أو قص الطويلة، أو قسّمها.

</details>

**3.** اكتب Dataset لمجلد صور تسمى ملفاته مثل `cat_001.png`، وتأخذ الجواب من الاسم.

<details>
<summary>الحل</summary>

في `__init__`: `self.files = sorted(Path(folder).glob("*.png"))`. وفي `__getitem__` افتح `self.files[i]`، والجواب `self.files[i].name.split("_")[0]` بعد تحويله إلى رقم صنف. الترتيب `sorted` يجعل النتيجة ثابتة بين الأجهزة.

</details>

## الخلاصة

- يعطي Dataset مثالًا واحدًا، ويكوّن DataLoader الدفعات.
- الأطوال المختلفة تحتاج إلى حشو وقناع.
- يجب أن تتجاهل الخسارة والمتوسطات الحشو.
- قس زمن البيانات وحده لتعرف هل هي سبب البطء.

## المراجع

1. PyTorch، [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)
2. PyTorch، [torch.utils.data](https://docs.pytorch.org/docs/stable/data.html)
3. PyTorch، [Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/05-datasets-and-loaders.md) · [السابق: حلقة التدريب الكاملة](../07-pytorch/04-training-loop.md) · [التالي: بطاقة الرسوميات والدقة المختلطة](../07-pytorch/06-gpu-and-mixed-precision.md)
<!-- /nav -->
