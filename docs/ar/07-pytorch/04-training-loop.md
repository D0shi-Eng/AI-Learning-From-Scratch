<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/04-training-loop.md) · [السابق: بناء النماذج بـ nn.Module](../07-pytorch/03-modules.md) · [التالي: Dataset وDataLoader](../07-pytorch/05-datasets-and-loaders.md)
<!-- /nav -->

# حلقة التدريب الكاملة

## ماذا ستتعلم

- كتابة حلقة التدريب التي ستستخدمها في كل مشروع.
- إضافة التحقق، والجدول، وقص التدرج، والإيقاف المبكر.
- مقارنة النتيجة بشبكة NumPy التي كتبتها.

## المشكلة

عندك نموذج، وعندك تدرجات تلقائية. ينقص المحرك الذي يجمعهما. لا يعطيك PyTorch دالة `fit` جاهزة، وهذا مقصود: الحلقة ملكك، تغير فيها ما تشاء. لكن الحرية تعني أن ترتيب أربعة أسطر مسؤوليتك، والترتيب الخاطئ لا يعطي أي رسالة.

## مثال من الحياة

طباخ يتبع إيقاعًا ثابتًا: ينظف اللوح، ويقطع، ويتذوق، ويعدل الملح. لو تذوق قبل أن يطبخ، أو نسي أن ينظف اللوح بين طبق وآخر، لفسد الطعام دون أن يصرخ أحد. حلقة التدريب إيقاع مثله: صفّر، احسب، ارجع، حدّث. احفظه كما تحفظ اسمك.

## الفكرة بالرسم

```mermaid
flowchart LR
    Z["zero_grad()"] --> F["loss = f(model(x), y)"]
    F --> B["loss.backward()"]
    B --> C["clip_grad_norm_"]
    C --> S["optimizer.step()"]
    S --> L["scheduler.step()"]
    L --> Z
```

## الشرح

**الأسطر الأربعة:**

```text
optimizer.zero_grad()              امسح تدرجات الخطوة السابقة
loss = loss_function(model(x), y)  تمرير أمامي
loss.backward()                    تمرير خلفي
optimizer.step()                   حدّث الأوزان
```

**إضافات تستحق مكانها:**

- **التحقق كل دورة** داخل `eval()` و`no_grad()`، ثم العودة إلى `train()`.
- **قص التدرج (Gradient clipping):** إذا تجاوز طول التدرج كله حدًا، مثل 1.0، فصغّره إلى الحد مع حفظ اتجاهه. يحمي من خطوة واحدة مجنونة تفسد كل شيء، وهو معتاد في النماذج اللغوية.
- **جدول معدل التعلم:** إحماء ثم تناقص، كما عرفت.
- **حفظ أفضل نسخة** بحسب التحقق، لا آخر نسخة.

**ماذا تسجل؟** خسارة التدريب والتحقق، والمقياس الذي يهمك، ومعدل التعلم، وطول التدرج، والزمن. طول التدرج أفضل إنذار مبكر: يرتفع عادة قبل أن تنفجر الخسارة.

**أين تضع كل شيء؟** اجعل الحلقة دالة تأخذ إعداداتها كمعاملات، كما في الكود أدناه. عندها تصبح كل تجربة سطرًا واحدًا، ولا تنسخ الحلقة وتعدلها في عشرة ملفات.

**المتوسط الصحيح.** الدفعة الأخيرة أصغر غالبًا. متوسط متوسطات الدفعات ليس متوسط الأمثلة. اضرب خسارة كل دفعة في حجمها، واجمع، ثم اقسم على عدد الأمثلة.

## احسبها بيدك

قص التدرج: التدرج $(3, 4)$ طوله 5، والحد 1. نضرب في $1/5$ فيصبح $(0.6, 0.8)$: طوله 1 واتجاهه نفسه. وإذا كان $(0.3, 0.4)$ فطوله 0.5 ولا يتغير.

## جرّبها بالكود

```python
import copy
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

v = torch.zeros(2, requires_grad=True)
v.grad = torch.tensor([3.0, 4.0])
length = nn.utils.clip_grad_norm_([v], 1.0)
print("by hand: length", length.item(), "clipped", [round(g, 2) for g in v.grad.tolist()])

X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
rest, test = train_test_split(range(len(y)), test_size=300, random_state=0, stratify=y)
train, valid = train_test_split(rest, test_size=200, random_state=0, stratify=y[rest])

@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    z = model(X[rows])
    model.train()
    return nn.functional.cross_entropy(z, y[rows]).item(), (z.argmax(1) == y[rows]).float().mean().item()

def fit(epochs=40, batch=32, top=0.003, patience=8):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimizer = torch.optim.AdamW(model.parameters(), lr=top)
    order = torch.tensor(train)
    steps = epochs * -(-len(order) // batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=top, total_steps=steps)
    best, state, waited = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        total = 0.0
        for rows in order[torch.randperm(len(order))].split(batch):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(X[rows]), y[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(rows)
        valid_loss, accuracy = evaluate(model, valid)
        if epoch in (1, 5, 10, 20, 40):
            print(f"epoch={epoch:2} train={total / len(order):.3f} valid={valid_loss:.3f} accuracy={accuracy:.3f}")
        if valid_loss < best:
            best, state, waited = valid_loss, copy.deepcopy(model.state_dict()), 0
        elif (waited := waited + 1) == patience:
            print("stopped early at epoch", epoch)
            break
    model.load_state_dict(state)
    return model

model = fit()
print("test, once: loss={:.3f} accuracy={:.3f}".format(*evaluate(model, test)))
```

```text
by hand: length 5.0 clipped [0.6, 0.8]
epoch= 1 train=2.299 valid=2.275 accuracy=0.130
epoch= 5 train=1.548 valid=1.256 accuracy=0.865
epoch=10 train=0.226 valid=0.184 accuracy=0.955
epoch=20 train=0.073 valid=0.091 accuracy=0.965
stopped early at epoch 37
test, once: loss=0.127 accuracy=0.973
```

وصلنا إلى مستوى شبكة NumPy نفسه على التقسيم نفسه، وهذا ما يجب أن يحدث: الحساب واحد، والأداة أريح. احفظ هذه الحلقة، فستعود إليها في كل وحدة قادمة.

## أخطاء شائعة

- **`zero_grad()` بين `backward()` و`step()`.** يحذف التدرجات قبل استخدامها فلا يتعلم شيء.
- **نسيان العودة إلى `train()`** بعد التقييم. يبقى Dropout متوقفًا.
- **حفظ أفضل نسخة بلا نسخ:** `state = model.state_dict()` يشير إلى الأوزان الحية التي ستتغير. استخدم `deepcopy`.
- **استدعاء `scheduler.step()` كل دورة** لجدول محسوب بالخطوات.

## تمارين

**1.** دفعتان: الأولى 32 مثالًا بخسارة 1.0، والثانية 8 أمثلة بخسارة 2.0. ما متوسط الخسارة الصحيح؟

<details>
<summary>الحل</summary>

$(32 \times 1 + 8 \times 2)/40 = 1.2$، لا 1.5.

</details>

**2.** كيف تعدل الحلقة لتجميع التدرجات على 4 دفعات؟

<details>
<summary>الحل</summary>

اقسم الخسارة على 4، ونفذ `backward()` كل دفعة، و`step()` ثم `zero_grad()` كل أربع دفعات فقط.

</details>

**3.** خسارة التدريب المطبوعة في الدورة الأولى أعلى من خسارة التحقق. لماذا؟

<details>
<summary>الحل</summary>

تُحسب خسارة التدريب في أثناء الدورة والنموذج يتحسن، فتشمل بداياته السيئة. أما التحقق فيُحسب في نهاية الدورة.

</details>

## الخلاصة

- صفّر، احسب، ارجع، حدّث: بهذا الترتيب.
- قيّم في وضع التقييم ودون تدرجات، ثم عد إلى التدريب.
- قص التدرج يحمي من الخطوات المجنونة.
- احفظ نسخة حقيقية من أفضل نموذج.

## المراجع

1. PyTorch، [Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
2. PyTorch، [clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
3. Pascanu et al. (2012)، [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/07-pytorch/04-training-loop.md) · [السابق: بناء النماذج بـ nn.Module](../07-pytorch/03-modules.md) · [التالي: Dataset وDataLoader](../07-pytorch/05-datasets-and-loaders.md)
<!-- /nav -->
