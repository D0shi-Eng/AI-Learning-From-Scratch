<!-- nav -->
[الفهرس](README.md) · [English](../../en/26-research/05-new-architectures.md) · [السابق: إعادة النتائج](../26-research/04-reproducibility.md) · [التالي: الكتابة والنشر](../26-research/06-writing-and-publishing.md)
<!-- /nav -->

# كيف تبتكر معمارية؟

## ماذا ستتعلم

- كيف تولد المعماريات الجديدة: من بنية المشكلة، لا من إضافة طبقات.
- الانحياز الاستقرائي: ما يفترضه التصميم عن البيانات قبل أن يراها.
- تجربة كاملة: مهمة تفشل فيها الشبكة الكاملة الاتصال والالتفافية، ووحدة صغيرة مصممة لها تنجح بمعاملات أقل بمئة مرة.

## المشكلة

كل معمارية مشهورة جاءت من سؤال: لماذا تفشل الطرق الحالية في هذه المشكلة بالذات؟ الشبكات الالتفافية جاءت لأن الصور فيها أنماط محلية تتكرر في كل مكان. والشبكات المتكررة جاءت لأن النص تسلسل. والانتباه جاء لأن الكلمة قد تعتمد على كلمة بعيدة جدًا. كثير من المبتدئين يظنون الابتكار يعني «إضافة طبقات وأفكار». والحقيقة أن أكثر الأفكار نجاحًا أبسطها: بنية تطابق شكل المشكلة.

## مثال من الحياة

مفتاح وقفل. يمكنك أن تحاول فتح القفل بمجموعة ضخمة من الأدوات العامة، وقد تنجح بعد جهد هائل، وقد لا تنجح. أو تنظر إلى شكل القفل نفسه، وتصنع مفتاحًا صغيرًا يطابقه، فيفتح فورًا. المعمارية الجيدة مفتاح مصمم لشكل المشكلة: صغيرة، ولكن مطابقة.

## الفكرة بالرسم

```mermaid
flowchart LR
    F["الفشل: النماذج الحالية لا تعمم"] --> W["لماذا؟ ما بنية المشكلة؟"]
    W --> H["فرضية: المهمة مقارنة بعيدة بين رمزين"]
    H --> D["تصميم: وحدة تقارن الرمز الأول بكل الرموز"]
    D --> T["اختبار: تعميم، ومعاملات، وحذف"]
```

## الشرح

**الانحياز الاستقرائي.** كل معمارية تحمل افتراضات. الشبكة الكاملة الاتصال لا تفترض شيئًا: كل مدخل يتصل بكل شيء بوزن خاص به. هذا مرن، لكنه يحتاج بيانات هائلة كي يكتشف البنية بنفسه، وإلا حفظ الأمثلة. والشبكة الالتفافية تفترض أن المهم محلي (نافذة صغيرة) ومتكرر في كل موضع. إذا كان هذا الافتراض صحيحًا، تتعلم بسرعة ببيانات قليلة. وإذا كان خاطئًا، تفشل مهما دربتها.

**من الفشل إلى التصميم.** خذ مهمة: تسلسل من 24 رمزًا، والسؤال «هل يتكرر الرمز الأول في أي مكان لاحق؟». الشبكة الكاملة الاتصال يجب أن تتعلم المقارنة لكل زوج من المواضع ولكل قيمة على حدة. والالتفافية لا ترى إلا الجيران، فلا تستطيع مقارنة الموضع الأول بالموضع العشرين مباشرة. البنية الحقيقية للمهمة: «قارن رمزًا بكل الرموز، وخذ الأقوى». هذا يشبه بالضبط الانتباه (الوحدة 10): استعلام يقارن نفسه بمفاتيح. فنصمم وحدة صغيرة تفعل هذا فقط: تضمين، ثم تشابه بين الرمز الأول وكل رمز، ثم أقصى تشابه.

**قواعد التصميم.** ابدأ بفشل حقيقي مقيس، لا بفكرة جميلة. صغ فرضية عن السبب. صمم أصغر وحدة تختبر الفرضية. ثم قارن بعدل (الدرس 03): نفس البيانات، ونفس عدد خطوات التدريب، على بيانات اختبار لم يرها أحد. وأخيرًا اسأل: هل تعمل الفكرة خارج المهمة التي صُممت لها؟ الانتباه نجح لأن «المقارنة بعيدة المدى» بنية عامة في اللغة، لا مهمة واحدة.

## احسبها بيدك

الوحدة المصممة: تضمين بـ34 قيمة × 16 بعدًا = 544 رقمًا، ثم طبقة خطية من رقم واحد إلى فئتين: وزنان وانحيازان = 4. المجموع 548. والشبكة الكاملة الاتصال: التضمين 544، ثم $24 \times 16 = 384$ مدخلًا إلى 128 عصبونًا: $384 \times 128 + 128 = 49{,}280$، ثم $128 \times 2 + 2 = 258$. المجموع $50{,}082$: أكبر بنحو 91 مرة.

## جرّبها بالكود

```python
import torch
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)
LENGTH, VOCAB = 24, 34                                                # نحو نصف التسلسلات يتكرر فيها الرمز الأول

def make_data(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, VOCAB, (n, LENGTH), generator=g)
    return x, (x[:, 1:] == x[:, :1]).any(1).long()                    # هل يظهر الرمز الأول مرة أخرى؟

x_train, y_train = make_data(4000, 0)
x_test, y_test = make_data(2000, 1)

class Dense(nn.Module):                                               # لا افتراضات: كل موضع بوزنه الخاص
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 16)
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(LENGTH * 16, 128), nn.ReLU(), nn.Linear(128, 2))
    def forward(self, x):
        return self.net(self.embed(x))

class Convolutional(nn.Module):                                       # افتراض: المهم محلي
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 16)
        self.conv = nn.Sequential(nn.Conv1d(16, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 64, 3, padding=1), nn.ReLU())
        self.out = nn.Linear(64, 2)
    def forward(self, x):
        return self.out(self.conv(self.embed(x).transpose(1, 2)).max(2).values)

class FirstTokenMatch(nn.Module):                                     # افتراض: المهمة مقارنة رمز بكل الرموز
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 16)
        self.out = nn.Linear(1, 2)
    def forward(self, x):
        z = self.embed(x)
        similarity = (z[:, 1:] * z[:, :1]).sum(-1) / 4                # استعلام واحد ضد كل المفاتيح، كالانتباه
        return self.out(similarity.max(1, keepdim=True).values)

def train(model, steps=600):
    optimiser = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(steps):                                            # نفس الخطوات والدفعات لكل نموذج: مقارنة عادلة
        batch = torch.randint(0, len(x_train), (128,))
        optimiser.zero_grad()
        nn.functional.cross_entropy(model(x_train[batch]), y_train[batch]).backward()
        optimiser.step()
    with torch.no_grad():
        return [(model(x).argmax(1) == y).float().mean().item() for x, y in ((x_train, y_train), (x_test, y_test))]

results = {}
for design in (Dense, Convolutional, FirstTokenMatch):
    torch.manual_seed(0)
    model = design()
    results[design.__name__] = (sum(p.numel() for p in model.parameters()), *train(model))
    print(f"{design.__name__:16} {results[design.__name__][0]:6,} parameters")

dense, conv, match = results["Dense"], results["Convolutional"], results["FirstTokenMatch"]
print("\nDense memorises: train above 0.95, test below 0.6:", dense[1] > 0.95 and dense[2] < 0.6)
print("Convolutional cannot compare distant tokens: test below 0.6:", conv[2] < 0.6)
print("FirstTokenMatch generalises: test above 0.95:", match[2] > 0.95)
print(f"Dense has {dense[0] / match[0]:.0f} times the parameters of FirstTokenMatch")
```

```text
Dense            50,082 parameters
Convolutional    16,162 parameters
FirstTokenMatch     548 parameters

Dense memorises: train above 0.95, test below 0.6: True
Convolutional cannot compare distant tokens: test below 0.6: True
FirstTokenMatch generalises: test above 0.95: True
Dense has 91 times the parameters of FirstTokenMatch
```

الحساب اليدوي مطابق: 548 معاملًا مقابل 50,082، أي نحو 91 مرة. والنتائج تحكي القصة كلها: الشبكة الكاملة الاتصال حفظت أمثلة التدريب كلها تقريبًا، لكنها على الاختبار عند مستوى الصدفة: لم تتعلم القاعدة، بل الأمثلة. والالتفافية مثلها: نوافذها المحلية لا ترى الموضع الأول والموضع البعيد معًا. أما الوحدة الصغيرة، المصممة لبنية المهمة، فعممت بشكل شبه كامل، بمعاملات أقل بنحو مئة مرة، وفي الخطوات نفسها. لم يأتِ النجاح من الحجم، بل من مطابقة الافتراض للمشكلة. وهذه بالضبط القصة التي جعلت الانتباه أساس المحولات.

## أخطاء شائعة

- **إضافة طبقات بدل فهم الفشل.** الحجم لا يعالج افتراضًا خاطئًا.
- **الحكم بدقة التدريب.** الشبكة الكاملة الاتصال حفظت 100% ولم تتعلم شيئًا.
- **مقارنة غير عادلة.** خطوات أكثر أو ضبط أكثر للنموذج الجديد.
- **معمارية لمهمة واحدة فقط.** اسأل هل البنية عامة.
- **غياب دراسة الحذف.** أي جزء من تصميمك سبب النجاح؟

## تمارين

**1.** كم معاملًا في تضمين بـ1,000 قيمة و64 بعدًا؟

<details>
<summary>الحل</summary>

$1{,}000 \times 64 = 64{,}000$.

</details>

**2.** ما الانحياز الاستقرائي للشبكة الالتفافية، ومتى يكون خاطئًا؟

<details>
<summary>الحل</summary>

أن المهم أنماط محلية تتكرر في كل موضع؛ يكون خاطئًا حين تعتمد المهمة على علاقات بعيدة أو على الموضع المطلق.

</details>

**3.** لماذا كان تدريب الشبكة الكاملة الاتصال 100% مضللًا؟

<details>
<summary>الحل</summary>

لأنها حفظت 4,000 مثال بـ50 ألف معامل، دون تعلم القاعدة، فعادت إلى الصدفة على أمثلة جديدة.

</details>

## الخلاصة

- المعمارية الجديدة تبدأ من فشل مقيس وفهم لبنية المشكلة.
- كل تصميم يحمل افتراضات؛ الافتراض الصحيح يغني عن الحجم.
- قسنا: وحدة مقارنة بـ548 معاملًا عممت، والشبكتان الأكبر حفظتا ولم تعمما.

## المراجع

1. Battaglia et al. (2018)، [Relational inductive biases, deep learning, and graph networks](https://arxiv.org/abs/1806.01261)
2. LeCun et al. (1998)، [Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791)
3. Vaswani et al. (2017)، [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/26-research/05-new-architectures.md) · [السابق: إعادة النتائج](../26-research/04-reproducibility.md) · [التالي: الكتابة والنشر](../26-research/06-writing-and-publishing.md)
<!-- /nav -->
