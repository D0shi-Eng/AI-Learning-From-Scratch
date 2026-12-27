<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/08-vision-transformers.md) · [السابق: تجزئة الصور](../08-computer-vision/07-segmentation.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# Vision Transformer

## ماذا ستتعلم

- كيف تتحول الصورة إلى سلسلة رموز: الرقع (patches).
- بناء Vision Transformer صغير.
- متى يتفوق على الشبكة الالتفافية ومتى يخسر.

## المشكلة

المحولات غيرت معالجة اللغة. هل يمكن أن تعمل على الصور؟ المحول يتوقع سلسلة رموز، والصورة جدول. وأي بكسل في المحول يستطيع أن ينظر إلى أي بكسل آخر من أول طبقة، فلا يملك فكرة «الجيران» التي تجعل الشبكات الالتفافية فعالة. فهل هذا عيب أم ميزة؟ الجواب يعتمد على كمية البيانات.

## مثال من الحياة

لغز صور مقطع إلى قطع مربعة. بدل النظر إلى كل نقطة، تنظر إلى كل قطعة كوحدة، وتقارن القطع ببعضها لتفهم الصورة كلها. ViT يقطع الصورة إلى رقع، ويعامل كل رقعة ككلمة في جملة.

## الفكرة بالرسم

```mermaid
flowchart LR
    I["صورة 8 × 8"] -->|"قص إلى رقع 2 × 2"| P["16 رقعة × 4 بكسلات"]
    P -->|"إسقاط خطي + موضع"| T["16 رمزًا + رمز CLS"]
    T --> E["كتل محول"]
    E -->|"CLS ← تصنيف"| O["10 أرقام"]
```

## الشرح

**من الصورة إلى رموز.** نقطع الصورة إلى رقع مربعة متساوية، ونسطّح كل رقعة إلى متجه، ونمرره في طبقة خطية فيصير رمزًا بعرض المحول. نضيف ترميز الموضع، لأن المحول لا يعرف ترتيب الرقع. ونضيف في البداية رمزًا خاصًا متعلَّمًا يسمى CLS، يجمع معلومات الصورة كلها عبر الانتباه، ومنه نصنّف.

**التحيز الاستقرائي.** الشبكة الالتفافية تفترض مسبقًا أن الجيران مهمون وأن النمط نفسه قد يظهر في أي مكان. هذه افتراضات صحيحة للصور، فتتعلم الشبكة من بيانات قليلة. المحول لا يفترضها، فعليه أن يتعلمها من البيانات. مع بيانات قليلة يخسر. ومع بيانات ضخمة، مئات الملايين من الصور، يتفوق، لأنه أكثر مرونة ويستطيع ربط أجزاء بعيدة من الصورة من أول طبقة.

**اليوم.** ViT وأحفاده أساس نماذج الرؤية الكبيرة، ومحرك الصور في نماذج اللغة والرؤية التي سنراها في الوحدة 14. والسبب أن الصورة صارت رموزًا مثل النص، فيعالجها المحول نفسه.

## احسبها بيدك

صورة 224 × 224 برقع 16 × 16: عدد الرقع $(224/16)^2 = 14^2 = 196$ رمزًا، وكل رقعة ملونة فيها $16 \times 16 \times 3 = 768$ رقمًا. صورة الأرقام 8 × 8 برقع 2 × 2: $(8/2)^2 = 16$ رمزًا، كل منها 4 أرقام، ومع CLS تصير السلسلة 17 رمزًا.

## جرّبها بالكود

```python
import torch
from torch import nn
from sklearn.datasets import load_digits

digits = load_digits()
X = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1) / 16
y = torch.tensor(digits.target)
order = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
train, test = order[:1400], order[1400:]

class ViT(nn.Module):
    def __init__(self, patch=2, width=32, depth=2, heads=4):
        super().__init__()
        self.patch = patch
        count = (8 // patch) ** 2
        self.embed = nn.Linear(patch * patch, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.randn(1, count + 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Linear(width, 10)
    def patches(self, x):
        p = self.patch
        return x.unfold(2, p, p).unfold(3, p, p).reshape(len(x), -1, p * p)
    def forward(self, x):
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), self.embed(self.patches(x))], dim=1) + self.position
        return self.head(self.blocks(tokens)[:, 0])           # التصنيف من رمز CLS

def cnn():
    return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64, 10))

def fit_and_test(model, examples, epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        shuffle = examples[torch.randperm(len(examples))]
        for i in range(0, len(shuffle), 64):
            batch = shuffle[i:i + 64]
            loss = nn.functional.cross_entropy(model(X[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return (model(X[test]).argmax(1) == y[test]).float().mean().item()

print("patches of one image:", tuple(ViT().patches(X[:1]).shape))
results = {}
for count, epochs in ((1400, 40), (200, 200)):
    for name, make in (("vit", ViT), ("cnn", cnn)):
        torch.manual_seed(0)
        model = make()
        results[name, count] = fit_and_test(model, train[:count], epochs)
        if count == 1400:
            print(f"{name}: {sum(p.numel() for p in model.parameters())} weights")
print("1400 examples: both above 93%:", min(results["vit", 1400], results["cnn", 1400]) > 0.93)
print("200 examples: cnn ahead of vit by more than 5 points:", results["cnn", 200] - results["vit", 200] > 0.05)
```

```text
patches of one image: (1, 16, 4)
vit: 18154 weights
cnn: 1898 weights
1400 examples: both above 93%: True
200 examples: cnn ahead of vit by more than 5 points: True
```

بكل البيانات تقارب النموذجان: على جهازنا ViT 96.5% والالتفافية 98.0%، مع أن ViT فيه أوزان أكثر بتسع مرات. وبمئتي مثال فقط هبط ViT إلى 81.9% وبقيت الالتفافية عند 92.7%. التحيز الاستقرائي يعوض نقص البيانات. لهذا تُدرّب نماذج ViT الحقيقية على مئات الملايين من الصور، ثم تُنقل إلى المهام الصغيرة كما رأينا في درس نقل التعلم.

## أخطاء شائعة

- **نسيان ترميز الموضع.** يصير ترتيب الرقع بلا معنى.
- **رقع لا تقسم الصورة بالتساوي.** صورة 30 × 30 برقع 16 لا تصلح.
- **تدريب ViT من الصفر على بيانات قليلة.** ابدأ من نموذج مدرب مسبقًا.
- **رقع صغيرة جدًا في صور كبيرة.** عدد الرموز يكبر، وكلفة الانتباه تكبر بمربعه.
- **ترتيب خاطئ في القص.** تحقق أن كل رقعة تحمل بكسلات متجاورة فعلًا.

## تمارين

**1.** كم رمزًا تعطي صورة 384 × 384 برقع 16 × 16؟

<details>
<summary>الحل</summary>

$(384/16)^2 = 24^2 = 576$ رمزًا.

</details>

**2.** إذا صغّرت الرقعة من 16 إلى 8 في الصورة نفسها، كم مرة تكبر كلفة الانتباه؟

<details>
<summary>الحل</summary>

عدد الرموز يتضاعف أربع مرات، والانتباه يكبر بمربع عدد الرموز: 16 مرة.

</details>

**3.** لماذا يحتاج ViT إلى بيانات أكثر من الشبكة الالتفافية؟

<details>
<summary>الحل</summary>

لأنه لا يفترض أهمية الجيران ولا تكرار الأنماط في كل مكان، فيتعلم هذه الحقائق من البيانات بدل أن تكون مبنية فيه.

</details>

## الخلاصة

- ViT يقطع الصورة إلى رقع ويعاملها كرموز.
- رمز CLS وترميز الموضع ثم كتل محول عادية.
- التحيز الاستقرائي يجعل الالتفافية أفضل مع بيانات قليلة.
- قسنا: بـ200 مثال، الالتفافية 92.7% وViT 81.9%.

## المراجع

1. Dosovitskiy et al. (2020)، [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
2. Touvron et al. (2020)، [Training data-efficient image transformers and distillation through attention](https://arxiv.org/abs/2012.12877)
3. Liu et al. (2022)، [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/08-vision-transformers.md) · [السابق: تجزئة الصور](../08-computer-vision/07-segmentation.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
