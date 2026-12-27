<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/05-transfer-learning.md) · [السابق: من LeNet إلى ResNet](../08-computer-vision/04-famous-architectures.md) · [التالي: كشف الأجسام](../08-computer-vision/06-object-detection.md)
<!-- /nav -->

# نقل التعلم

## ماذا ستتعلم

- نقل التعلم: البدء من نموذج تعلّم مهمة أخرى.
- التجميد مقابل الضبط الكامل، ومتى يفيد كل منهما.
- قياس الفائدة بعدل: عدة بذور ومتوسط وانحراف.

## المشكلة

عندك عشرون صورة لكل فئة في مشروعك، والشبكات تحتاج إلى آلاف. جمع الآلاف مكلف. لكن نماذج كثيرة دُرّبت على ملايين الصور، وتعلمت طبقاتها الأولى أشياء عامة: الحواف، والزوايا، والقوام. هل نستطيع أن نستعير ما تعلمته ونبني عليه بدل البدء من أوزان عشوائية؟ وكم يفيد ذلك فعلًا؟

## مثال من الحياة

طاهٍ محترف يتعلم مطبخًا جديدًا. لا يبدأ من الصفر: يعرف التقطيع والتحمير وضبط النار، ويحتاج فقط إلى تعلم التوابل والأطباق الجديدة. لكنه لو انتقل إلى النجارة، لن تفيده مهاراته كثيرًا. النقل يفيد بقدر تشابه المهمتين.

## الفكرة بالرسم

```mermaid
flowchart LR
    S["مهمة المصدر: كثير من البيانات"] --> F["طبقات السمات"]
    F --> H1["رأس المصدر"]
    F -.->|"ننسخها"| F2["طبقات السمات"]
    F2 --> H2["رأس جديد للمهمة الهدف"]
```

## الشرح

**الفكرة.** ندرب نموذجًا على مهمة فيها بيانات كثيرة، ثم ننسخ طبقاته ما عدا الأخيرة، ونضع فوقها طبقة جديدة للمهمة الجديدة. طريقتان: **التجميد**، فنثبت الطبقات المنقولة وندرب الطبقة الجديدة وحدها، وهو سريع ويحتاج إلى أمثلة قليلة جدًا. و**الضبط الكامل**، فندرب الكل بمعدل تعلم صغير، فتتكيف السمات مع المهمة الجديدة.

**في الواقع.** المكتبات توفر نماذج دُرّبت على ImageNet بملايين الصور وألف فئة، مثل ResNet وViT وConvNeXt. تحملها بسطر واحد، وتستبدل الطبقة الأخيرة، وتدرب على صورك. هذا يتطلب تنزيل أوزان بعشرات الميجابايتات، فنحاكي الفكرة هنا بنموذج صغير يعمل في ثوانٍ:

```python
# الطريقة المعتادة مع نموذج مدرب مسبقًا (تحتاج torchvision وتنزيل الأوزان)
# from torchvision.models import resnet18, ResNet18_Weights
# model = resnet18(weights=ResNet18_Weights.DEFAULT)
# model.fc = torch.nn.Linear(model.fc.in_features, number_of_classes)
```

**تجربتنا.** المصدر: تصنيف الأرقام العشرة على نصف الصور. الهدف: مهمة جديدة على النصف الآخر، وهي باقي قسمة الرقم على 3، أي ثلاث فئات تجمع أرقامًا لا تشبه بعضها. المهمة تحتاج إلى معرفة الرقم أولًا، وهذا ما تعلمه المصدر. نقارن ثلاث طرق بعدد قليل من الأمثلة المعنونة، ونكرر كل تجربة بعشر بذور، لأن نتيجة بذرة واحدة بأمثلة قليلة تتذبذب كثيرًا.

## احسبها بيدك

بثلاثة أمثلة لكل رقم، أي 30 مثالًا، وعشر بذور، قسنا هذه المتوسطات: من الصفر 0.798، والتجميد 0.782، والضبط الكامل 0.832. الانحراف المعياري للبذور نحو 0.03، فالخطأ المعياري للمتوسط $0.03 / \sqrt{10} \approx 0.009$. فرق الضبط عن البدء من الصفر 0.034، أي نحو ثلاثة أضعاف هذا الخطأ تقريبًا، وهو فرق حقيقي لكنه متواضع.

## جرّبها بالكود

```python
import copy, statistics
import torch
from torch import nn
from sklearn.datasets import load_digits

digits = load_digits()
X = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1) / 16
y = torch.tensor(digits.target)
order = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
source, target = order[:900], order[900:]

def features():
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())

def fit(model, images, labels, epochs, lr=1e-3):
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(epochs):
        shuffle = torch.randperm(len(images))
        for i in range(0, len(images), 32):
            batch = shuffle[i:i + 32]
            loss = nn.functional.cross_entropy(model(images[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

torch.manual_seed(0)
pretrained = nn.Sequential(features(), nn.Linear(64, 10))
fit(pretrained, X[source], y[source], 30)
remainder = y % 3                                   # المهمة الجديدة: باقي القسمة على 3

for shots in (3, 10):
    scores = {"scratch": [], "frozen": [], "fine-tuned": []}
    for seed in range(10):
        g = torch.Generator().manual_seed(seed)
        picked = torch.cat([target[y[target] == d][torch.randperm(int((y[target] == d).sum()), generator=g)[:shots]] for d in range(10)])
        held_out = target[~torch.isin(target, picked)]
        for method in scores:
            torch.manual_seed(seed)
            body = features() if method == "scratch" else copy.deepcopy(pretrained[0])
            if method == "frozen":
                body.requires_grad_(False)
            model = nn.Sequential(body, nn.Linear(64, 3))
            fit(model, X[picked], remainder[picked], 100)
            with torch.no_grad():
                scores[method].append((model(X[held_out]).argmax(1) == remainder[held_out]).float().mean().item())
    means = {m: statistics.mean(s) for m, s in scores.items()}
    print(f"{shots} labels per digit: fine-tuned beats scratch: {means['fine-tuned'] > means['scratch']}, "
          f"fine-tuned beats frozen: {means['fine-tuned'] > means['frozen']}")
```

```text
3 labels per digit: fine-tuned beats scratch: True, fine-tuned beats frozen: True
10 labels per digit: fine-tuned beats scratch: True, fine-tuned beats frozen: True
```

الضبط الكامل تفوق في الحالتين: على جهازنا 0.832 مقابل 0.798 بثلاثة أمثلة لكل رقم، و0.905 مقابل 0.882 بعشرة. أما التجميد فكان أسوأ من البدء من الصفر هنا (0.782 و0.847)، لأن سمات المصدر تخصصت في تمييز الأرقام العشرة، والطبقة الأخيرة وحدها لا تكفي لإعادة تجميعها. والفائدة هنا متواضعة لأن نموذجنا صغير والمصدر 900 صورة فقط. مع نموذج دُرّب على ملايين الصور يكون الفرق أكبر بكثير، خاصة حين تكون أمثلتك قليلة جدًا.

## أخطاء شائعة

- **الحكم من بذرة واحدة.** بأمثلة قليلة، الفرق بين بذرتين قد يفوق الفرق بين الطرق.
- **معدل تعلم كبير في الضبط الكامل.** يمحو ما تعلمه النموذج المسبق.
- **تطبيع مختلف عن تطبيع النموذج المسبق.** استخدم المتوسطات نفسها التي دُرّب بها.
- **النقل من مجال بعيد جدًا.** صور طبية بالأشعة تختلف كثيرًا عن صور ImageNet.
- **تجميد طبقات تطبيع الدفعات بالخطأ أو تركها تتعلم بأمثلة قليلة جدًا.**

## تمارين

**1.** متى تختار التجميد بدل الضبط الكامل؟

<details>
<summary>الحل</summary>

حين تكون الأمثلة قليلة جدًا والمهمتان متشابهتين، أو حين يكون الحساب محدودًا: التجميد يدرب طبقة واحدة فقط.

</details>

**2.** كم معاملًا تدرب في التجميد في تجربتنا؟

<details>
<summary>الحل</summary>

الطبقة الأخيرة فقط: $64 \times 3 + 3 = 195$.

</details>

**3.** الانحراف بين البذور 0.03 وعدد البذور 10. هل فرق 0.01 بين طريقتين مقنع؟

<details>
<summary>الحل</summary>

لا، الخطأ المعياري لكل متوسط نحو 0.009، فالفرق 0.01 ضمن التذبذب. تحتاج إلى بذور أكثر أو مقارنة مزدوجة.

</details>

## الخلاصة

- نقل التعلم يبدأ من سمات تعلمها نموذج على مهمة أخرى.
- التجميد يدرب الرأس وحده، والضبط الكامل يكيّف كل شيء بمعدل صغير.
- في تجربتنا: الضبط الكامل أفضل من البدء من الصفر بفرق متواضع، والتجميد أسوأ.
- قس بعدة بذور، فالأمثلة القليلة تجعل النتائج متذبذبة.

## المراجع

1. Yosinski et al. (2014)، [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792)
2. Kornblith, Shlens & Le (2019)، [Do Better ImageNet Models Transfer Better?](https://arxiv.org/abs/1805.08974)
3. Deng et al. (2009)، [ImageNet: A Large-Scale Hierarchical Image Database](https://doi.org/10.1109/CVPR.2009.5206848)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/05-transfer-learning.md) · [السابق: من LeNet إلى ResNet](../08-computer-vision/04-famous-architectures.md) · [التالي: كشف الأجسام](../08-computer-vision/06-object-detection.md)
<!-- /nav -->
