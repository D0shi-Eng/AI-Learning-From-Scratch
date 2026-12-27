<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/03-cnn.md) · [السابق: الالتفاف والمرشحات](../08-computer-vision/02-convolutions.md) · [التالي: من LeNet إلى ResNet](../08-computer-vision/04-famous-architectures.md)
<!-- /nav -->

# الشبكات الالتفافية

## ماذا ستتعلم

- بناء شبكة التفافية: التفاف، ثم ReLU، ثم تجميع، ثم طبقة تصنيف.
- مقارنتها بشبكة عادية بعدد الأوزان والدقة.
- لماذا تتحمل الإزاحة أفضل.

## المشكلة

عرفنا أن المرشح يكشف نمطًا بسيطًا مثل الحافة. لكن الرقم 7 ليس حافة واحدة: هو خط أفقي في الأعلى يلتقي بخط مائل. نحتاج إلى طبقات: الأولى تكشف الحواف، والثانية تجمع الحواف في زوايا وخطوط، والأخيرة تقرر أي رقم هذا. وكل ذلك تتعلمه الشبكة من الأمثلة.

## مثال من الحياة

محقق يجمع الأدلة: أولًا آثار أقدام متفرقة، ثم يربطها في مسار، ثم يستنتج من المسار إلى أين ذهب الشخص. كل مرحلة تبني على ما قبلها، وكل مرحلة تنظر إلى صورة أوسع.

## الفكرة بالرسم

```mermaid
flowchart LR
    I["1 × 8 × 8"] -->|"التفاف 3×3، 8 مرشحات"| A["8 × 8 × 8"]
    A -->|"تجميع 2×2"| B["8 × 4 × 4"]
    B -->|"التفاف 3×3، 16"| C["16 × 4 × 4"]
    C -->|"تجميع 2×2"| D["16 × 2 × 2"]
    D -->|"تسطيح وخطي"| O["10 أرقام"]
```

## الشرح

**الطبقات.** طبقة الالتفاف تحمل عدة مرشحات، وكل مرشح يخرج قناة. بعدها ReLU يحذف القيم السالبة. ثم التجميع الأقصى (max pooling): يأخذ أكبر قيمة في كل مربع 2 × 2، فيصغر الحجم إلى النصف ويبقي أقوى استجابة. نكرر هذا مرتين أو أكثر، ثم نسطّح الناتج ونمرره في طبقة خطية تعطي درجة لكل فئة.

**مجال الرؤية.** عصبون في الطبقة الأولى يرى 3 × 3 بكسلات. بعد التجميع والطبقة الثانية، يرى عصبون واحد منطقة أوسع من الصورة الأصلية. كلما تعمقنا، رأت العصبونات أجزاء أكبر، وكشفت أنماطًا أعقد. هذا يحاكي ما وجده العلماء في القشرة البصرية.

**المقارنة.** ندرب على 1400 صورة أرقام ونختبر على 397 لم ترها الشبكة: شبكة عادية بطبقة مخفية من 64 عصبونًا، وشبكة التفافية صغيرة. ثم نختبر الاثنتين على صور الاختبار نفسها مزاحة بكسلًا واحدًا إلى اليمين، وهو اختبار لم تتدرب عليه أي منهما.

## احسبها بيدك

أوزان الشبكة الالتفافية: الطبقة الأولى $8 \times 1 \times 3 \times 3 + 8 = 80$، والثانية $16 \times 8 \times 3 \times 3 + 16 = 1168$، والتصنيف $16 \times 2 \times 2 \times 10 + 10 = 650$. المجموع 1898. والشبكة العادية: $64 \times 64 + 64 = 4160$، ثم $64 \times 10 + 10 = 650$، المجموع 4810. والتجميع الأقصى على المربع $[1, 5; 3, 2]$ يعطي 5.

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

def fit(model, epochs=30):
    torch.manual_seed(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        shuffle = torch.randperm(len(train))
        for i in range(0, len(train), 64):
            batch = train[shuffle[i:i + 64]]
            loss = nn.functional.cross_entropy(model(X[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model

def accuracy(model, images):
    with torch.no_grad():
        return (model(images).argmax(1) == y[test]).float().mean().item()

torch.manual_seed(0)
dense = fit(nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10)))
torch.manual_seed(0)
cnn = fit(nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(16 * 2 * 2, 10)))

shifted = torch.roll(X[test], shifts=1, dims=3)      # إزاحة بكسل واحد يمينًا
for name, model in (("dense", dense), ("cnn", cnn)):
    print(f"{name}: {sum(p.numel() for p in model.parameters())} weights")
print("both above 95% on the test set:", min(accuracy(dense, X[test]), accuracy(cnn, X[test])) > 0.95)
print("cnn more accurate with fewer weights:", accuracy(cnn, X[test]) > accuracy(dense, X[test]))
print("cnn keeps more accuracy on shifted digits:", accuracy(cnn, shifted) > accuracy(dense, shifted) + 0.1)
print("max pool of [[1, 5], [3, 2]]:", nn.functional.max_pool2d(torch.tensor([[[[1., 5.], [3., 2.]]]]), 2).item())
```

```text
dense: 4810 weights
cnn: 1898 weights
both above 95% on the test set: True
cnn more accurate with fewer weights: True
cnn keeps more accuracy on shifted digits: True
max pool of [[1, 5], [3, 2]]: 5.0
```

الشبكة الالتفافية أدق بأقل من نصف الأوزان. على جهازنا: العادية 97.0% والالتفافية 98.7% على الاختبار. وعند الإزاحة بكسلًا واحدًا هبطت العادية إلى 52.6% والالتفافية إلى 71.5% فقط. الإزاحة لم تزل مشكلة في 8 × 8، لأن بكسلًا واحدًا هنا يعادل 12% من الصورة، لكن الالتفافية أصمد بكثير. الأرقام الدقيقة تتغير قليلًا بين المعالجات، لذلك يطبع الكود أحكامًا.

## أخطاء شائعة

- **حساب حجم الطبقة الخطية بالخطأ.** احسب الحجم بعد كل تجميع، أو مرر صورة تجريبية واطبع الشكل.
- **تجميع كثير في صور صغيرة.** صورة 8 × 8 تحتمل تجميعين فقط.
- **نسيان ReLU بين الطبقات.** طبقات خطية متتالية تساوي طبقة واحدة.
- **الحكم على الدقة من بيانات التدريب.** كلتا الشبكتين وصلت إلى 100% على التدريب.
- **ظن أن الالتفاف يتحمل الإزاحة تمامًا.** يتحملها أفضل لا تمامًا.

## تمارين

**1.** ما حجم الناتج بعد التفاف 3 × 3 بحشو 1 ثم تجميع 2 × 2 لصورة 28 × 28؟

<details>
<summary>الحل</summary>

الالتفاف يبقي 28، والتجميع ينصّف إلى 14.

</details>

**2.** أضفت طبقة التفاف ثالثة بـ32 مرشحًا 3 × 3 بعد طبقة الـ16. كم وزنًا تضيف؟

<details>
<summary>الحل</summary>

$32 \times 16 \times 3 \times 3 + 32 = 4640$.

</details>

**3.** لماذا هبطت الشبكة العادية أكثر عند الإزاحة؟

<details>
<summary>الحل</summary>

لأن كل وزن فيها مربوط ببكسل محدد، فالإزاحة تضع كل جزء من الرقم أمام أوزان لم تتعلمه. أما المرشح فينزلق، فيجد النمط في موضعه الجديد.

</details>

## الخلاصة

- الشبكة الالتفافية: التفاف ثم ReLU ثم تجميع، مكررة، ثم تصنيف.
- الطبقات العميقة ترى أجزاء أوسع وأنماطًا أعقد.
- على الأرقام: أدق بأقل من نصف الأوزان، وأصمد عند الإزاحة.
- التجميع يصغر الحجم ويبقي أقوى استجابة.

## المراجع

1. LeCun et al. (1998)، [Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791)
2. Hubel & Wiesel (1962)، [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex](https://doi.org/10.1113/jphysiol.1962.sp006837)
3. Zeiler & Fergus (2013)، [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/03-cnn.md) · [السابق: الالتفاف والمرشحات](../08-computer-vision/02-convolutions.md) · [التالي: من LeNet إلى ResNet](../08-computer-vision/04-famous-architectures.md)
<!-- /nav -->
