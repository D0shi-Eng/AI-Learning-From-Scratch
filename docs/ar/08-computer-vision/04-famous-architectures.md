<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/04-famous-architectures.md) · [السابق: الشبكات الالتفافية](../08-computer-vision/03-cnn.md) · [التالي: نقل التعلم](../08-computer-vision/05-transfer-learning.md)
<!-- /nav -->

# من LeNet إلى ResNet

## ماذا ستتعلم

- المحطات الكبرى: LeNet وAlexNet وVGG وResNet.
- مشكلة الشبكات العميقة: تلاشي التدرج.
- الاتصال المتبقي (residual) وكيف حل المشكلة، بتجربة حقيقية.

## المشكلة

إذا كانت الطبقات الأعمق ترى أنماطًا أعقد، فلماذا لا نضع مئة طبقة؟ حاول الباحثون ذلك قبل 2015، فوجدوا أمرًا غريبًا: الشبكة الأعمق صارت أسوأ، حتى على بيانات التدريب نفسها. المشكلة لم تكن الحفظ، بل أن الشبكة لا تتعلم أصلًا. حل هذه المشكلة بفكرة بسيطة جدًا غيّر التعلم العميق كله، ونراه اليوم في كل محول.

## مثال من الحياة

لعبة الهاتف: رسالة تنتقل همسًا عبر عشرين شخصًا، فتصل مشوهة تمامًا. لو أعطيت كل شخص الرسالة الأصلية مكتوبة، وطلبت منه أن يضيف عليها ملاحظته فقط، لوصلت الرسالة سليمة مهما طال الطريق. الاتصال المتبقي هو هذه الورقة المكتوبة.

## الفكرة بالرسم

```mermaid
flowchart TB
    X["x"] --> F["التفاف ثم ReLU"]
    F --> P(("+"))
    X -->|"الطريق المختصر"| P
    P --> Y["x + F(x)"]
```

## الشرح

**المحطات.** LeNet (1998): خمس طبقات قرأت الشيكات البنكية. AlexNet (2012): ثماني طبقات على بطاقتين رسوميتين، فازت بمسابقة ImageNet بفارق كبير وأطلقت موجة التعلم العميق. VGG (2014): فكرة بسيطة، مرشحات 3 × 3 فقط مكدسة حتى 19 طبقة. ResNet (2015): 152 طبقة بفضل الاتصال المتبقي، وتفوقت على البشر في تصنيف ImageNet.

**تلاشي التدرج.** في الانتشار الخلفي، يُضرب التدرج في مشتقة كل طبقة وهو عائد. إذا كانت هذه المشتقات أصغر من واحد، يتضاءل التدرج أُسيًا: بعد عشرين طبقة، $0.5^{20}$ أقل من واحد على مليون. الطبقات الأولى لا تتحرك، فتبقى عشوائية، والشبكة لا تتعلم.

**الاتصال المتبقي.** بدل أن تحسب الطبقة $F(x)$، تحسب $x + F(x)$: تضيف تعديلًا على مدخلها. في الانتشار الخلفي، مشتقة $x + F(x)$ هي $1 + F'(x)$، فالواحد يمرر التدرج كاملًا عبر الطريق المختصر مهما صغر $F'$. والطبقة التي لا تفيد تتعلم $F(x) \approx 0$ فتصبح ممرًا. هذه الفكرة في كل كتلة محول تقريبًا.

**التجربة.** نبني أربع شبكات على الأرقام: عمق 2 وعمق 20، كل منهما عادية ومتبقية، بالحجم والتدريب نفسيهما. نقيس قوة التدرج الواصل إلى الطبقة الأولى قبل التدريب، والدقة بعده.

## احسبها بيدك

عشرون طبقة، كل منها تضرب التدرج في 0.4: الواصل للطبقة الأولى $0.4^{20} = 1.1 \times 10^{-8}$ من الأصل. مع الاتصال المتبقي، كل طبقة تضرب في $1 + 0.4$ في أسوأ الأحوال لا تقل عن واحد إذا كان $F'$ موجبًا، والطريق المختصر وحده يمرر $1^{20} = 1$.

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

class Block(nn.Module):
    def __init__(self, channels, residual):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.residual = residual
    def forward(self, x):
        h = torch.relu(self.conv(x))
        return x + h if self.residual else h          # الفرق الوحيد بين الشبكتين

def network(depth, residual):
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), *[Block(16, residual) for _ in range(depth)],
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10))

def fit(model, epochs=15):
    torch.manual_seed(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        shuffle = torch.randperm(len(train))
        for i in range(0, len(train), 64):
            batch = train[shuffle[i:i + 64]]
            loss = nn.functional.cross_entropy(model(X[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

results = {}
for depth in (2, 20):
    for residual in (False, True):
        torch.manual_seed(0)
        model = network(depth, residual)
        nn.functional.cross_entropy(model(X[train[:256]]), y[train[:256]]).backward()
        gradient = model[0].weight.grad.norm().item()
        fit(model)
        with torch.no_grad():
            accuracy = (model(X[test]).argmax(1) == y[test]).float().mean().item()
        results[depth, residual] = (gradient, accuracy)

print("plain depth 20: first-layer gradient below 1e-6:", results[20, False][0] < 1e-6)
print("plain depth 20: accuracy below 20% (does not learn):", results[20, False][1] < 0.2)
print("residual depth 20: first-layer gradient above 0.1:", results[20, True][0] > 0.1)
print("residual depth 20: accuracy above 85%:", results[20, True][1] > 0.85)
print("residual depth 20 beats both depth-2 networks:", results[20, True][1] > max(results[2, False][1], results[2, True][1]))
```

```text
plain depth 20: first-layer gradient below 1e-6: True
plain depth 20: accuracy below 20% (does not learn): True
residual depth 20: first-layer gradient above 0.1: True
residual depth 20: accuracy above 85%: True
residual depth 20 beats both depth-2 networks: True
```

على جهازنا: الشبكة العادية بعمق 20 وصلها تدرج قدره $7.7 \times 10^{-11}$ فقط، وبقيت دقتها 7.8%، أسوأ من التخمين العشوائي (10%). الشبكة المتبقية بالعمق نفسه وصلها تدرج 9.0 ووصلت إلى 93.7%، متفوقة على شبكتي العمق 2 (74.1% و72.8%). الفرق الوحيد سطر واحد: `x + h`.

## أخطاء شائعة

- **تعميق شبكة عادية وانتظار تحسن.** قد تتوقف عن التعلم تمامًا.
- **اتصال متبقي بأبعاد مختلفة.** $x$ و$F(x)$ يجب أن يتطابقا في الشكل، وإلا استخدم التفاف 1 × 1 على الطريق المختصر.
- **الخلط بين تلاشي التدرج والإفراط في التخصيص.** الأول فشل على التدريب نفسه.
- **تقليد AlexNet أو VGG في مشروع جديد.** ابدأ بـResNet أو أحدث.
- **إهمال تطبيع الدفعات في الشبكات العميقة الحقيقية.** ResNet تستخدمه في كل كتلة.

## تمارين

**1.** ما مشتقة $y = x + F(x)$ بالنسبة لـ$x$ إذا كانت $F'(x) = 0.01$؟

<details>
<summary>الحل</summary>

$1 + 0.01 = 1.01$: التدرج يمر شبه كامل.

</details>

**2.** لماذا كانت دقة الشبكة العادية العميقة أقل من التخمين العشوائي؟

<details>
<summary>الحل</summary>

لأنها لم تتعلم وتنبأت بفئة واحدة تقريبًا لكل الصور، ونسبة تلك الفئة في الاختبار نحو 8%.

</details>

**3.** في أي جزء من المحول تجد الاتصال المتبقي؟

<details>
<summary>الحل</summary>

حول الانتباه وحول الشبكة الأمامية في كل كتلة: $x + \text{Attention}(x)$ ثم $x + \text{MLP}(x)$.

</details>

## الخلاصة

- LeNet ثم AlexNet ثم VGG ثم ResNet: كل محطة أعمق.
- التدرج يتلاشى أسيًا في الشبكات العادية العميقة.
- الاتصال المتبقي $x + F(x)$ يمرر التدرج كاملًا.
- قسنا: عمق 20 عادي 7.8%، ومتبقٍ 93.7%.

## المراجع

1. Krizhevsky, Sutskever & Hinton (2012)، [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
2. Simonyan & Zisserman (2014)، [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556)
3. He et al. (2015)، [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
4. Ioffe & Szegedy (2015)، [Batch Normalization](https://arxiv.org/abs/1502.03167)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/08-computer-vision/04-famous-architectures.md) · [السابق: الشبكات الالتفافية](../08-computer-vision/03-cnn.md) · [التالي: نقل التعلم](../08-computer-vision/05-transfer-learning.md)
<!-- /nav -->
