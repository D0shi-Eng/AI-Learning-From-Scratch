<!-- nav -->
[الفهرس](README.md) · [English](../../en/24-safety/04-adversarial-examples.md) · [السابق: Prompt Injection](../24-safety/03-prompt-injection.md) · [التالي: تفسير النماذج](../24-safety/05-interpretability.md)
<!-- /nav -->

# الأمثلة العدائية

## ماذا ستتعلم

- ما هو المثال العدائي: تغيير صغير جدًا في المدخل يقلب قرار النموذج.
- هجوم FGSM: خطوة واحدة في اتجاه إشارة التدرج، وكيف ننفذه في سطرين.
- التدريب العدائي: يرفع المتانة، وثمنه في الدقة على المدخلات النظيفة، بقياس.

## المشكلة

نموذج يقرأ إشارات المرور في سيارة ذاتية القيادة، دقته 99%. وضع شخص ملصقات صغيرة على إشارة «قف»، لا تلفت نظر الإنسان. فقرأها النموذج «السرعة 45». النماذج العميقة ترى العالم بطريقة مختلفة عنا: تغييرات لا نلاحظها قد تقلب قرارها تمامًا. وإذا كان المهاجم يعرف النموذج، يستطيع حساب أصغر تغيير يخدعه بالضبط.

## مثال من الحياة

الخداع البصري عند الإنسان: خطان متساويان يبدوان مختلفين بسبب أسهم على طرفيهما. الدماغ له طرق مختصرة، والخداع يستغلها. النماذج لها طرق مختصرة أيضًا، لكنها مختلفة عن طرقنا، فخداعها يبدو لنا غير مرئي. والفرق: المهاجم يستطيع البحث آليًا عن الخداع الأمثل لكل صورة.

## الفكرة بالرسم

```mermaid
flowchart LR
    X["صورة: 7 (ثقة 98%)"] --> P["+ ε × إشارة التدرج"]
    P --> XA["تبدو 7 للإنسان"]
    XA --> M["النموذج: 3"]
```

## الشرح

**لماذا يحدث.** التدرج يخبرنا كيف نغير المدخل لنقلل الخسارة؛ هذا ما يفعله التدريب مع الأوزان. المهاجم يفعل العكس مع المدخل: يغيره في اتجاه يزيد الخسارة. وفي مدخل له أبعاد كثيرة (صورة فيها آلاف البكسلات)، تغيير صغير جدًا في كل بكسل يتجمع إلى تغيير كبير في ناتج النموذج. لهذا، كلما زادت الأبعاد، صار الهجوم أسهل.

**FGSM.** «طريقة إشارة التدرج السريعة»: نحسب تدرج الخسارة بالنسبة للمدخل، ونأخذ إشارته فقط (+1 أو −1 لكل بكسل)، ونضربها في $\varepsilon$ صغير، ونضيفها: $x' = x + \varepsilon \cdot \text{sign}(\nabla_x L)$. كل بكسل يتغير بـ$\varepsilon$ على الأكثر، فالتغيير محدود ولا يكاد يُرى. خطوة واحدة فقط، ومع ذلك تخدع نماذج كثيرة. والهجمات الأقوى، مثل PGD، تكرر خطوات صغيرة.

**التدريب العدائي.** أبسط دفاع فعال: أثناء التدريب، نولد أمثلة عدائية من كل دفعة، وندرب النموذج عليها مع تسمياتها الصحيحة. النموذج يتعلم ألا يتأثر بهذه التغييرات. الثمن: تدريب أبطأ، وغالبًا انخفاض صغير في الدقة على المدخلات النظيفة. ولا يحمي إلا من نوع الهجوم وحجمه الذي تدرب عليه. لا يوجد نموذج محصن تمامًا؛ المتانة تُقاس لكل حجم هجوم.

## احسبها بيدك

نموذج خطي: الدرجة $s = w \cdot x$، والأوزان $w = [2, -1, 0.5]$، والمدخل $x = [0.3, 0.4, 0.2]$. الدرجة $0.6 - 0.4 + 0.1 = 0.3$، موجبة: الفئة 1. المهاجم يريد خفضها، فيتحرك عكس إشارة $w$: $x' = x - 0.1 \cdot \text{sign}(w) = [0.2, 0.5, 0.1]$. الدرجة الجديدة $0.4 - 0.5 + 0.05 = -0.05$: الفئة 0. كل ميزة تغيرت بـ0.1 فقط، والدرجة انخفضت بـ$0.1 \times (2 + 1 + 0.5) = 0.35$.

## جرّبها بالكود

```python
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)
digits = load_digits()
x = torch.tensor(digits.data / 16, dtype=torch.float32)               # البكسلات بين 0 و1
y = torch.tensor(digits.target)
order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
train, test = order[:1400], order[1400:]

w = np.array([2, -1, 0.5])
x0 = np.array([0.3, 0.4, 0.2])
print(f"by hand: score {w @ x0:.2f} -> {w @ (x0 - 0.1 * np.sign(w)):.2f}")

def fgsm(model, inputs, labels, epsilon):
    inputs = inputs.clone().requires_grad_(True)
    nn.functional.cross_entropy(model(inputs), labels).backward()
    return (inputs + epsilon * inputs.grad.sign()).clamp(0, 1).detach()   # خطوة واحدة في اتجاه زيادة الخسارة

def train_model(adversarial_epsilon=0.0):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(60):
        for batch in train.split(100):
            inputs, labels = x[batch], y[batch]
            if adversarial_epsilon:
                inputs = torch.cat([inputs, fgsm(model, inputs, labels, adversarial_epsilon)])   # أضف أمثلة عدائية بتسمياتها الصحيحة
                labels = torch.cat([labels, labels])
            optimiser.zero_grad()
            nn.functional.cross_entropy(model(inputs), labels).backward()
            optimiser.step()
    return model

def accuracy(model, inputs):
    with torch.no_grad():
        return (model(inputs).argmax(1) == y[test]).float().mean().item()

normal, robust = train_model(), train_model(adversarial_epsilon=0.1)
table = {}
for epsilon in (0.0, 0.05, 0.1, 0.2):
    table[epsilon] = [accuracy(m, fgsm(m, x[test], y[test], epsilon) if epsilon else x[test]) for m in (normal, robust)]
# أحكام لا أرقام: إشارة التدرج قرب الصفر تتغير مع ترتيب الجمع العشري بين الأجهزة
print("clean accuracy above 0.95 for both models:", all(a > 0.95 for a in table[0.0]))
print("epsilon 0.1: normal model below 0.5, adversarially trained above 0.75:", table[0.1][0] < 0.5 < 0.75 < table[0.1][1])
print("adversarially trained more accurate at every attack size:", all(r > n for n, r in list(table.values())[1:]))
print("epsilon 0.2, twice the training size: both below 0.5:", max(table[0.2]) < 0.5)

attacked = fgsm(normal, x[test], y[test], 0.1)
with torch.no_grad():
    flipped = (normal(x[test]).argmax(1) == y[test]) & (normal(attacked).argmax(1) != y[test])
print(f"correct images flipped by a nudge of at most {(attacked - x[test]).abs().max():.2f} per pixel: more than half: {flipped.float().mean() > 0.5}")
```

```text
by hand: score 0.30 -> -0.05
clean accuracy above 0.95 for both models: True
epsilon 0.1: normal model below 0.5, adversarially trained above 0.75: True
adversarially trained more accurate at every attack size: True
epsilon 0.2, twice the training size: both below 0.5: True
correct images flipped by a nudge of at most 0.10 per pixel: more than half: True
```

الحساب اليدوي مطابق. والنموذج العادي، الممتاز على الصور النظيفة، ينهار أمام FGSM: تغيير كل بكسل بـ10% فقط يسقط دقته تحت النصف (نحو 0.4 في تشغيلنا)، و20% يسقطها أكثر. والنموذج المدرب عدائيًا بقي فوق 0.95 على الصور النظيفة، وصمد أفضل بكثير أمام الهجوم بالحجم الذي تدرب عليه (نحو 0.8). لكن لاحظ أنه يضعف أيضًا عند حجم أكبر مما تدرب عليه: المتانة محدودة بما رآه. وأكثر من نصف الصور التي كان يصيبها انقلب قراره فيها بتغيير لا يتجاوز 0.1 في أي بكسل. ولاحظ أننا نطبع أحكامًا لا أرقامًا: إشارة تدرج قريب من الصفر قد تنقلب مع اختلاف ترتيب الجمع العشري بين الأجهزة، فتتغير صورة أو صورتان.

## أخطاء شائعة

- **الحكم على النموذج بالدقة النظيفة فقط.** قس المتانة لكل حجم هجوم.
- **ادعاء الحماية من كل الهجمات.** التدريب العدائي يحمي مما تدرب عليه.
- **اختبار الدفاع بهجوم ضعيف فقط.** جرب هجمات متكررة مثل PGD.
- **إخفاء التدرج واعتباره دفاعًا.** المهاجم يقرّب التدرج بطرق أخرى.
- **تجاهل الهجمات في العالم الحقيقي.** ملصقات مطبوعة وأصوات تعمل أيضًا.

## تمارين

**1.** نموذج خطي أوزانه $[1, 1, 1, 1]$، والهجوم يغير كل ميزة بـ0.05 عكس الإشارة. كم تنخفض الدرجة؟

<details>
<summary>الحل</summary>

$0.05 \times 4 = 0.2$.

</details>

**2.** لماذا الصور الكبيرة أسهل في الهجوم من المدخلات القليلة الأبعاد؟

<details>
<summary>الحل</summary>

لأن التغييرات الصغيرة في كل بكسل تتجمع؛ أبعاد أكثر تعني أثرًا كليًا أكبر بنفس التغيير لكل بكسل.

</details>

**3.** لماذا نقص المدخل المهاجَم إلى المدى [0, 1]؟

<details>
<summary>الحل</summary>

كي يبقى صورة صالحة؛ البكسل خارج هذا المدى لا يمكن عرضه أو طباعته.

</details>

## الخلاصة

- المثال العدائي: تغيير صغير محسوب يقلب القرار.
- FGSM: خطوة واحدة في اتجاه إشارة تدرج الخسارة.
- قسنا: النموذج العادي انهار، والمدرب عدائيًا صمد وبقي دقيقًا على الصور النظيفة.
- المتانة محدودة بحجم الهجوم الذي تدرب عليه.

## المراجع

1. Szegedy et al. (2013)، [Intriguing properties of neural networks](https://arxiv.org/abs/1312.6199)
2. Goodfellow, Shlens & Szegedy (2014)، [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572)
3. Madry et al. (2017)، [Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/24-safety/04-adversarial-examples.md) · [السابق: Prompt Injection](../24-safety/03-prompt-injection.md) · [التالي: تفسير النماذج](../24-safety/05-interpretability.md)
<!-- /nav -->
