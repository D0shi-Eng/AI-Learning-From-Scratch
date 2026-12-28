<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/04-loss-functions.md) · [السابق: الطبقات والتمرير الأمامي](../06-neural-networks/03-layers-and-forward-pass.md) · [التالي: الانتشار العكسي خطوة بخطوة](../06-neural-networks/05-backpropagation.md)
<!-- /nav -->

# دوال الخسارة

## ماذا ستتعلم

- معنى «الخطأ» رياضيًا، وكيف يوجه التدريب.
- اختيار دالة الخسارة المناسبة للمهمة.
- كتابة Cross-Entropy بطريقة لا تنفجر.

## المشكلة

لا تستطيع الشبكة أن تحسن شيئًا لم يُكتب رقمًا. إذا قلت لها «كن أفضل» فلن يحدث شيء. دالة الخسارة تحول الرغبة إلى رقم واحد، والتدريب كله محاولة لتقليله. وإذا اخترت الرقم الخاطئ فسيقلله النموذج بإخلاص، وتحصل على نموذج ممتاز في الشيء الخاطئ.

## مثال من الحياة

تدرب على رمي السهام. مدرب يقول «أصبت» أو «أخطأت» فقط: لا تعرف في أي اتجاه تصحح. ومدرب يقول «أخطأت بخمسة سنتيمترات إلى اليمين»: تستطيع أن تتحسن مع كل رمية. لهذا لا ندرب على **الدقة** مباشرة: هي المدرب الأول. نحتاج إلى خسارة ناعمة تتغير قليلًا مع كل تغيير صغير.

## الفكرة بالرسم

```mermaid
flowchart RL
    Q{"ماذا تتوقع؟"} -->|"رقم"| M["MSE / MAE / Huber"]
    Q -->|"نعم أو لا"| B["Binary cross-entropy"]
    Q -->|"صنف من عدة أصناف"| C["Softmax + cross-entropy"]
    Q -->|"عدة وسوم معًا"| L["Binary cross-entropy لكل وسم"]
```

## الشرح

**للأرقام المستمرة:**

- **MSE** (متوسط مربع الخطأ): يعاقب الخطأ الكبير بشدة، ويتعلم النموذج معها توقع **المتوسط**.
- **MAE** (متوسط الخطأ المطلق): لا يتأثر كثيرًا بالقيم الشاذة، ويتعلم معه توقع **الوسيط**.
- **Huber**: مثل MSE قرب الصفر، ومثل MAE بعيدًا عنه. حل وسط عملي.

**للأصناف: Cross-Entropy.** يخرج النموذج رقمًا خامًا لكل صنف، ويسمى **Logit**. تحولها Softmax إلى احتمالات، ثم نأخذ سالب لوغاريتم احتمال الصنف الصحيح:

$$L = -\log \frac{e^{z_{\text{correct}}}}{\sum_j e^{z_j}}$$

إذا أعطى الصنف الصحيح احتمال 0.9 فالخسارة 0.105. وإذا أعطاه 0.01 فالخسارة 4.6. الثقة الخاطئة مكلفة جدًا.

وتدرجها بالنسبة إلى الأرقام الخام بسيط بشكل جميل: **الاحتمالات ناقص الجواب الصحيح**. لا توجد لوغاريتمات ولا قسمة. ستستخدمه بعد درسين.

**الخدعة العددية.** حساب $e^{1000}$ يعطي `inf`. لذلك نطرح أكبر رقم من كل الأرقام قبل الأس، ونحسب لوغاريتم Softmax مباشرة بدل أن نحسب الاحتمال ثم لوغاريتمه. وتفعل المكتبات ذلك داخليًا، ولهذا تطلب منك الأرقام الخام لا الاحتمالات.

**فحص مجاني.** قبل التدريب لا يعرف النموذج شيئًا، فيوزع الاحتمال بالتساوي تقريبًا على $k$ صنفًا، ويجب أن تكون الخسارة قريبة من $\ln k$. لعشرة أصناف: 2.30. إذا بدأت من 15 فهناك خطأ في البداية أو في الكود.

**الخسارة والمقياس شيئان.** ندرب على Cross-Entropy لأن لها تدرجًا، ونحكم بالدقة أو F1 لأن الناس يفهمونها. وقد ترتفع خسارة التحقق والدقة ثابتة: يعني ذلك أن النموذج أصبح أكثر ثقة في أخطائه.

## احسبها بيدك

الأرقام الخام $(2, 1, 0)$ والصنف الصحيح هو الأول. $e^2 \approx 7.39$ و$e^1 \approx 2.72$ و$e^0 = 1$، والمجموع 11.11. احتمال الأول $7.39/11.11 \approx 0.665$، والخسارة $-\ln 0.665 \approx 0.408$. والتدرج: $(0.665 - 1,\ 0.245,\ 0.090) = (-0.335,\ 0.245,\ 0.090)$. لاحظ أن مجموعه صفر: يرفع الصحيح ويخفض البقية.

## جرّبها بالكود

```python
import numpy as np

def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

def cross_entropy(z, target):
    logp = log_softmax(z)
    rows = np.arange(len(target))
    gradient = np.exp(logp)
    gradient[rows, target] -= 1
    return -logp[rows, target].mean(), gradient / len(target)

loss, gradient = cross_entropy(np.array([[2.0, 1, 0]]), np.array([0]))
print(f"by hand: loss={loss:.3f} gradient={gradient.round(3)}")

rng = np.random.default_rng(0)
z, target = rng.normal(size=(4, 10)), rng.integers(0, 10, 4)
_, gradient = cross_entropy(z, target)
nudged = z.copy(); nudged[1, 3] += 1e-6
print("gradient check:", np.isclose((cross_entropy(nudged, target)[0] - cross_entropy(z, target)[0]) / 1e-6, gradient[1, 3], atol=1e-5))

print("huge logits:", cross_entropy(np.array([[1000.0, 0.0]]), np.array([1]))[0])
print(f"knows nothing: {cross_entropy(np.zeros((1, 10)), np.array([3]))[0]:.3f}  ln(10)={np.log(10):.3f}")
```

```text
by hand: loss=0.408 gradient=[[-0.335  0.245  0.09 ]]
gradient check: True
huge logits: 1000.0
knows nothing: 2.303  ln(10)=2.303
```

والآن أثر القيمة الشاذة: ما الرقم الوحيد الذي يقلل كل خسارة على هذه الرواتب؟

```python
salaries = np.array([5.0, 6, 6, 7, 8, 100])
guesses = np.linspace(0, 100, 10_001)
errors = guesses[:, None] - salaries
huber = np.where(np.abs(errors) < 1, 0.5 * errors ** 2, np.abs(errors) - 0.5)
for name, losses in [("MSE", errors ** 2), ("MAE", np.abs(errors)), ("Huber", huber)]:
    total = losses.mean(axis=1)
    best = guesses[np.isclose(total, total.min(), rtol=1e-9)]
    print(f"{name:5} best guess from {best.min():.2f} to {best.max():.2f}")
```

```text
MSE   best guess from 22.00 to 22.00
MAE   best guess from 6.00 to 7.00
Huber best guess from 6.67 to 6.67
```

سحب راتب واحد توقع MSE إلى 22، وهو رقم لا يشبه أحدًا. وبقي MAE وHuber قرب معظم الناس.

## أخطاء شائعة

- **تمرير احتمالات إلى دالة تتوقع أرقامًا خامًا.** تُطبق Softmax مرتين ويصبح التعلم بطيئًا.
- **استخدام MSE للتصنيف.** يضعف التدرج عندما يكون النموذج مخطئًا وواثقًا.
- **استخدام Softmax عندما قد يكون أكثر من وسم صحيحًا.** استخدم sigmoid لكل وسم.
- **جمع الخسارة بدل متوسطها** ثم تغيير حجم الدفعة دون تغيير معدل التعلم.

## تمارين

**1.** أعطى نموذجان الصنف الصحيح احتمال 0.5 و0.25. احسب الخسارتين والفرق بينهما.

<details>
<summary>الحل</summary>

0.693 و1.386، والفرق 0.693. كل انخفاض للنصف يضيف $\ln 2$.

</details>

**2.** نموذج لغوي مفرداته 50,000. ما الخسارة المتوقعة قبل التدريب؟

<details>
<summary>الحل</summary>

$\ln 50000 \approx 10.82$.

</details>

**3.** مقال قد يكون «رياضة» و«اقتصاد» معًا. ما طبقة المخرج وما الخسارة؟

<details>
<summary>الحل</summary>

مخرج مستقل لكل وسم مع sigmoid، وBinary cross-entropy لكل منها، ثم نأخذ المتوسط.

</details>

## الخلاصة

- الخسارة رقم ناعم يوجه التدريب.
- MSE وMAE وHuber للأرقام، وCross-Entropy للأصناف.
- تدرج Cross-Entropy هو الاحتمالات ناقص الجواب.
- يجب أن تبدأ الخسارة قرب $\ln k$.

## المراجع

1. PyTorch، [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
2. Goodfellow et al.، [Deep Learning, chapter 6](https://www.deeplearningbook.org/contents/mlp.html)
3. Stanford CS231n، [Linear classification: Softmax classifier](https://cs231n.github.io/linear-classify/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/04-loss-functions.md) · [السابق: الطبقات والتمرير الأمامي](../06-neural-networks/03-layers-and-forward-pass.md) · [التالي: الانتشار العكسي خطوة بخطوة](../06-neural-networks/05-backpropagation.md)
<!-- /nav -->
