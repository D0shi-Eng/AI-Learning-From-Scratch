<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/10-debugging-training.md) · [السابق: Dropout وتقنيات منع الحفظ](../06-neural-networks/09-regularisation.md) · [التالي: الموترات](../07-pytorch/01-tensors.md)
<!-- /nav -->

# تشخيص تدريب لا يعمل

## ماذا ستتعلم

- إجراء ثابت لاكتشاف سبب فشل التدريب.
- قراءة منحنى الخسارة كما يقرأ الطبيب التخطيط.
- خمسة فحوص تمسك معظم الأخطاء قبل التدريب الطويل.

## المشكلة

الشبكات العصبية تفشل **بصمت**. إذا أخطأت في برنامج عادي توقف وأعطاك رسالة. أما هنا فقد تعكس الأجوبة، أو تنسى تنشيطًا، أو تخلط الصفوف، ويستمر التدريب ساعات وينتهي بنموذج دقته 71% بدل 94%. لن يخبرك أحد أن هناك خطأ. لذلك تحتاج إلى طريقة، لا إلى حدس.

## مثال من الحياة

سيارة لا تعمل. الميكانيكي الجيد لا يغير المحرك أولًا. يفحص البنزين، ثم البطارية، ثم الشرارة: من الأرخص والأكثر شيوعًا إلى الأغلى. ويغير شيئًا واحدًا في كل مرة، وإلا فلن يعرف ما الذي أصلحها. هذا الدرس قائمة فحصه.

## الفكرة بالرسم

```mermaid
flowchart TB
    A["انظر إلى البيانات"] --> B["هل تبدأ الخسارة من ln k؟"]
    B --> C["هل تحفظ دفعة واحدة؟"]
    C -->|"لا"| X["خطأ في الكود أو المعدل"]
    C -->|"نعم"| D["درّب على البيانات كلها"]
    D --> E{"فجوة بين التدريب والتحقق؟"}
    E -->|"كبيرة"| F["تنظيم أو بيانات"]
    E -->|"صغيرة وكلاهما سيئ"| G["نموذج أقوى"]
```

## الشرح

**الفحوص الخمسة، بالترتيب:**

1. **انظر إلى ما يدخل الشبكة فعلًا.** اطبع دفعة بعد كل المعالجة، مباشرة قبل التمرير الأمامي: الأشكال، والمدى، وثلاثة أمثلة مع أجوبتها. كثير من الأخطاء في البيانات لا في النموذج.
2. **الخسارة الأولى.** يجب أن تكون قرب $\ln k$. إذا كانت أعلى بكثير فالتهيئة أو المقياس خاطئ.
3. **احفظ دفعة واحدة.** درّب على 10 إلى 30 مثالًا فقط، دون تنظيم، حتى تصل الخسارة إلى الصفر تقريبًا. الشبكة التي لا تستطيع أن تحفظ عشرين مثالًا فيها خطأ مؤكد.
4. **مدخل فارغ.** درّب على أصفار بدل البيانات. إذا لم يكن الأداء الحقيقي أفضل من ذلك فالنموذج لا يستخدم المدخل.
5. **نسبة التحديث.** اقسم حجم خطوة الوزن على حجم الوزن. القيمة المقبولة عادة قرب 0.001. إذا كانت 0.1 فالمعدل كبير جدًا، وإذا كانت 0.000001 فلا شيء يتعلم.

**قراءة المنحنى:**

| ما تراه | السبب المحتمل |
|---|---|
| ثابتة عند $\ln k$ | المعدل صغير جدًا، أو تدرج مقطوع، أو أجوبة عشوائية |
| تنخفض ثم تنفجر إلى `nan` | المعدل كبير، أو قسمة على صفر، أو لوغاريتم صفر |
| تتأرجح بشدة | المعدل كبير أو الدفعة صغيرة |
| أسنان منشار كل دورة | البيانات لا تُخلط |
| التحقق أفضل من التدريب دائمًا | Dropout, أو تسرب، أو تحقق أسهل |

**إيجاد المعدل.** ابدأ بمعدل صغير جدًا واضربه في رقم ثابت بعد كل خطوة، وسجل الخسارة. اختر قيمة أصغر بعدة مرات من النقطة التي بدأت الخسارة ترتفع عندها.

**غيّر شيئًا واحدًا** في كل تجربة، وثبت البذرة، واكتب ما غيرته وما حدث. دفتر التجارب أهم من الذاكرة.

## جرّبها بالكود

نبني شبكة صحيحة، ثم نزرع فيها أربعة أخطاء حقيقية شائعة، ونرى أي فحص يكشف كلًا منها:

```python
import numpy as np
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = X / 16
X_train, y_train, X_valid, y_valid = X[:1300], y[:1300], X[1300:], y[1300:]

def train(X, y, steps, rate=0.3, bug=None, batch=32, seed=0):
    rng = np.random.default_rng(seed)
    scale = 10 if bug == "huge init" else 1
    W1, b1 = scale * rng.normal(0, np.sqrt(2 / 64), (64, 64)), np.zeros(64)
    W2, b2 = scale * rng.normal(0, 0.125, (64, 10)), np.zeros(10)
    first = None
    for _ in range(steps):
        rows = rng.integers(0, len(X), min(batch, len(X)))
        target = y[rng.permutation(rows)] if bug == "mixed labels" else y[rows]
        H = np.maximum(0, X[rows] @ W1 + b1)
        Z = H @ W2 + b2
        P = np.exp(Z - Z.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        n = np.arange(len(rows))
        loss = -np.log(P[n, target] + 1e-12).mean()
        first = loss if first is None else first
        G2 = P; G2[n, target] -= 1; G2 /= len(rows)
        G1 = (G2 @ W2.T) * (H > 0)
        step = -rate if bug == "wrong sign" else rate
        ratio = rate * np.abs(X[rows].T @ G1).mean() / np.abs(W1).mean()
        W2 -= step * H.T @ G2; b2 -= step * G2.sum(axis=0)
        W1 -= step * X[rows].T @ G1; b1 -= step * G1.sum(axis=0)
    predict = lambda X: (np.maximum(0, X @ W1 + b1) @ W2 + b2).argmax(axis=1)
    return first, loss, ratio, predict

print("data:", X.shape, "range", X.min(), X.max(), "labels", np.unique(y))
print(f"{'bug':13} {'first loss':>10} {'one batch':>10} {'full accuracy':>14}")
for bug in (None, "huge init", "mixed labels", "wrong sign", "tiny rate"):
    rate = 1e-5 if bug == "tiny rate" else 0.3
    first, memorised, _, _ = train(X_train[:20], y_train[:20], 500, rate, bug)
    _, _, _, predict = train(X_train, y_train, 1500, rate, bug)
    print(f"{str(bug):13} {first:10.2f} {memorised:10.4f} {(predict(X_valid) == y_valid).mean():14.3f}")
```

```text
data: (1797, 64) range 0.0 1.0 labels [0 1 2 3 4 5 6 7 8 9]
bug           first loss  one batch  full accuracy
None                2.41     0.0039          0.934
huge init          22.72     0.0000          0.877
mixed labels        2.36     2.2928          0.225
wrong sign          2.41    22.1048          0.099
tiny rate           2.41     2.3118          0.082
```

الخسارة الأولى كشفت التهيئة الضخمة، وفحص الدفعة الواحدة كشف الثلاثة الأخرى خلال لحظات. ولاحظ الخطأ الأخطر: التهيئة الضخمة تدربت وأعطت دقة تبدو معقولة، وكنت ستقبلها لو لم تعرف النتيجة الصحيحة.

والآن المدخل الفارغ، ونسبة التحديث مع ثلاثة معدلات:

```python
_, _, _, predict = train(np.zeros_like(X_train), y_train, 500)
print(f"trained on zeros: accuracy={(predict(X_valid) == y_valid).mean():.3f}")
for rate in (0.0003, 0.3, 30):
    _, _, ratio, predict = train(X_train, y_train, 200, rate)
    print(f"rate={rate:<6} update ratio={ratio:.1e} learned: {(predict(X_valid) == y_valid).mean() > 0.5}")
```

```text
trained on zeros: accuracy=0.076
rate=0.0003 update ratio=9.6e-06 learned: False
rate=0.3    update ratio=5.2e-03 learned: True
rate=30     update ratio=0.0e+00 learned: False
```

مع المعدل الأصغر لا يتعلم النموذج شيئًا يذكر. ومع الأكبر قُتلت كل الخلايا من الخطوات الأولى، فأصبحت نسبة التحديث صفرًا وتوقف التعلم. النسبة الصفرية إذن علامة خطر أيضًا.

## أخطاء شائعة

- **بدء تدريب طويل دون فحص الدفعة الواحدة.**
- **تغيير ثلاثة أشياء معًا.** إذا تحسنت النتيجة فلن تعرف السبب، وقد يخفي تحسنٌ ضررًا.
- **النظر إلى الدقة وحدها.** الخسارة تكشف التغير قبلها.
- **إضافة تعقيد لعلاج خطأ في الكود.** نموذج أكبر لا يصلح أجوبة مخلوطة.

## تمارين

**1.** نموذج لخمسة أصناف بدأت خسارته من 1.61. هل هذا جيد؟

<details>
<summary>الحل</summary>

نعم، $\ln 5 \approx 1.61$: يبدأ دون رأي مسبق، كما يجب.

</details>

**2.** حفظت الشبكة دفعة واحدة، لكن خسارة البيانات كلها ثابتة. ما الذي تفحصه؟

<details>
<summary>الحل</summary>

الأجوبة: ربما تطابقت في أول عشرين مثالًا واختلطت بعدها. وتحميل البيانات والخلط، ثم المعدل. الكود الأساسي سليم.

</details>

**3.** ظهرت `nan` في الخطوة 4,000. اكتب ثلاث خطوات للتحقيق.

<details>
<summary>الحل</summary>

احفظ الحالة قبلها وأعد تشغيل الخطوة نفسها. وابحث عن أول قيمة غير منتهية: في المدخل أم التنشيط أم الخسارة أم التدرج. ثم جرب معدلًا أصغر أو قص التدرج بعد معرفة المصدر، لا قبله.

</details>

## الخلاصة

- الشبكات تفشل بصمت، فاستخدم إجراءً ثابتًا.
- افحص البيانات، والخسارة الأولى، وحفظ دفعة، والمدخل الفارغ، ونسبة التحديث.
- اقرأ المنحنى قبل أن تغير النموذج.
- غيّر شيئًا واحدًا وسجله.

## المراجع

1. Karpathy (2019)، [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
2. Google، [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)
3. Stanford CS231n، [Neural Networks Part 3: Learning and Evaluation](https://cs231n.github.io/neural-networks-3/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/06-neural-networks/10-debugging-training.md) · [السابق: Dropout وتقنيات منع الحفظ](../06-neural-networks/09-regularisation.md) · [التالي: الموترات](../07-pytorch/01-tensors.md)
<!-- /nav -->
