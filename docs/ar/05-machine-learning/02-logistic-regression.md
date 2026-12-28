<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/02-logistic-regression.md) · [السابق: الانحدار الخطي](../05-machine-learning/01-linear-regression.md) · [التالي: مقاييس التقييم: أبعد من الدقة](../05-machine-learning/03-metrics.md)
<!-- /nav -->

# الانحدار اللوجستي والتصنيف

## ماذا ستتعلم

- تحويل نموذج خطي إلى مصنف يعطي احتمالًا.
- فهم حد القرار، ومتى تغيره عن 0.5.
- تدريب المصنف من الصفر ومقارنته بمكتبة جاهزة.

## المشكلة

تريد أن تعرف هل الرسالة مزعجة أم لا. الجواب نعم أو لا، وليس رقمًا مثل السعر. إذا استخدمت الانحدار الخطي فقد يعطيك 1.7 أو $-0.4$، ولا معنى لاحتمال أكبر من 1 أو أصغر من 0. وتريد أيضًا أن تعرف درجة الثقة: الرسالة المزعجة بنسبة 99% تُحذف، والتي نسبتها 55% تُعرض على الإنسان.

## مثال من الحياة

لجنة قبول تجمع نقاطًا للمتقدم: خبرة ترفع النقاط، وتأخر عن الموعد يخفضها. المجموع قد يكون أي رقم. ثم تحوله اللجنة إلى «فرصة قبول» بين 0 و100%. الفرق بين 0 و5 نقاط يغير الفرصة كثيرًا، أما بين 50 و55 نقطة فالمتقدم مقبول في الحالتين. التحويل ليس خطًا مستقيمًا، بل منحنى يتشبع عند الطرفين.

## الفكرة بالرسم

```mermaid
flowchart TB
    X["الخصائص"] --> Z["مجموع مرجح z"]
    Z --> S["sigmoid"]
    S --> P["احتمال من 0 إلى 1"]
    P --> T{"أكبر من الحد؟"}
    T -->|"نعم"| A["مزعجة"]
    T -->|"لا"| B["سليمة"]
```

## الشرح

**الفكرة خطوتان.** نحسب $z = w \cdot x + b$ كما في الانحدار الخطي، ثم نمررها على دالة sigmoid:

$$p = \sigma(z) = \frac{1}{1 + e^{-z}}$$

إذا كانت $z = 0$ فالاحتمال 0.5. وإذا كبرت اقترب من 1، وإذا صغرت اقترب من 0. وهي حالة خاصة من Softmax عندما يكون لدينا صنفان. وعلى الرغم من كلمة «انحدار» في الاسم فهو **نموذج تصنيف**.

**الخسارة** هي Cross-Entropy للصنفين. إذا كان الجواب الصحيح 1 فالخسارة $-\log p$، وإذا كان 0 فالخسارة $-\log(1-p)$:

$$L = -\big[y \log p + (1-y) \log(1-p)\big]$$

ولماذا لا نستخدم مربع الخطأ؟ لأن النموذج الواثق من جواب خاطئ يحصل معه على تدرج صغير جدًا، فيتعلم ببطء في اللحظة التي يجب أن يتعلم فيها بسرعة. ومع Cross-Entropy يصبح التدرج بسيطًا وقويًا: **الاحتمال ناقص الجواب**، مضروبًا في المدخل.

**حد القرار (Threshold).** القيمة 0.5 ليست قانونًا. يعتمد الحد على تكلفة كل خطأ:

| الحالة | الخطأ الأسوأ | الحد |
|---|---|---|
| كشف مرض خطير | تفويت مريض | منخفض، مثل 0.1 |
| حذف البريد المزعج | حذف رسالة مهمة | مرتفع، مثل 0.95 |

**الشكل الهندسي.** النقاط التي احتمالها 0.5 هي التي تحقق $w \cdot x + b = 0$، أي خط مستقيم. فالانحدار اللوجستي يفصل بخط واحد، ولا يستطيع أن يفصل أشكالًا متداخلة إلا بخصائص جديدة، كما فعلنا مع الدائرة.

**الأوزان** يمكن قراءتها: زيادة الخاصية بمقدار 1 تضرب **نسبة الترجيح** (Odds)، أي $p/(1-p)$، في $e^{w}$. وهذا سبب شعبيته في الطب، حيث يحتاج القرار إلى تفسير.

## جرّبها بالكود

ندربه من الصفر على بيانات أورام حقيقية، ثم نقارنه بمكتبة scikit-learn:

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y                                     # نجعل 1 تعني خبيث
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
mean, std = X_train.mean(axis=0), X_train.std(axis=0)
X_train, X_test = (X_train - mean) / std, (X_test - mean) / std

def probability(X, w, b):
    return 1 / (1 + np.exp(-(X @ w + b)))

w, b = np.zeros(X_train.shape[1]), 0.0
for step in range(1001):
    p = probability(X_train, w, b)
    if step in (0, 100, 1000):
        z = X_train @ w + b
        loss = np.mean(np.logaddexp(0, z) - y_train * z)      # الخسارة نفسها، دون log(0)
        print(f"step={step:4} loss={loss:.4f}")
    w -= 0.1 * X_train.T @ (p - y_train) / len(y_train)
    b -= 0.1 * np.mean(p - y_train)

p = probability(X_test, w, b)
library = LogisticRegression(max_iter=1000).fit(X_train, y_train)
print(f"baseline={max(y_test.mean(), 1 - y_test.mean()):.3f} ours={((p > 0.5) == y_test).mean():.3f} library={library.score(X_test, y_test):.3f}")
```

```text
step=   0 loss=0.6931
step= 100 loss=0.0963
step=1000 loss=0.0516
baseline=0.626 ours=0.953 library=0.953
```

لو كتبنا المعادلة حرفيًا بالدالة `np.log(1 - p)` لظهرت `nan` بعد مئات الخطوات، لأن الاحتمال يصبح 1 تمامًا لبعض الأمثلة. الصيغة المستخدمة هنا مساوية لها جبريًا وآمنة.

بدأت الخسارة من $\ln 2 \approx 0.693$ كما تتوقع لنموذج لا يعرف شيئًا بين صنفين. والآن أثر الحد:

```python
for threshold in (0.05, 0.5, 0.95):
    said = p > threshold
    missed = int((~said & (y_test == 1)).sum())
    alarms = int((said & (y_test == 0)).sum())
    print(f"threshold={threshold:<5} missed tumours={missed} false alarms={alarms}")
```

```text
threshold=0.05  missed tumours=1 false alarms=20
threshold=0.5   missed tumours=3 false alarms=5
threshold=0.95  missed tumours=8 false alarms=0
```

لا يوجد حد يلغي الخطأين معًا. اختيار الحد قرار عن العواقب، لا عن الرياضيات. وهذا المثال للتعلم فقط، ولا يصلح للتشخيص.

## أخطاء شائعة

- **استخدام 0.5 دون تفكير** مع بيانات غير متوازنة أو أخطاء مختلفة التكلفة.
- **اختيار الحد على بيانات الاختبار.** اختره على التحقق.
- **حساب `log(0)`** عندما يصبح الاحتمال صفرًا تمامًا. تعالج المكتبات ذلك داخليًا.
- **الظن بأن الدقة العالية تعني احتمالات صادقة.** سندرس معايرة الاحتمالات في وحدة التقييم.

## تمارين

**1.** $w = 2$ و$b = -4$. ما الاحتمال عند $x = 2$؟ وعند $x = 3$؟

<details>
<summary>الحل</summary>

عند 2: $z = 0$ والاحتمال 0.5. وعند 3: $z = 2$ والاحتمال $1/(1+e^{-2}) \approx 0.88$.

</details>

**2.** الجواب الصحيح 1، والنموذج قال 0.01. قارن تدرج $z$ في الخسارتين: Cross-Entropy تعطي $p - y$، ومربع الخطأ يعطي $2(p-y)p(1-p)$.

<details>
<summary>الحل</summary>

الأولى $-0.99$، والثانية نحو $-0.0196$، أي أصغر بخمسين مرة. الخطأ الفادح لا يكاد يعلّم النموذج شيئًا مع مربع الخطأ.

</details>

**3.** وزن خاصية «عدد الروابط» هو 0.7. كم تتضاعف نسبة الترجيح إذا زاد رابطان؟

<details>
<summary>الحل</summary>

$e^{0.7 \times 2} = e^{1.4} \approx 4.06$ مرات.

</details>

## الخلاصة

- مجموع مرجح ثم sigmoid يعطي احتمالًا.
- التدرج هو الاحتمال ناقص الجواب، مضروبًا في المدخل.
- الحد قرار يعتمد على تكلفة كل خطأ.
- يفصل النموذج بخط مستقيم، وأوزانه قابلة للتفسير.

## المراجع

1. scikit-learn، [Logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
2. Google، [Machine Learning Crash Course: Logistic regression](https://developers.google.com/machine-learning/crash-course/logistic-regression)
3. James et al.، [An Introduction to Statistical Learning](https://www.statlearning.com/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/02-logistic-regression.md) · [السابق: الانحدار الخطي](../05-machine-learning/01-linear-regression.md) · [التالي: مقاييس التقييم: أبعد من الدقة](../05-machine-learning/03-metrics.md)
<!-- /nav -->
