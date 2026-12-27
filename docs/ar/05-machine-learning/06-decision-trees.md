<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/06-decision-trees.md) · [السابق: KNN وNaive Bayes](../05-machine-learning/05-knn-and-naive-bayes.md) · [التالي: الغابات العشوائية وBoosting](../05-machine-learning/07-random-forest-and-boosting.md)
<!-- /nav -->

# أشجار القرار

## ماذا ستتعلم

- كيف يتعلم النموذج أسئلة «نعم أو لا» من البيانات وحدها.
- قياس جودة السؤال بمقياس Gini، وحسابه باليد.
- لماذا تحفظ الشجرة العميقة، وكيف تقلمها.

## المشكلة

رفض البنك طلب قرض وسأل العميل: «لماذا؟». الجواب «لأن النموذج قال ذلك» غير مقبول، وقد يكون مخالفًا للقانون في بعض البلدان. نحتاج إلى نموذج نقرأ قراره خطوة خطوة، ويتعامل مع أرقام وفئات دون توحيد قياس، ويلتقط علاقات لا يستطيعها الخط المستقيم.

## مثال من الحياة

لعبة العشرين سؤالًا: فكر في حيوان، وأنا أسأل. السؤال الجيد يقسم الاحتمالات إلى نصفين: «هل يعيش في الماء؟». والسؤال السيئ لا يكاد يغير شيئًا: «هل هو سمكة قرش بيضاء؟». شجرة القرار تلعب هذه اللعبة مع بياناتك، وتختار في كل خطوة السؤال الذي يفرق الأصناف أكثر من غيره.

## الفكرة بالرسم

```mermaid
flowchart TD
    A{"الدخل أكبر من 8000؟"} -->|"نعم"| B{"ديون حالية؟"}
    A -->|"لا"| C["رفض"]
    B -->|"لا"| D["موافقة"]
    B -->|"نعم"| E["مراجعة بشرية"]
```

## الشرح

**البناء.** نبدأ بكل البيانات في عقدة واحدة. نجرب كل خاصية وكل حد ممكن، ونختار السؤال الذي يعطي أنقى مجموعتين، ثم نكرر داخل كل مجموعة. نتوقف عندما تصبح المجموعة نقية أو نصل إلى حد نضعه.

**النقاء بمقياس Gini** هو احتمال أن تختار عنصرين عشوائيًا من المجموعة (مع الإرجاع) فيكونا من صنفين مختلفين:

$$G = 1 - \sum_k p_k^2$$

مجموعة كلها من صنف واحد: 0. ومجموعة نصفها ونصفها: 0.5. ونقيس السؤال بمتوسط Gini للمجموعتين الناتجتين، مرجحًا بحجم كل منهما. كلما كان أصغر كان السؤال أفضل. وتستخدم بعض الأشجار الإنتروبيا بدلًا منه، والنتيجة متقاربة غالبًا.

**لماذا هي جشعة (Greedy)؟** تختار الشجرة أفضل سؤال الآن دون أن تفكر في الخطوات القادمة. البحث عن أفضل شجرة ممكنة مكلف جدًا، والحل الجشع سريع وجيد في العادة.

**المشكلة الكبرى: الحفظ.** إذا تركتها تنمو بلا حد فستصنع ورقة لكل مثال، وخطأ تدريب صفري. الحلول:

| الإعداد | معناه |
|---|---|
| `max_depth` | أكبر عدد من الأسئلة المتتالية |
| `min_samples_leaf` | أقل عدد أمثلة في كل ورقة |
| `ccp_alpha` | تقليم الفروع التي لا تستحق تعقيدها |

**نقاط القوة:** تُقرأ مثل القواعد، ولا تحتاج إلى توحيد القياس، وتلتقط التفاعلات مثل «الدخل المرتفع مفيد إلا مع الديون». **ونقاط الضعف:** غير مستقرة، فتغيير بضعة أمثلة قد يغير الشجرة كلها. وحدودها مدرجة، ولا تستطيع أن تتوقع رقمًا خارج مدى التدريب.

عدم الاستقرار هذا سيصبح ميزة في الدرس القادم، عندما نجمع مئات الأشجار المختلفة.

## احسبها بيدك

10 طلاب: 5 نجحوا و5 رسبوا، فقيمة Gini قبل السؤال 0.5. السؤال «هل درس أكثر من 3 ساعات؟» يقسمهم:

- نعم: 4 ناجحين و1 راسب. $G = 1 - (0.8^2 + 0.2^2) = 0.32$.
- لا: 1 ناجح و4 راسبين. $G = 0.32$.
- المتوسط المرجح 0.32، والتحسن $0.5 - 0.32 = 0.18$.

## جرّبها بالكود

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text

def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    return 1 - ((counts / len(labels)) ** 2).sum()

def best_split(x, y):
    options = []
    for cut in np.unique(x)[:-1]:
        left, right = y[x <= cut], y[x > cut]
        options.append(((len(left) * gini(left) + len(right) * gini(right)) / len(y), cut))
    return min(options)

hours = np.array([1, 1, 2, 2, 3, 4, 4, 5, 6, 7])
passed = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
score, cut = best_split(hours, passed)
print(f"before={gini(passed):.2f} best cut: hours <= {cut} gini={score:.3f}")

data = load_breast_cancer()
for depth in (1, 3, 5, None):
    r = cross_validate(DecisionTreeClassifier(max_depth=depth, random_state=0), data.data, data.target, cv=10, return_train_score=True)
    print(f"depth={str(depth):4} train={r['train_score'].mean():.3f} validation={r['test_score'].mean():.3f}")

small = DecisionTreeClassifier(max_depth=2, random_state=0).fit(data.data, data.target)
print(export_text(small, feature_names=list(data.feature_names), class_names=list(data.target_names)))
```

```text
before=0.50 best cut: hours <= 2 gini=0.167
depth=1    train=0.924 validation=0.893
depth=3    train=0.970 validation=0.910
depth=5    train=0.992 validation=0.928
depth=None train=1.000 validation=0.917
|--- worst radius <= 16.80
|   |--- worst concave points <= 0.14
|   |   |--- class: benign
|   |--- worst concave points >  0.14
|   |   |--- class: malignant
|--- worst radius >  16.80
|   |--- worst texture <= 19.91
|   |   |--- class: benign
|   |--- worst texture >  19.91
|   |   |--- class: malignant
```

اختار البحث الحد 2 لا 3، لأنه أعطى مجموعتين أنقى. ووصلت الشجرة بلا حد إلى 100% على التدريب دون أن تتحسن على التحقق. ثم انظر إلى الشجرة المطبوعة: قرار كامل يستطيع طبيب أن يقرأه ويعترض عليه.

## أخطاء شائعة

- **ترك الشجرة دون حد للعمق.**
- **تفسير ترتيب الأسئلة على أنه أسباب.** السؤال الأول هو الأكثر تفريقًا في هذه العينة فقط.
- **بناء تفسير كامل على شجرة واحدة.** غيّر البذرة أو احذف 5% من البيانات، وانظر هل تبقى كما هي.
- **استخدامها لتوقع اتجاه مستقبلي.** لا تستطيع أن تتجاوز أعلى قيمة رأتها.

## تمارين

**1.** احسب Gini لمجموعة فيها 6 قطط و3 كلاب وطائر واحد.

<details>
<summary>الحل</summary>

$1 - (0.36 + 0.09 + 0.01) = 0.54$.

</details>

**2.** كم ورقة على الأكثر في شجرة عمقها 5؟ وماذا يعني ذلك مع 60 مثالًا؟

<details>
<summary>الحل</summary>

$2^5 = 32$ ورقة، أي أقل من مثالين لكل ورقة في المتوسط. الحفظ شبه مؤكد، فقلل العمق أو ارفع `min_samples_leaf`.

</details>

**3.** لماذا لا يغير ضرب عمود في 1,000 نتيجة الشجرة؟

<details>
<summary>الحل</summary>

لأن السؤال يقارن بحد، والترتيب بين القيم لم يتغير. يصبح الحد نفسه مضروبًا في 1,000 وتبقى المجموعات كما هي.

</details>

## الخلاصة

- الشجرة سلسلة أسئلة يختارها البحث عن أنقى تقسيم.
- Gini يساوي صفرًا للمجموعة النقية.
- الشجرة بلا حد تحفظ، فقيد العمق أو حجم الورقة.
- ميزتها أنها تُقرأ، وعيبها أنها غير مستقرة.

## المراجع

1. scikit-learn، [Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
2. R2D3، [A visual introduction to machine learning](https://r2d3.us/visual-intro-to-machine-learning-part-1/)
3. James et al.، [An Introduction to Statistical Learning](https://www.statlearning.com/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/06-decision-trees.md) · [السابق: KNN وNaive Bayes](../05-machine-learning/05-knn-and-naive-bayes.md) · [التالي: الغابات العشوائية وBoosting](../05-machine-learning/07-random-forest-and-boosting.md)
<!-- /nav -->
