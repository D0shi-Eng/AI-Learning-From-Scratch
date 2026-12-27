<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/11-model-selection.md) · [السابق: تقليل الأبعاد وPCA](../05-machine-learning/10-pca.md) · [التالي: العصبون الاصطناعي](../06-neural-networks/01-the-neuron.md)
<!-- /nav -->

# اختيار النموذج وضبطه

## ماذا ستتعلم

- اختيار نموذج وإعداداته دون أن تخدع نفسك.
- البحث الشبكي والبحث العشوائي، ومتى تستخدم كلًا منهما.
- مشروع كامل من البيانات إلى التقرير في صفحة واحدة.

## المشكلة

تعرف الآن ثمانية نماذج، ولكل منها إعدادات. جربت 200 تركيبة، وأفضلها حقق 91%. كم من هذه النتيجة مهارة وكم منها حظ؟ إذا رمى 200 شخص عملة عشر مرات فسيحصل أحدهم على 9 وجوه، ولن تسميه خبيرًا. تجربة الكثير ثم أخذ الأفضل تفعل الشيء نفسه بأرقامك.

## مثال من الحياة

مدرسة تختار طالبًا للمسابقة. تجري عشرة اختبارات قصيرة وتأخذ صاحب أعلى درجة. درجته العالية فيها جزء من الحظ، ولذلك يحصل غالبًا في المسابقة على أقل منها. لم يصبح أضعف، بل كان الرقم الأول متفائلًا **لأننا اخترناه بسبب ارتفاعه**. لذلك تحتاج إلى اختبار أخير لم يدخل في الاختيار.

## الفكرة بالرسم

```mermaid
flowchart TD
    D["كل البيانات"] --> T["اختبار، مغلق"]
    D --> R["تدريب"]
    R --> B["خط أساس"]
    B --> S["جرّب نماذج وإعدادات بالتحقق المتقاطع"]
    S --> C["اختر واحدًا"]
    C --> F["درّبه على كل التدريب"]
    F --> E["قسه مرة واحدة"]
    T --> E
```

## الشرح

**المعاملات والمعاملات الفائقة.** الأوزان **معاملات** يتعلمها النموذج. وعمق الشجرة وقيمة k ومعدل التعلم **معاملات فائقة** (Hyperparameters) تختارها أنت. ونختارها بالتحقق المتقاطع لا بالحدس.

**البحث الشبكي (Grid search)** يجرب كل التركيبات. ثلاثة إعدادات بخمس قيم لكل منها تعني 125 تركيبة، ومع خمس طيات 625 تدريبًا. **البحث العشوائي (Random search)** يسحب عددًا محددًا من التركيبات. وهو أفضل غالبًا عندما يكون إعداد أو اثنان فقط مهمين، لأنه يجرب قيمًا مختلفة للإعداد المهم في كل محاولة بدل أن يكرر القيم الخمس نفسها.

ابحث في المقاييس اللوغاريتمية للإعدادات التي تمتد على مراتب: 0.001 و0.01 و0.1. وإذا وقع الأفضل على حافة المدى فوسعه.

**هل الفرق حقيقي؟** قارن النموذجين على الطيات **نفسها** وانظر إلى الفروق طية بطية. إذا كان الفرق أصغر من تذبذبه فاختر الأبسط أو الأسرع. ومن القواعد الشائعة: خذ أبسط نموذج نتيجته ضمن خطأ معياري واحد من الأفضل.

**الدقة ليست كل شيء.** ضع في القرار زمن التوقع، والذاكرة، وسهولة التفسير، وسهولة الصيانة، وأداء النموذج مع كل فئة من الناس على حدة. نموذج أفضل بمقدار 0.2% وأبطأ مئة مرة قد يكون اختيارًا سيئًا.

**من أين تبدأ؟**

| بياناتك | ابدأ بـ | ثم جرّب |
|---|---|---|
| جدول صغير | خطي أو لوجستي | غابة، SVM |
| جدول متوسط أو كبير | غابة عشوائية | Gradient boosting |
| نص قصير | Naive Bayes | نموذج لغوي مدرب مسبقًا |
| صور أو صوت | نموذج مدرب مسبقًا | ضبطه على بياناتك |
| لا أجوبة | K-Means, PCA | DBSCAN |

## جرّبها بالكود

أولًا نقيس تفاؤل «أفضل نتيجة»: 200 نموذج يخمن عشوائيًا على 100 مثال.

```python
import numpy as np
rng = np.random.default_rng(0)
valid, test = rng.integers(0, 2, 100), rng.integers(0, 2, 10_000)
scores = [(rng.integers(0, 2, 100) == valid).mean() for _ in range(200)]
print(f"best of 200 guessers: validation={max(scores):.2f} real={(rng.integers(0, 2, 10_000) == test).mean():.2f}")
```

```text
best of 200 guessers: validation=0.61 real=0.50
```

مخمّن لا يعرف شيئًا ظهر وكأنه تعلم. والآن مشروع كامل: خط أساس، ثم ثلاثة نماذج، ثم ضبط، ثم اختبار واحد.

```python
from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
folds = StratifiedKFold(5, shuffle=True, random_state=0)
models = {
    "baseline": DummyClassifier(),
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "svm": make_pipeline(StandardScaler(), SVC()),
    "forest": RandomForestClassifier(200, random_state=0, n_jobs=2),
}
results = {name: cross_val_score(m, X_train, y_train, cv=folds) for name, m in models.items()}
for name, s in results.items():
    print(f"{name:9} {s.mean():.3f} ± {s.std(ddof=1) / 5 ** 0.5:.3f}")
gap = results["logistic"] - results["svm"]
print(f"logistic - svm, fold by fold: {gap.round(3)} mean={gap.mean():.3f}")
```

```text
baseline  0.627 ± 0.002
logistic  0.981 ± 0.006
svm       0.981 ± 0.006
forest    0.962 ± 0.004
logistic - svm, fold by fold: [ 0.     0.012  0.     0.    -0.012] mean=0.000
```

الفرق بين أول نموذجين صغير ويتذبذب بين الطيات. نختار اللوجستي لأنه أبسط وأوزانه تُقرأ، ثم نضبط قوة التنظيم:

```python
search = RandomizedSearchCV(models["logistic"], {"logisticregression__C": loguniform(1e-3, 1e3)}, n_iter=20, cv=folds, random_state=0)
search.fit(X_train, y_train)
print(f"best C={search.best_params_['logisticregression__C']:.3f} validation={search.best_score_:.3f}")
accuracy = search.score(X_test, y_test)
error = 1.96 * (accuracy * (1 - accuracy) / len(y_test)) ** 0.5
print(f"test, once: {accuracy:.3f} ± {error:.3f} on {len(y_test)} examples")
```

```text
best C=0.348 validation=0.981
test, once: 0.965 ± 0.030 on 143 examples
```

هذا السطر الأخير هو ما تكتبه في التقرير: رقم، وفترة ثقة، وحجم العينة، وأنه قيس مرة واحدة.

## أخطاء شائعة

- **نشر أفضل نتيجة تحقق على أنها أداء النموذج.** هي متفائلة بحكم الاختيار.
- **العودة إلى الضبط بعد رؤية الاختبار.** يصبح الاختبار تحققًا، وتحتاج إلى بيانات جديدة.
- **ضبط نموذجك بعناية ومقارنته بمنافس بإعداداته الافتراضية.** مقارنة غير عادلة.
- **نسيان خط الأساس.**

## تمارين

**1.** أربعة إعدادات لكل منها 6 قيم، و5 طيات، والتدريب الواحد 10 ثوانٍ. كم يستغرق البحث الشبكي؟

<details>
<summary>الحل</summary>

$6^4 \times 5 \times 10 = 64{,}800$ ثانية، أي 18 ساعة. وبحث عشوائي بـ50 محاولة يستغرق نحو 42 دقيقة.

</details>

**2.** نموذج A: 0.912 ± 0.010، ونموذج B: 0.915 ± 0.011، وB أبطأ بثلاثين مرة. ماذا تختار؟

<details>
<summary>الحل</summary>

A. الفرق أصغر بكثير من عدم اليقين، والسرعة فرق مؤكد.

</details>

**3.** لديك 150 مثالًا فقط، ولا تستطيع أن تعزل اختبارًا كبيرًا. ما الحل؟

<details>
<summary>الحل</summary>

التحقق المتقاطع المتداخل (Nested cross-validation): حلقة داخلية تختار الإعدادات، وحلقة خارجية تقيس على طيات لم يرها الاختيار. واذكر أن عدم اليقين كبير.

</details>

## الخلاصة

- أفضل نتيجة من محاولات كثيرة متفائلة دائمًا تقريبًا.
- اختر بالتحقق المتقاطع، وقس على الاختبار مرة واحدة.
- البحث العشوائي بديل عملي للشبكي.
- عند التقارب اختر الأبسط، واكتب الرقم مع عدم يقينه.

## المراجع

1. scikit-learn، [Tuning the hyper-parameters of an estimator](https://scikit-learn.org/stable/modules/grid_search.html)
2. Bergstra, Bengio (2012)، [Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html)
3. Cawley, Talbot (2010)، [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/11-model-selection.md) · [السابق: تقليل الأبعاد وPCA](../05-machine-learning/10-pca.md) · [التالي: العصبون الاصطناعي](../06-neural-networks/01-the-neuron.md)
<!-- /nav -->
