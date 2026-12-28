<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/07-random-forest-and-boosting.md) · [السابق: أشجار القرار](../05-machine-learning/06-decision-trees.md) · [التالي: آلات المتجهات الداعمة](../05-machine-learning/08-svm.md)
<!-- /nav -->

# الغابات العشوائية وBoosting

## ماذا ستتعلم

- لماذا تتفوق مجموعة نماذج ضعيفة على نموذج واحد قوي.
- الفرق بين الغابة العشوائية وBoosting.
- كتابة Boosting من الصفر في عشرة أسطر.

## المشكلة

الشجرة الواحدة سهلة القراءة لكنها متقلبة: غيّر بضعة أمثلة فتتغير كلها. والشجرة الصغيرة مستقرة لكنها ضعيفة. نريد قوة الأولى واستقرار الثانية. الحل لا يحتاج إلى خوارزمية جديدة، بل إلى تعاون عدد كبير من الأشجار. وهذه النماذج ما زالت في 2026 من أقوى الخيارات للبيانات الجدولية.

## مثال من الحياة

**الغابة** تشبه سؤال 300 شخص عن وزن ثور. كل تخمين بعيد، لكن الأخطاء في الاتجاهين يلغي بعضها بعضًا فيقترب المتوسط من الحقيقة، بشرط ألا ينسخ أحدهم من الآخر. أما **Boosting** فيشبه فريقًا يصحح ترجمة: يكتب الأول مسودة، ويصحح الثاني أخطاءها فقط، ويصحح الثالث ما بقي. كل واحد يركز على ما فات من قبله.

## الفكرة بالرسم

```mermaid
flowchart TB
    subgraph F["غابة: بالتوازي"]
        D1["عينة 1"] --> T1["شجرة"] --> V["متوسط أو تصويت"]
        D2["عينة 2"] --> T2["شجرة"] --> V
    end
    subgraph B["Boosting: بالتتابع"]
        S1["شجرة صغيرة"] -->|"الخطأ المتبقي"| S2["شجرة صغيرة"] -->|"الخطأ المتبقي"| S3["شجرة صغيرة"]
    end
```

## الشرح

**الغابة العشوائية (Random forest)** تصنع أشجارًا عميقة مختلفة ثم تأخذ متوسطها. يأتي الاختلاف من مصدرين:

1. كل شجرة ترى عينة مسحوبة **مع الإرجاع** (Bootstrap). يغيب عنها نحو 37% من الأمثلة، ونستطيع أن نختبرها بها مجانًا، ويسمى ذلك Out-of-bag.
2. عند كل سؤال تختار الشجرة من مجموعة عشوائية صغيرة من الخصائص. من دون ذلك ستبدأ كل الأشجار بالخاصية القوية نفسها وتتشابه.

المتوسط **يقلل التباين** ولا يغير الانحياز، لذلك نبدأ بأشجار عميقة. وإضافة أشجار أكثر لا تسبب الحفظ عادة، بل تتوقف الفائدة وتزيد التكلفة فقط.

**Gradient Boosting** يبني أشجارًا صغيرة واحدة بعد أخرى، وكل شجرة تتوقع **الخطأ المتبقي** من سابقاتها. نضيف جزءًا صغيرًا فقط من كل تصحيح (معدل التعلم) كي نتقدم بحذر. وهو في الحقيقة انحدار تدريجي، لكن كل خطوة شجرة بدل تعديل أوزان. ومنه المكتبات المشهورة XGBoost وLightGBM وCatBoost.

| | الغابة | Boosting |
|---|---|---|
| البناء | بالتوازي | بالتتابع |
| الأشجار | عميقة | صغيرة |
| يقلل أساسًا | التباين | الانحياز |
| أشجار أكثر من اللازم | آمن غالبًا | قد يحفظ |
| الضبط | يعمل جيدًا من أول مرة | يحتاج إلى ضبط ويكافئك عليه |

**أهمية الخصائص.** تعطيك المكتبة ترتيبًا للخصائص، لكنه ينحاز إلى الخصائص الكثيرة القيم. طريقة أصدق هي **Permutation importance**: اخلط عمودًا واحدًا في بيانات التحقق وانظر كم تسوء النتيجة.

## جرّبها بالكود

نكتب Boosting بأنفسنا أولًا:

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
x = rng.uniform(0, 6, (400, 1))
y = np.sin(x[:, 0]) + rng.normal(0, 0.1, 400)
x_train, x_valid, y_train, y_valid = x[:300], x[300:], y[:300], y[300:]

rate = 0.1
now_train, now_valid = np.full(300, y_train.mean()), np.full(100, y_train.mean())
for n in range(1, 301):
    tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(x_train, y_train - now_train)     # يتعلم الخطأ المتبقي
    now_train += rate * tree.predict(x_train)
    now_valid += rate * tree.predict(x_valid)
    if n in (1, 10, 50, 300):
        print(f"trees={n:3} train={np.mean((y_train - now_train) ** 2):.4f} valid={np.mean((y_valid - now_valid) ** 2):.4f}")
```

```text
trees=  1 train=0.4232 valid=0.4589
trees= 10 train=0.0965 valid=0.1065
trees= 50 train=0.0080 valid=0.0132
trees=300 train=0.0042 valid=0.0155
```

كل شجرة وحدها ضعيفة جدًا، ومعًا وصلت إلى مستوى الضجيج 0.01 تقريبًا. وبين 50 و300 شجرة استمر التدريب في التحسن ولم يتحسن التحقق: هذه بداية الحفظ. والآن مقارنة عادلة على بيانات أصعب:

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, labels = make_classification(3000, 20, n_informative=8, n_clusters_per_class=4, flip_y=0.02, random_state=0)
models = {
    "logistic": LogisticRegression(max_iter=1000),
    "one tree": DecisionTreeClassifier(random_state=0),
    "forest": RandomForestClassifier(200, random_state=0, n_jobs=2),
    "boosting": HistGradientBoostingClassifier(random_state=0),
}
for name, model in models.items():
    s = cross_val_score(model, X, labels, cv=5)
    print(f"{name:9} {s.mean():.3f} ± {s.std():.3f}")
```

```text
logistic  0.773 ± 0.006
one tree  0.772 ± 0.006
forest    0.867 ± 0.009
boosting  0.880 ± 0.008
```

## أخطاء شائعة

- **استخدام معدل تعلم كبير مع أشجار كثيرة** في Boosting. اجعل الإيقاف المبكر يختار العدد.
- **قراءة أهمية الخصائص على أنها سببية.** وخاصيتان متشابهتان تتقاسمان الأهمية فتبدوان ضعيفتين.
- **القفز إلى Boosting قبل خط أساس بسيط.**
- **توقع قيم خارج مدى التدريب.** يرث هذا العيب كل ما بُني من الأشجار.

## تمارين

**1.** ثلاثة نماذج مستقلة، دقة كل منها 70%، وتقرر بالأغلبية. ما الدقة المتوقعة؟

<details>
<summary>الحل</summary>

$0.7^3 + 3 \times 0.7^2 \times 0.3 = 0.343 + 0.441 = 0.784$. تحسن مجاني، لكنه يحتاج إلى أخطاء مستقلة.

</details>

**2.** لماذا يغيب نحو 37% من الأمثلة عن كل شجرة؟

<details>
<summary>الحل</summary>

احتمال ألا يُسحب مثال في سحبة واحدة $1 - 1/n$، وفي $n$ سحبة $(1-1/n)^n$، ويقترب من $e^{-1} \approx 0.368$.

</details>

**3.** غيّر `rate` إلى 1.0 في الكود. ماذا يحدث للتحقق؟

<details>
<summary>الحل</summary>

ينخفض الخطأ بسرعة في أول الأشجار، ثم يرتفع لأن النموذج يلاحق الضجيج. الخطوات الصغيرة أبطأ وأدق.

</details>

## الخلاصة

- متوسط نماذج مختلفة أفضل من نموذج واحد.
- الغابة تقلل التباين بأشجار مستقلة تقريبًا.
- Boosting يصحح الخطأ المتبقي خطوة خطوة.
- ابدأ بالغابة، ثم جرب Boosting مع ضبط وإيقاف مبكر.

## المراجع

1. scikit-learn، [Ensembles](https://scikit-learn.org/stable/modules/ensemble.html)
2. Breiman (2001)، [Random Forests](https://doi.org/10.1023/A:1010933404324)
3. Chen, Guestrin (2016)، [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/07-random-forest-and-boosting.md) · [السابق: أشجار القرار](../05-machine-learning/06-decision-trees.md) · [التالي: آلات المتجهات الداعمة](../05-machine-learning/08-svm.md)
<!-- /nav -->
