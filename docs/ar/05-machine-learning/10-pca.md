<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/10-pca.md) · [السابق: التجميع وK-Means](../05-machine-learning/09-clustering.md) · [التالي: اختيار النموذج وضبطه](../05-machine-learning/11-model-selection.md)
<!-- /nav -->

# تقليل الأبعاد وPCA

## ماذا ستتعلم

- ضغط عشرات الأعمدة في عدد قليل مع أقل خسارة.
- فهم المكونات الرئيسية هندسيًا وحسابها بنفسك.
- متى يفيد PCA، ومتى يحذف ما تحتاج إليه.

## المشكلة

صورة رقم مكتوب باليد من 64 بكسلًا هي نقطة في فضاء من 64 بُعدًا. لا تستطيع أن ترسمها ولا أن تتخيلها. وكثير من هذه الأبعاد مكرر: البكسلان المتجاوران متشابهان غالبًا، والزوايا فارغة دائمًا. هل نستطيع أن نصف كل صورة بعشرة أرقام بدل 64 ونحتفظ بمعظم المعلومات؟

## مثال من الحياة

تريد أن تصور جملًا بظله على الجدار. إذا وضعت المصباح أمامه رأيت ظلًا ضيقًا لا يدل على شيء. وإذا وضعته من الجانب رأيت السنام والعنق والأرجل، وعرفه الجميع. الظل في الحالتين ذو بعدين فقط، لكن الزاوية الثانية احتفظت بأكبر قدر من الاختلاف. يبحث PCA عن أفضل زاوية للمصباح.

## الفكرة بالرسم

```mermaid
flowchart LR
    X["بيانات بأبعاد كثيرة"] --> C["اطرح المتوسط"]
    C --> S["SVD"]
    S --> V["اتجاهات مرتبة بحسب التباين"]
    V --> K["احتفظ بأول k"]
    K --> Z["وصف مضغوط"]
    Z -.->|"استرجاع تقريبي"| X
```

## الشرح

**الفكرة.** يبحث PCA (تحليل المكونات الرئيسية) عن الاتجاه الذي تنتشر فيه البيانات أكثر من غيره: هذا هو المكون الأول. ثم يبحث عن أكثر اتجاه انتشارًا بين الاتجاهات **العمودية** على الأول، وهكذا. كل مكون مزيج مرجح من الأعمدة الأصلية.

**لماذا التباين؟** إذا كان الاتجاه لا يتغير بين الأمثلة فلن يساعدك على التفريق بينها. لاحظ أن هذا افتراض وليس قانونًا: قد يكون الاتجاه القليل التباين هو المهم لسؤالك.

**الحساب.** نطرح متوسط كل عمود، ثم نطبق **SVD**، وهو تفكيك يحلل أي مصفوفة إلى ثلاث:

$$X = U S V^\top$$

صفوف $V^\top$ هي الاتجاهات، مرتبة من الأهم إلى الأقل أهمية. ومربعات الأرقام في $S$ تعطينا نصيب كل اتجاه من التباين. والوصف المضغوط هو $Z = X V_k$، وهو ضرب مصفوفات من النوع الذي تعرفه. وللاسترجاع نضرب في $V_k^\top$ ونضيف المتوسط.

**كم مكونًا نحتفظ؟** ارسم مجموع التباين المفسر، واختر العدد الذي يبلغ 90% أو 95%. وإذا كان PCA خطوة قبل نموذج فاختر العدد بنتيجة التحقق، لا بنسبة ثابتة.

**استخداماته:** رسم البيانات في بعدين، وتسريع نماذج المسافة مثل KNN، وتقليل الضجيج، والتخلص من الأعمدة المتكررة. وتظهر الفكرة نفسها، أي أن المصفوفات الكبيرة يمكن تقريبها بمصفوفات رفيعة، في طريقة **LoRA** لضبط النماذج اللغوية.

**حدوده.** PCA خطي: لا يستطيع أن يفرد بيانات ملتفة مثل لفافة ورق. وللرسم فقط توجد طرق غير خطية مثل t-SNE وUMAP، لكن المسافات بين المجموعات وأحجامها في رسومها قد تكون مضللة، فلا تستنتج منها شيئًا دون فحص آخر.

## احسبها بيدك

أربع نقاط: $(1,1)$ و$(2,2)$ و$(3,3)$ و$(4,4)$. كلها على خط مائل، فيفسر الاتجاه $(1,1)/\sqrt2$ التباين كله، والاتجاه العمودي عليه تباينه صفر. يكفي رقم واحد لكل نقطة. متوسط النقاط $(2.5, 2.5)$، فالنقطة $(4,4)$ تصبح $(1.5,1.5)$، ووصفها $1.5\sqrt2 \approx 2.12$. وللاسترجاع: $2.12 \times (0.707, 0.707) + (2.5, 2.5) = (4, 4)$.

## جرّبها بالكود

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA

def pca(X, k):
    mean = X.mean(axis=0)
    _, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    share = S ** 2 / (S ** 2).sum()
    return (X - mean) @ Vt[:k].T, Vt[:k], mean, share

line = np.array([[1.0, 1], [2, 2], [3, 3], [4, 4]])
Z, V, _, share = pca(line, 1)
print("by hand:", np.abs(Z[-1]).round(2), "shares", np.abs(share).round(2))

X, y = load_digits(return_X_y=True)
for k in (2, 10, 21, 40):
    Z, V, mean, share = pca(X, k)
    error = np.abs(Z @ V + mean - X).mean()
    inside = cross_val_score(make_pipeline(PCA(k, random_state=0), KNeighborsClassifier(3)), X, y, cv=5).mean()
    print(f"k={k:2} variance kept={share[:k].sum():.2f} mean pixel error={error:.2f} KNN accuracy={inside:.3f}")
print(f"all 64 columns: KNN accuracy={cross_val_score(KNeighborsClassifier(3), X, y, cv=5).mean():.3f}")
```

```text
by hand: [2.12] shares [1. 0.]
k= 2 variance kept=0.29 mean pixel error=2.48 KNN accuracy=0.573
k=10 variance kept=0.74 mean pixel error=1.47 KNN accuracy=0.936
k=21 variance kept=0.90 mean pixel error=0.90 KNN accuracy=0.963
k=40 variance kept=0.99 mean pixel error=0.27 KNN accuracy=0.967
all 64 columns: KNN accuracy=0.967
```

قيمة البكسل من 0 إلى 16. مع ثلث الأعمدة تقريبًا بقيت دقة التصنيف كما هي عمليًا. لنر الرقم نفسه قبل الضغط وبعده:

```python
def show(image):
    return ["".join(" .:-=+*#@"[int(np.clip(v, 0, 16) / 2)] for v in row) for row in image.reshape(8, 8)]

small = {k: (lambda Z, V, mean, _: Z[0] @ V + mean)(*pca(X, k)) for k in (2, 10, 21)}
print("64 numbers   2          10         21")
for rows in zip(show(X[0]), *(show(small[k]) for k in small)):
    print("|" + "| |".join(rows) + "|")
```

```text
64 numbers   2          10         21
|  :*=   | |  :++.  | |  -**:  | |  :*=.. |
|  *#+#: | |  ++=-  | |  #+=+. | |  **+*: |
| .#. += | | .#:.-. | | .#. *: | | .#. *- |
| :*  == | | :*::=. | | :+  +- | | .+  =- |
| :=  == | | :=.:*: | | -+  +- | | :=  =- |
| :+  *- | | .=  *= | | :+  +: | | .+  +: |
| .#:+*  | |  +--#- | |  *=++  | |  #-=+  |
|  -*+   | |  :*#+. | |  -*+.  | |  :#+   |
```

وأخيرًا مثال على الخطر: أهم اتجاه لسؤالك قد يكون الأقل تباينًا.

```python
rng = np.random.default_rng(0)
label = rng.integers(0, 2, 500)
data = np.column_stack([rng.normal(0, 10, 500), label + rng.normal(0, 0.1, 500)])
for k in (1, 2):
    score = cross_val_score(make_pipeline(PCA(k), KNeighborsClassifier(3)), data, label, cv=5).mean()
    print(f"components={k} accuracy={score:.2f}")
```

```text
components=1 accuracy=0.47
components=2 accuracy=0.97
```

احتفظ المكون الأول بأكثر من 99% من التباين وضاعت الإجابة كلها.

## أخطاء شائعة

- **نسيان طرح المتوسط.** يشير المكون الأول عندها إلى مركز البيانات لا إلى انتشارها.
- **خلط الوحدات دون توحيد.** العمود ذو الأرقام الكبيرة يحتكر المكون الأول.
- **حساب PCA على كل البيانات قبل التقسيم.** تسرب، فضعه داخل Pipeline.
- **تفسير المكونات على أنها أشياء حقيقية.** هي مزيج رياضي قد لا يكون له اسم.

## تمارين

**1.** القيم في $S$ هي 6 و3 و2. ما نصيب المكون الأول من التباين؟

<details>
<summary>الحل</summary>

$36 / (36 + 9 + 4) = 36/49 \approx 0.73$.

</details>

**2.** 1,000 صورة من 64 رقمًا، ضغطتها إلى 10 مكونات. كم رقمًا تخزن إجمالًا؟

<details>
<summary>الحل</summary>

الوصف $1000 \times 10 = 10{,}000$، والاتجاهات $10 \times 64 = 640$، والمتوسط 64. المجموع 10,704 بدل 64,000، أي أقل بست مرات تقريبًا.

</details>

**3.** إذا وحدت مقياس العمودين في المثال الأخير، فهل ينجو الجواب مع مكون واحد؟

<details>
<summary>الحل</summary>

ليس مضمونًا. يصبح تباين العمودين متساويًا تقريبًا، فيكون المكون الأول مزيجًا منهما يحدده الارتباط العشوائي الصغير. الحل الصحيح أن تختار العدد بنتيجة التحقق.

</details>

## الخلاصة

- يدير PCA البيانات ليجد الاتجاهات الأكثر انتشارًا.
- يُحسب بطرح المتوسط ثم SVD.
- تكفي مكونات قليلة غالبًا للرسم والتسريع.
- التباين الكبير ليس دائمًا هو المعلومة المهمة.

## المراجع

1. scikit-learn، [Decomposing signals in components](https://scikit-learn.org/stable/modules/decomposition.html)
2. Shlens (2014)، [A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100)
3. Wattenberg et al. (2016)، [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/10-pca.md) · [السابق: التجميع وK-Means](../05-machine-learning/09-clustering.md) · [التالي: اختيار النموذج وضبطه](../05-machine-learning/11-model-selection.md)
<!-- /nav -->
