<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/09-clustering.md) · [السابق: آلات المتجهات الداعمة](../05-machine-learning/08-svm.md) · [التالي: تقليل الأبعاد وPCA](../05-machine-learning/10-pca.md)
<!-- /nav -->

# التجميع وK-Means

## ماذا ستتعلم

- اكتشاف مجموعات في بيانات ليس لها أجوبة.
- كتابة خوارزمية K-Means من الصفر.
- اختيار عدد المجموعات، ومعرفة متى تكون المجموعات وهمًا.

## المشكلة

لديك 10,000 عميل ولا يوجد عمود يقول «نوع العميل». تشك في أن هناك أنماطًا: من يشتري كثيرًا بمبالغ صغيرة، ومن يشتري مرة في السنة بمبلغ كبير. كل ما درسناه حتى الآن يحتاج إلى أجوبة صحيحة ليتعلم منها. هنا لا توجد أجوبة، ونريد من الخوارزمية أن تقترح التقسيم بنفسها.

## مثال من الحياة

تريد أن تضع ثلاثة أكشاك قهوة في ساحة مزدحمة. تضعها أولًا في أماكن عشوائية، فيذهب كل شخص إلى الأقرب إليه. ثم تنقل كل كشك إلى منتصف زبائنه. يتغير الأقرب لبعض الناس، فتنقلها مرة أخرى. بعد عدة جولات لا يتحرك شيء. هذه خوارزمية K-Means كاملة.

## الفكرة بالرسم

```mermaid
flowchart TB
    A["اختر k مراكز"] --> B["ألحق كل نقطة بأقرب مركز"]
    B --> C["انقل كل مركز إلى متوسط نقاطه"]
    C --> D{"هل تغير شيء؟"}
    D -->|"نعم"| B
    D -->|"لا"| E["انتهى"]
```

## الشرح

**ماذا تحسّن الخوارزمية؟** مجموع مربعات المسافات بين كل نقطة ومركزها، ويسمى Inertia. كل واحدة من الخطوتين تقلله أو تبقيه كما هو، فلا بد أن تتوقف. لكنها قد تتوقف عند حل غير جيد إذا كانت البداية سيئة. لذلك نعيدها عدة مرات من بدايات مختلفة ونأخذ الأفضل، ونختار المراكز الأولى متباعدة بطريقة **k-means++**.

**كيف نختار k؟** لا يوجد جواب واحد صحيح دائمًا. لا تختر أقل Inertia، لأنها تنخفض عادة كلما زاد k، وتصبح صفرًا عندما تكون كل نقطة مجموعة. من المقاييس المفيدة **Silhouette**: يقارن لكل نقطة بُعدها عن مجموعتها ببعدها عن أقرب مجموعة أخرى. القيمة 1 فصل واضح، و0 تداخل. والمقياس الأهم هو الفائدة: هل ستعامل المجموعات بطرق مختلفة فعلًا؟

**حدود K-Means.** يفترض أن المجموعات كروية ومتقاربة الحجم، ويجبر كل نقطة على الانتماء، حتى الشاذة. بديلان مهمان:

- **DBSCAN:** يجمع النقاط المتجاورة بكثافة، ويجد أي شكل، ويترك النقاط البعيدة دون مجموعة. ولا تحدد له k بل مسافة الجوار.
- **التجميع الهرمي:** يدمج أقرب مجموعتين مرة بعد مرة، ويعطيك شجرة تقطعها عند المستوى الذي يناسبك.

**تحذير مهم.** K-Means يعطيك k مجموعات **دائمًا**، حتى من ضجيج عشوائي لا بنية فيه. وجود مجموعات في المخرج ليس دليلًا على وجودها في الواقع. سنرى ذلك في الكود.

ويستخدم التجميع أيضًا في ضغط الصور (كل لون إلى أقرب 16 لونًا)، وفي تسريع البحث عن المتجهات المتشابهة، وفي تنظيم آلاف التعليقات بعد تحويلها إلى متجهات.

## احسبها بيدك

نقاط على خط: 1، 2، 9، 10. نبدأ بمركزين سيئين: 1 و2.

- الجولة 1: النقطة 1 للمركز الأول، والبقية (2، 9، 10) للثاني. المركزان الجديدان: 1 و7.
- الجولة 2: النقطة 2 أقرب إلى 1 (مسافة 1) من 7 (مسافة 5) فتنتقل. المركزان: 1.5 و9.5.
- الجولة 3: لا يتغير شيء. و$\text{Inertia} = 4 \times 0.5^2 = 1$.

## جرّبها بالكود

```python
import numpy as np

def kmeans(points, centres):
    while True:
        distance = ((points[:, None] - centres[None]) ** 2).sum(axis=2)
        group = distance.argmin(axis=1)
        moved = np.array([points[group == k].mean(axis=0) if (group == k).any() else centres[k] for k in range(len(centres))])
        if np.allclose(moved, centres):
            return group, centres, distance.min(axis=1).sum()
        centres = moved

line = np.array([[1.0], [2.0], [9.0], [10.0]])
group, centres, inertia = kmeans(line, line[:2])
print("by hand:", centres.ravel(), "inertia", inertia)

rng = np.random.default_rng(0)
blobs = np.vstack([rng.normal(c, 0.6, (100, 2)) for c in [(0, 0), (4, 0), (0, 4), (4, 4)]])
runs = [kmeans(blobs, blobs[rng.choice(400, 4, replace=False)])[2] for _ in range(20)]
print(f"20 random starts: best={min(runs):.0f} worst={max(runs):.0f}")
```

```text
by hand: [1.5 9.5] inertia 1.0
20 random starts: best=287 worst=1052
```

البيانات نفسها والخوارزمية نفسها، والفرق في البداية وحدها. لذلك لا تكتف بتشغيل واحد. والآن نختار k، ونجرب الضجيج، ونجرب شكلًا غير كروي:

```python
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score

noise = rng.uniform(0, 4, (400, 2))
for name, data in [("blobs", blobs), ("noise", noise)]:
    s = {k: silhouette_score(data, KMeans(k, n_init=10, random_state=0).fit_predict(data)) for k in range(2, 7)}
    print(name, {k: round(float(v), 2) for k, v in s.items()})

moons, truth = make_moons(400, noise=0.05, random_state=0)
print("moons K-Means:", round(adjusted_rand_score(truth, KMeans(2, n_init=10, random_state=0).fit_predict(moons)), 2),
      "DBSCAN:", round(adjusted_rand_score(truth, DBSCAN(eps=0.2).fit_predict(moons)), 2))
```

```text
blobs {2: 0.47, 3: 0.54, 4: 0.71, 5: 0.61, 6: 0.52}
noise {2: 0.37, 3: 0.4, 4: 0.42, 5: 0.4, 6: 0.4}
moons K-Means: 0.27 DBSCAN: 1.0
```

ارتفع Silhouette بوضوح عند 4 في المجموعات الحقيقية. أما الضجيج فأعطى قيمًا متوسطة متقاربة دون قمة واضحة، مع أن K-Means قسمه بكل ثقة. وفي الهلالين فشل K-Means ونجح DBSCAN.

## أخطاء شائعة

- **نسيان توحيد القياس.** عمود الراتب سيقرر المجموعات وحده.
- **اختيار k بأقل Inertia.** ستختار دائمًا أكبر k.
- **تصديق المجموعات دون فحص.** اقرأ أمثلة من كل مجموعة، وأعد التجميع على نصف البيانات لترى هل تثبت.
- **إطلاق أسماء على مجموعات من الناس ثم معاملتها كحقائق.** الاسم من عندك، لا من البيانات.

## تمارين

**1.** نقاط: 0، 2، 10، 12، والمركزان 0 و10. احسب المركزين بعد جولة، ثم Inertia.

<details>
<summary>الحل</summary>

المركزان 1 و11. وكل نقطة تبعد 1 عن مركزها، فتكون $\text{Inertia} = 4$.

</details>

**2.** لماذا لا نستطيع أن نحسب «دقة» التجميع مع عملاء حقيقيين؟

<details>
<summary>الحل</summary>

لأنه لا يوجد جواب صحيح نقارن به. نقيس التماسك والثبات والفائدة العملية بدل ذلك.

</details>

**3.** كيف تستخدم K-Means لضغط صورة إلى 16 لونًا؟

<details>
<summary>الحل</summary>

عامل كل بكسل كنقطة من ثلاثة أرقام (RGB)، وجمّع مع k=16، ثم خزّن لكل بكسل رقم مجموعته (4 بتات بدل 24) مع جدول الألوان الستة عشر.

</details>

## الخلاصة

- التجميع يقترح مجموعات دون أجوبة.
- K-Means يكرر خطوتين: ألحق ثم انقل.
- أعده من عدة بدايات، واختر k بالمقياس والفائدة.
- يعطيك مجموعات دائمًا، فتحقق أنها حقيقية.

## المراجع

1. scikit-learn، [Clustering](https://scikit-learn.org/stable/modules/clustering.html)
2. Arthur, Vassilvitskii (2007)، [k-means++: The Advantages of Careful Seeding](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)
3. James et al.، [An Introduction to Statistical Learning](https://www.statlearning.com/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/09-clustering.md) · [السابق: آلات المتجهات الداعمة](../05-machine-learning/08-svm.md) · [التالي: تقليل الأبعاد وPCA](../05-machine-learning/10-pca.md)
<!-- /nav -->
