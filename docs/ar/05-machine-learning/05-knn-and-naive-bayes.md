<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/05-knn-and-naive-bayes.md) · [السابق: فرط التعلم والتنظيم](../05-machine-learning/04-overfitting.md) · [التالي: أشجار القرار](../05-machine-learning/06-decision-trees.md)
<!-- /nav -->

# KNN وNaive Bayes

## ماذا ستتعلم

- نموذجان مختلفان تمامًا: واحد يتذكر كل شيء، وآخر يعد فقط.
- كتابة كل منهما في أقل من عشرة أسطر.
- متى يتفوق النموذج البسيط على المعقد.

## المشكلة

لا يحتاج كل مشروع إلى شبكة عصبية. أحيانًا لديك 200 مثال فقط، أو تريد نتيجة أولى خلال ساعة، أو تريد خط أساس محترمًا تقارن به. هذان النموذجان يدربان في أجزاء من الثانية، ويسهل شرحهما لأي شخص، وكثيرًا ما تكون نتيجتهما قريبة من نماذج أعقد بكثير.

## مثال من الحياة

انتقلت إلى حي جديد وتريد أن تعرف سعر إيجار شقتك. تسأل خمسة جيران شققهم تشبه شقتك وتأخذ المتوسط. هذا هو **KNN**: قل لي من جيرانك أقل لك من أنت. أما المحقق الذي يجمع القرائن فيقول: «معطف مبلل، ومظلة، وحذاء عليه طين»، وكل قرينة ترفع احتمال المطر. هذا هو **Naive Bayes**: يجمع الأدلة واحدًا واحدًا.

## الفكرة بالرسم

```mermaid
flowchart TB
    N["مثال جديد"] --> K["KNN"]
    N --> B["Naive Bayes"]
    K --> K1["قس المسافة إلى كل الأمثلة"]
    K1 --> K2["صوّت أقرب k"]
    B --> B1["احتمال كل دليل في كل صنف"]
    B1 --> B2["اجمع اللوغاريتمات واختر الأكبر"]
```

## الشرح

**KNN (أقرب الجيران).** لا يوجد تدريب: نحفظ البيانات فقط. عند التوقع نقيس المسافة بين المثال الجديد وكل الأمثلة، ونأخذ أقرب $k$ منها، ونصوت بينها. للأرقام نأخذ المتوسط بدل التصويت.

اختيار $k$ هو توازن الحفظ نفسه من الدرس الماضي. مع $k=1$ يتأثر النموذج بكل مثال خاطئ. ومع $k$ يساوي عدد البيانات يجيب دائمًا بالأغلبية. اختره على بيانات التحقق، والعدد الفردي يمنع التعادل بين صنفين.

عيوبه ثلاثة. التوقع بطيء مع البيانات الكبيرة. ويحتاج إلى توحيد القياس لأن المسافة تتأثر بالوحدات. ويعاني من **لعنة الأبعاد** (Curse of dimensionality): مع مئات الخصائص تصبح كل النقاط بعيدة بالمقدار نفسه تقريبًا، فتفقد كلمة «أقرب» معناها.

الفكرة نفسها تعيش اليوم في محركات البحث الدلالي وأنظمة RAG: نبحث عن أقرب المتجهات، مع فهارس ذكية تتجنب قياس كل المسافات.

**Naive Bayes.** يستخدم قاعدة بايز: احتمال الصنف إذا رأينا هذه الكلمات يتناسب مع احتمال الصنف مضروبًا في احتمال كل كلمة داخله:

$$P(\text{class} \mid w_1, \dots, w_n) \propto P(\text{class}) \prod_i P(w_i \mid \text{class})$$

كلمة **ساذج** (Naive) تأتي من افتراض أن الكلمات مستقلة، وهو خطأ واضح: كلمة «صباح» تجلب «الخير». ومع ذلك يعمل النموذج جيدًا في التصنيف، لأنه يحتاج فقط إلى أن يكون الصنف الصحيح أعلى من غيره، لا إلى أن تكون الاحتمالات دقيقة. لا تثق إذن بأرقام الثقة التي يعطيها.

نحتاج إلى حيلتين رأيتهما في وحدة الرياضيات. نجمع **اللوغاريتمات** بدل ضرب الاحتمالات. ونضيف 1 إلى كل عداد (**Smoothing**) كي لا تلغي كلمة لم نرها كل الأدلة الأخرى.

## جرّبها بالكود

```python
import numpy as np
from collections import Counter
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def knn_predict(X_train, y_train, X, k):
    distance = ((X[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
    return np.array([Counter(row.tolist()).most_common(1)[0][0] for row in y_train[nearest]])

X, y = load_digits(return_X_y=True)                         # صور أرقام 8×8
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=400, random_state=0, stratify=y)
for k in (1, 5, 101, 1001):
    print(f"k={k:4} accuracy={(knn_predict(X_train, y_train, X_test, k) == y_test).mean():.3f}")
```

```text
k=   1 accuracy=0.983
k=   5 accuracy=0.980
k= 101 accuracy=0.915
k=1001 accuracy=0.520
```

دون أي تدريب ميّز النموذج معظم الأرقام المكتوبة بخط اليد. والآن مصنف رسائل بالعد:

```python
import math

messages = [
    ("win a free prize now", "spam"), ("free money click now", "spam"), ("claim your free prize", "spam"),
    ("meeting moved to monday", "ok"), ("lunch on monday", "ok"), ("please send the report now", "ok"),
    ("your report looks good", "ok"),
]
words = {c: Counter(w for text, label in messages if label == c for w in text.split()) for c in ("spam", "ok")}
vocabulary = set().union(*words.values())

def score(text, c):
    total = math.log(sum(label == c for _, label in messages) / len(messages))
    size = sum(words[c].values()) + len(vocabulary)
    return total + sum(math.log((words[c][w] + 1) / size) for w in text.split() if w in vocabulary)

for text in ("free prize", "send the monday report", "free lunch on monday", "hello"):
    s = {c: score(text, c) for c in words}
    print(f"{text:24} -> {max(s, key=s.get):5}", {c: round(v, 1) for c, v in s.items()})
```

```text
free prize               -> spam  {'spam': -5.4, 'ok': -7.8}
send the monday report   -> ok    {'spam': -15.0, 'ok': -11.4}
free lunch on monday     -> ok    {'spam': -13.6, 'ok': -12.5}
hello                    -> ok    {'spam': -0.8, 'ok': -0.6}
```

الرسالة الثالثة فيها `free` ومع ذلك صُنفت سليمة، لأن بقية الأدلة أقوى. والرسالة الأخيرة لا تحتوي كلمة معروفة، فاختار النموذج الصنف الأكثر شيوعًا.

## أخطاء شائعة

- **استخدام KNN دون توحيد القياس** لخصائص بوحدات مختلفة.
- **نسيان Smoothing.** كلمة جديدة واحدة تجعل الاحتمال صفرًا.
- **الثقة باحتمالات Naive Bayes.** تميل إلى التطرف نحو 0 أو 1.
- **احتقار النماذج البسيطة.** ابدأ بها دائمًا، فقد تكفيك.

## تمارين

**1.** أقرب خمسة جيران لمثال أصنافهم: قطة، كلب، قطة، قطة، كلب. ما التوقع مع k=1 وk=5؟

<details>
<summary>الحل</summary>

قطة في الحالتين: الأقرب قطة، والأغلبية 3 من 5 قطط.

</details>

**2.** كم مسافة يحسب KNN لتصنيف 1,000 مثال جديد مع مليون مثال محفوظ؟ ولماذا يهمك ذلك؟

<details>
<summary>الحل</summary>

مليار مسافة. النموذج الذي «لا يحتاج إلى تدريب» يدفع الثمن عند كل استخدام. لذلك توجد فهارس تقريبية مثل HNSW.

</details>

**3.** احذف `+ 1` من الكود وجرب الرسالة `free lunch on monday`. ماذا يحدث؟

<details>
<summary>الحل</summary>

يظهر خطأ `ValueError` لأن `log(0)` غير معرّف: كلمة `lunch` لم تظهر في الرسائل المزعجة، و`free` لم تظهر في السليمة. فيستحيل الصنفان معًا.

</details>

## الخلاصة

- KNN يحفظ البيانات ويصوت بين الأقرب.
- اختيار k توازن بين الحفظ والتبسيط الزائد.
- Naive Bayes يجمع لوغاريتمات الأدلة مفترضًا استقلالها.
- كلاهما خط أساس ممتاز وسريع.

## المراجع

1. scikit-learn، [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)
2. scikit-learn، [Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)
3. Malkov, Yashunin (2016)، [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/05-knn-and-naive-bayes.md) · [السابق: فرط التعلم والتنظيم](../05-machine-learning/04-overfitting.md) · [التالي: أشجار القرار](../05-machine-learning/06-decision-trees.md)
<!-- /nav -->
