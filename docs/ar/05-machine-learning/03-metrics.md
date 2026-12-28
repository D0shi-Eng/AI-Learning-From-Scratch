<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/03-metrics.md) · [السابق: الانحدار اللوجستي والتصنيف](../05-machine-learning/02-logistic-regression.md) · [التالي: فرط التعلم والتنظيم](../05-machine-learning/04-overfitting.md)
<!-- /nav -->

# مقاييس التقييم: أبعد من الدقة

## ماذا ستتعلم

- لماذا تخدعك الدقة، وما البدائل.
- مصفوفة الالتباس، وPrecision وRecall وF1.
- اختيار المقياس من تكلفة الخطأ لا من العادة.

## المشكلة

بنى فريق كاشف احتيال دقته 99.9%، واحتفلوا به. ثم اكتشفوا أنه يقول «سليمة» لكل عملية، ولم يمسك محتالًا واحدًا. السبب أن عملية واحدة فقط من كل ألف احتيال. الدقة صحيحة حسابيًا ولا فائدة منها. المقياس الخاطئ يجعلك تحسّن الشيء الخاطئ.

## مثال من الحياة

صياد يلقي شبكته. السؤال الأول: كم من السمك الموجود في البحيرة اصطاد؟ هذا هو **Recall**. والسؤال الثاني: كم مما في الشبكة سمك فعلًا، وكم منه أحذية قديمة؟ هذا هو **Precision**. شبكة ضخمة تصيد كل السمك وكل القمامة: الأول مرتفع والثاني منخفض. وسنارة دقيقة تصيد سمكة واحدة مؤكدة: العكس.

## الفكرة بالرسم

```mermaid
flowchart RL
    A["كل الحالات"] --> P["إيجابية فعلًا"]
    A --> N["سلبية فعلًا"]
    P --> TP["قال نعم: إصابة TP"]
    P --> FN["قال لا: تفويت FN"]
    N --> FP["قال نعم: إنذار كاذب FP"]
    N --> TN["قال لا: رفض صحيح TN"]
```

## الشرح

**مصفوفة الالتباس (Confusion matrix)** تعد الحالات الأربع التي في الرسم. كل مقاييس التصنيف تُحسب منها، فابدأ بها دائمًا قبل أي رقم ملخص.

| المقياس | المعادلة | السؤال الذي يجيب عنه |
|---|---|---|
| الدقة (Accuracy) | $\frac{TP+TN}{\text{all}}$ | كم مرة أصاب إجمالًا؟ |
| Precision | $\frac{TP}{TP+FP}$ | إذا قال نعم، فهل أصدقه؟ |
| Recall | $\frac{TP}{TP+FN}$ | كم من الحالات الحقيقية وجد؟ |
| F1 | $\frac{2 \cdot P \cdot R}{P + R}$ | هل الاثنان جيدان معًا؟ |

تُترجم Accuracy وPrecision كلتاهما إلى «دقة» في كثير من الكتب، لذلك نبقي Precision وRecall بالإنجليزية تجنبًا للبس.

**لماذا المتوسط التوافقي في F1؟** لأنه يميل إلى القيمة الأصغر. نموذج Precision فيه 1.0 وRecall فيه 0.02 متوسطه العادي 0.51، وهذا يبدو مقبولًا، أما F1 فهو 0.04، وهذا هو الوصف الصادق.

**المقايضة.** عندما ترفع حد القرار يصبح النموذج أكثر حذرًا، فيرتفع Precision في الغالب وينخفض Recall. منحنى **Precision-Recall** يعرض كل الحدود الممكنة، والمساحة تحته (Average precision) تلخص جودة الترتيب في رقم واحد. ومقياس **ROC-AUC** هو احتمال أن يعطي النموذج حالة إيجابية عشوائية درجة أعلى من حالة سلبية عشوائية. لكنه قد يبدو جميلًا جدًا مع الأحداث النادرة، فالمنحنى الأول أصدق عندها.

**أكثر من صنفين.** احسب المقياس لكل صنف وحده. المتوسط البسيط (Macro) يعطي كل صنف الوزن نفسه، فيكشف الضعف في الأصناف النادرة. والمتوسط المرجح (Weighted) يتبع الأصناف الكبيرة وقد يخفي ذلك الضعف.

**الأرقام المستمرة.** استخدم متوسط الخطأ المطلق إذا أردت رقمًا سهل الشرح، وجذر متوسط المربعات (RMSE) إذا كانت الأخطاء الكبيرة أسوأ بكثير من الصغيرة.

## احسبها بيدك

1,000 مريض، منهم 50 مصابًا. كشف النموذج 40 منهم، وأخطأ في 20 سليمًا:

- TP = 40، وFN = 10، وFP = 20، وTN = 930.
- الدقة: $970/1000 = 0.97$. ونموذج يقول «سليم» دائمًا دقته 0.95!
- Precision: $40/60 \approx 0.67$. وRecall: $40/50 = 0.80$.
- F1: $2 \times 0.667 \times 0.8 / 1.467 \approx 0.73$.

## جرّبها بالكود

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

def scores(truth, said):
    tp = int((said & truth).sum()); fp = int((said & ~truth).sum()); fn = int((~said & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1

hand = np.repeat([True, True, False, False], [40, 10, 20, 930])
print("by hand:", [round(v, 3) for v in scores(hand, np.repeat([True, False, True, False], [40, 10, 20, 930]))])

X, y = make_classification(20_000, 10, n_informative=4, weights=[0.98], class_sep=2.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y == 1, test_size=0.5, stratify=y, random_state=0)
p = LogisticRegression().fit(X_train, y_train).predict_proba(X_test)[:, 1]

for name, said in [("always no", np.zeros(len(p), bool)), ("cut 0.5", p > 0.5), ("cut 0.1", p > 0.1)]:
    precision, recall, f1 = scores(y_test, said)
    assert abs(f1 - f1_score(y_test, said)) < 1e-9
    print(f"{name:10} accuracy={(said == y_test).mean():.3f} precision={precision:.2f} recall={recall:.2f} f1={f1:.2f}")
print(f"ROC-AUC={roc_auc_score(y_test, p):.2f} average precision={average_precision_score(y_test, p):.2f}")
```

```text
by hand: [0.667, 0.8, 0.727]
always no  accuracy=0.976 precision=0.00 recall=0.00 f1=0.00
cut 0.5    accuracy=0.983 precision=0.97 recall=0.32 f1=0.48
cut 0.1    accuracy=0.972 precision=0.42 recall=0.49 f1=0.45
ROC-AUC=0.78 average precision=0.49
```

النموذج الذي يقول «لا» دائمًا دقته عالية وF1 فيه صفر. وخفض الحد من 0.5 إلى 0.1 خفّض الدقة قليلًا، لكنه وجد حالات أكثر، وثمن ذلك هبوط Precision بشدة. ولاحظ الفجوة بين ROC-AUC ومتوسط Precision للنموذج نفسه: الأول متفائل لأن الحالات السلبية كثيرة جدًا.

## أخطاء شائعة

- **ذكر الدقة وحدها** مع أصناف غير متوازنة.
- **مقارنة F1 لنموذجين بحدين لم يُضبطا.** اضبط حد كل نموذج على التحقق أولًا.
- **اختيار المقياس بعد رؤية النتائج.** حدده قبل التجربة، وإلا اخترت ما يجعلك تبدو جيدًا.
- **نسيان أن Precision يتغير مع ندرة الحدث.** النموذج نفسه يعطي قيمة أقل إذا أصبحت الحالات أندر.

## تمارين

**1.** أي مقياس أهم: لكشف التسربات في محطة غاز؟ ولترشيح فيديو للمشاهدة؟

<details>
<summary>الحل</summary>

للغاز Recall، لأن تفويت تسرب كارثة. وللفيديو Precision في المقترحات الأولى، لأن المستخدم يرى خمسة فقط ولا يضره ما لم يُعرض.

</details>

**2.** احسب F1 لنموذج Precision فيه 0.9 وRecall فيه 0.3.

<details>
<summary>الحل</summary>

$2 \times 0.27 / 1.2 = 0.45$. أقرب إلى القيمة الأصغر من المتوسط العادي 0.6.

</details>

**3.** انتقل المثال اليدوي إلى مدينة فيها 5 مصابين فقط من كل 1,000. بنسب الكشف والإنذار الكاذب نفسها، كم يصبح Precision؟

<details>
<summary>الحل</summary>

الإصابات $5 \times 0.8 = 4$. ونسبة الإنذار الكاذب $20/950 \approx 0.021$، فالإنذارات $995 \times 0.021 \approx 21$. الناتج $4/25 = 0.16$. النموذج لم يتغير، والعالم تغير.

</details>

## الخلاصة

- ابدأ بمصفوفة الالتباس، وقارن بنموذج ساذج.
- يسأل Precision عن صدق «نعم»، ويسأل Recall عن نسبة ما وُجد.
- يكشف F1 ضعف أحدهما.
- اختر المقياس من تكلفة الخطأ، وقبل التجربة.

## المراجع

1. scikit-learn، [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
2. Google، [Machine Learning Crash Course: Classification](https://developers.google.com/machine-learning/crash-course/classification)
3. Saito, Rehmsmeier (2015)، [The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets](https://doi.org/10.1371/journal.pone.0118432)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/05-machine-learning/03-metrics.md) · [السابق: الانحدار اللوجستي والتصنيف](../05-machine-learning/02-logistic-regression.md) · [التالي: فرط التعلم والتنظيم](../05-machine-learning/04-overfitting.md)
<!-- /nav -->
