<!-- nav -->
[الفهرس](README.md) · [English](../../en/23-mlops/06-ci-for-models.md) · [السابق: المراقبة والانحراف](../23-mlops/05-monitoring-and-drift.md) · [التالي: الانحياز والعدالة](../24-safety/01-bias-and-fairness.md)
<!-- /nav -->

# CI للنماذج

## ماذا ستتعلم

- لماذا تحتاج النماذج اختبارات آلية مثل أي كود، وما الذي يختلف فيها.
- بوابة جودة: مقارنة بالنموذج الحالي، وفحص كل شريحة من البيانات، واختبارات سلوك.
- كيف تمنع البوابة نموذجًا أسوأ من الوصول إلى المستخدمين، حتى لو بدا متوسطه جيدًا.

## المشكلة

زميلك أعاد تدريب النموذج على بيانات جديدة، والدقة الكلية ارتفعت من 90% إلى 91%. فنُشر. بعد أسبوع، اشتكى المستخدمون في منطقة معينة: النموذج صار يخطئ معهم كثيرًا. المتوسط تحسن، لكن شريحة صغيرة انهارت، ولم يفحصها أحد. في البرمجيات العادية، كل تعديل يمر باختبارات آلية قبل الدمج (CI). النماذج تحتاج الشيء نفسه، لكن الاختبار «هل الناتج يساوي 4؟» لا يكفي: النموذج احتمالي، والسؤال «هل هو جيد بما يكفي، لكل الناس؟».

## مثال من الحياة

فحص سيارة قبل الترخيص: لا يكفي أن تسير السيارة. يفحصون المكابح والأنوار والإطارات والعادم، كل واحد بحد أدنى. سيارة محركها ممتاز ومكابحها معطلة ترسب. وإذا كانت السيارة الجديدة أسوأ من القديمة في المكابح، لا يعوض ذلك أنها أسرع.

## الفكرة بالرسم

```mermaid
flowchart LR
    P["طلب دمج: نموذج جديد"] --> G1{"أفضل من الحالي؟"}
    G1 -->|"لا"| X["ارفض"]
    G1 -->|"نعم"| G2{"لا شريحة تراجعت؟"}
    G2 -->|"لا"| X
    G2 -->|"نعم"| G3{"اختبارات السلوك؟"}
    G3 -->|"فشل"| X
    G3 -->|"نجاح"| OK["ادمج وانشر"]
```

## الشرح

**المقارنة بالنموذج الحالي.** الحد الأدنى الثابت (مثل «دقة فوق 85%») لا يكفي: نموذج بدقة 86% يمر، رغم أن الحالي 92%. القاعدة الأقوى: النموذج الجديد لا يدمج إلا إذا لم يكن أسوأ من الحالي، على مجموعة اختبار ثابتة لا تتغير بين المقارنات. ونسمح بهامش صغير، لأن القياس على عينة محدودة له ضجيج (الدرس 07 في الوحدة 22).

**الشرائح.** نقسم مجموعة الاختبار إلى شرائح مهمة: حسب المنطقة، أو اللغة، أو نوع الجهاز، أو الفئة. ونفحص كل شريحة وحدها. المتوسط يخفي: شريحة بـ5% من البيانات قد تنهار من 90% إلى 50% والمتوسط يتحسن. والشرائح الصغيرة غالبًا هي الفئات المهمشة أصلًا، فانهيارها ضرر حقيقي (الوحدة 24).

**اختبارات السلوك.** مستوحاة من الاختبارات العادية: أمثلة «ذهبية» يجب أن يصيبها أي نموذج، كحالات واضحة جدًا. واختبار الثبات: تغيير لا يجب أن يغير الجواب، كإضافة ضجيج صغير جدًا، لا يغيره. واختبار الاتجاه: زيادة ميزة يجب أن تدفع التنبؤ في اتجاه معروف، فلا تنعكس. هذه الاختبارات تلتقط نماذج تبدو جيدة بالأرقام لكنها تعلمت شيئًا خاطئًا.

**ما لا يدخل CI.** لا تدرب نموذجًا كبيرًا في كل طلب دمج، فهذا بطيء ومكلف. ادرب في مهمة منفصلة، واحفظ النموذج، ودع CI يفحصه. ولا تقس السرعة في CI على أجهزة مشتركة متغيرة، فالأرقام تتذبذب. ومجموعة الاختبار تُحفظ مع بصمتها (الدرس 04)، كي نعرف أن كل المقارنات على البيانات نفسها.

## احسبها بيدك

الاختبار فيه 1,000 مثال: 950 من المنطقة أ، و50 من المنطقة ب. النموذج الحالي: 90% في أ و90% في ب. الجديد: 93% في أ و50% في ب. الدقة الكلية للجديد: $(0.93 \times 950 + 0.50 \times 50) / 1000 = (883.5 + 25) / 1000 = 0.9085$. أعلى من 90%! المتوسط يقول «ادمج»، وفحص الشرائح يقول «ارفض»: المنطقة ب تراجعت 40 نقطة.

## جرّبها بالكود

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)

def make_data(n, share_b=0.05):
    region_b = rng.random(n) < share_b
    x = rng.normal(0, 1, (n, 3))
    x[:, 2] = region_b                                               # ميزة المنطقة
    score = 2 * x[:, 0] - x[:, 1] + np.where(region_b, -1.5 * x[:, 0] + 2.5 * x[:, 1], 0)   # المنطقة ب تتصرف بشكل مختلف
    return x, (score + rng.normal(0, 0.5, n) > 0).astype(int), region_b

features = lambda x: np.column_stack([x, x[:, :2] * x[:, 2:]])   # ميزات التفاعل مع المنطقة
x_train, y_train, b_train = make_data(4000, share_b=0.2)
x_test, y_test, b_test = make_data(5000, share_b=0.02)                  # مجموعة الاختبار ثابتة لكل المقارنات
current = LogisticRegression().fit(features(x_train), y_train)
candidate = LogisticRegression().fit(features(x_train[~b_train]), y_train[~b_train])   # أعيد التدريب على بيانات فقدت المنطقة ب

def gate(model, reference, margin=0.01):
    """بوابة الجودة: كل فحص يجب أن ينجح"""
    results = {}
    accuracy = lambda m, mask=slice(None): (m.predict(features(x_test[mask])) == y_test[mask]).mean()
    results["overall not worse than current"] = accuracy(model) >= accuracy(reference) - margin
    for name, mask in (("region A", ~b_test), ("region B", b_test)):
        results[f"{name} not worse than current"] = accuracy(model, mask) >= accuracy(reference, mask) - 3 * margin
    golden = np.array([[3, -3, 0], [-3, 3, 0]])
    results["golden examples right"] = list(model.predict(features(golden))) == [1, 0]
    noisy = x_test.copy()
    noisy[:, :2] += rng.normal(0, 0.01, (len(x_test), 2))
    results["tiny noise changes under 2% of answers"] = (model.predict(features(noisy)) != model.predict(features(x_test))).mean() < 0.02
    up = x_test[~b_test].copy()
    up[:, 0] += 1
    results["more of feature 0 never lowers the score in region A"] = bool(np.all(
        model.decision_function(features(up)) >= model.decision_function(features(x_test[~b_test])) - 1e-9))
    return results

for name, model in (("current", current), ("candidate", candidate)):
    overall = (model.predict(features(x_test)) == y_test).mean()
    a = (model.predict(features(x_test[~b_test])) == y_test[~b_test]).mean()
    b = (model.predict(features(x_test[b_test])) == y_test[b_test]).mean()
    print(f"{name:9}: overall {overall:.3f}, region A {a:.3f}, region B {b:.3f} ({b_test.sum()} examples)")

report = gate(candidate, current)
for check, passed in report.items():
    print(f"  {'PASS' if passed else 'FAIL'}  {check}")
print("candidate merged:", all(report.values()))
print("current model passes its own gate:", all(gate(current, current).values()))
```

```text
current  : overall 0.934, region A 0.935, region B 0.890 (91 examples)
candidate: overall 0.927, region A 0.935, region B 0.538 (91 examples)
  PASS  overall not worse than current
  PASS  region A not worse than current
  FAIL  region B not worse than current
  PASS  golden examples right
  PASS  tiny noise changes under 2% of answers
  PASS  more of feature 0 never lowers the score in region A
candidate merged: False
current model passes its own gate: True
```

المرشح الجديد دُرب على بيانات فقدت المنطقة ب. الدقة الكلية أقل من الحالي بأقل من نقطة، فالفحص الكلي ينجح. لكن فحص الشريحة يكشف انهيار المنطقة ب، فترفض البوابة الدمج. واختبارات السلوك (الأمثلة الذهبية والثبات والاتجاه) نجحت للمرشح، وهذا متوقع: تعلم المنطقة أ جيدًا، والمشكلة في شريحة لم يرها. والنموذج الحالي يجتاز بوابته، وهو فحص للبوابة نفسها: بوابة يرسب فيها النموذج الجيد بوابة معطلة.

## أخطاء شائعة

- **حد أدنى ثابت بدل المقارنة بالحالي.** نموذج أسوأ يمر لأنه فوق الحد.
- **فحص المتوسط فقط.** شريحة صغيرة تنهار دون أن يُلاحظ.
- **مجموعة اختبار تتغير بين المقارنات.** الفرق قد يكون من البيانات.
- **تدريب نموذج كبير داخل CI.** بطيء ومكلف؛ افحص نموذجًا محفوظًا.
- **بوابة لم تُختبر.** تأكد أن النموذج الجيد يجتازها وأن السيئ يرسب.

## تمارين

**1.** اختبار فيه 900 مثال من أ و100 من ب. نموذج دقته 95% في أ و40% في ب. ما الدقة الكلية؟

<details>
<summary>الحل</summary>

$(0.95 \times 900 + 0.40 \times 100) / 1000 = (855 + 40) / 1000 = 0.895$.

</details>

**2.** اقترح اختبار ثبات لنموذج يصنف مشاعر النصوص.

<details>
<summary>الحل</summary>

تغيير اسم شخص في الجملة («أحمد» إلى «سارة») لا يجب أن يغير المشاعر المتنبأ بها.

</details>

**3.** لماذا نسمح بهامش صغير عند المقارنة بالنموذج الحالي؟

<details>
<summary>الحل</summary>

لأن القياس على عينة محدودة فيه ضجيج؛ بلا هامش، قد يُرفض نموذج مساوٍ بسبب الحظ.

</details>

## الخلاصة

- البوابة تقارن بالنموذج الحالي على مجموعة اختبار ثابتة.
- افحص كل شريحة وحدها؛ قسنا: المتوسط قريب وشريحة منهارة.
- اختبارات السلوك: أمثلة ذهبية، وثبات، واتجاه.
- اختبر البوابة نفسها: الجيد يمر، والسيئ يرسب.

## المراجع

1. Breck et al. (2017)، [The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)
2. Ribeiro et al. (2020)، [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://arxiv.org/abs/2005.04118)
3. Sculley et al. (2015)، [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/23-mlops/06-ci-for-models.md) · [السابق: المراقبة والانحراف](../23-mlops/05-monitoring-and-drift.md) · [التالي: الانحياز والعدالة](../24-safety/01-bias-and-fairness.md)
<!-- /nav -->
