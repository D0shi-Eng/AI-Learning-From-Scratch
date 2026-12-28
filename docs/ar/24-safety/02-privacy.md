<!-- nav -->
[الفهرس](README.md) · [English](../../en/24-safety/02-privacy.md) · [السابق: الانحياز والعدالة](../24-safety/01-bias-and-fairness.md) · [التالي: Prompt Injection](../24-safety/03-prompt-injection.md)
<!-- /nav -->

# الخصوصية

## ماذا ستتعلم

- لماذا حذف الأسماء لا يجعل البيانات مجهولة: إعادة التعرف عبر المعرفات الضمنية.
- هجوم استنتاج العضوية: كيف يكشف النموذج نفسه من كان في بيانات تدريبه.
- الخصوصية التفاضلية: ضجيج محسوب يحمي كل فرد، وثمنه في الدقة.

## المشكلة

مستشفى يريد مشاركة بيانات المرضى مع باحثين لتدريب نموذج تشخيص. حذفوا الأسماء وأرقام الهويات. لكن بقي الرمز البريدي وتاريخ الميلاد والجنس. هل يستطيع أحد معرفة من هو المريض؟ وحتى لو لم يشاركوا البيانات، وشاركوا النموذج المدرب فقط: هل يستطيع أحد، بسؤال النموذج، معرفة أن جاره كان من المرضى؟

## مثال من الحياة

في قرية صغيرة، تقول: «امرأة في الأربعين، تسكن الحي الشمالي، ولها ثلاثة أطفال». لم تذكر اسمًا، لكن كل القرية تعرف من تقصد. كل معلومة وحدها عامة، لكن اجتماعها يحدد شخصًا واحدًا. البيانات «المجهولة» تشبه هذا: كلما زادت الأعمدة، صار كل صف فريدًا.

## الفكرة بالرسم

```mermaid
flowchart LR
    D["بيانات خاصة"] --> T["تدريب"]
    T --> M["النموذج"]
    M --> Q{"المهاجم يسأل: ما ثقتك في هذا السجل؟"}
    Q -->|"ثقة عالية جدًا"| IN["غالبًا كان في التدريب"]
    Q -->|"ثقة عادية"| OUT["غالبًا لم يكن"]
```

## الشرح

**إعادة التعرف.** «المعرفات الضمنية» أعمدة ليست اسمًا لكنها تحدد الشخص حين تجتمع: الرمز البريدي، وتاريخ الميلاد، والجنس. دراسة شهيرة وجدت أن هذه الثلاثة وحدها تحدد نحو 87% من سكان الولايات المتحدة بشكل فريد. ومن يملك سجلًا آخر فيه الأسماء مع هذه الأعمدة (كسجل الناخبين) يربط الجدولين. الحماية الأولى: تقليل الدقة (السنة بدل التاريخ الكامل، والمنطقة بدل الرمز البريدي) حتى يشترك كل شخص في صفاته مع كثيرين.

**استنتاج العضوية.** النموذج الذي يحفظ بيانات تدريبه (فرط التخصيص، الوحدة 04) يكون واثقًا جدًا من أمثلة التدريب، وأقل ثقة من أمثلة جديدة. المهاجم يستغل هذا الفرق: يعطي النموذج سجل شخص، فإذا كانت الثقة عالية جدًا، يستنتج أنه كان في التدريب. وإذا كان التدريب على مرضى السرطان، فقد كشف أن الشخص مريض. هجوم بلا أي وصول إلى البيانات نفسها.

**الخصوصية التفاضلية.** وعد رياضي: نتيجة التحليل تكاد لا تتغير سواء كان سجلك في البيانات أم لا، فلا يستطيع أحد معرفة شيء عنك بالتحديد. نحققه بإضافة ضجيج محسوب. مثال: لنشر عدد المرضى، نضيف ضجيج لابلاس بمقياس $1/\varepsilon$. سجل واحد يغير العدد بواحد فقط، والضجيج يخفي هذا الواحد. و$\varepsilon$ ميزانية الخصوصية: أصغر يعني ضجيجًا أكثر وحماية أقوى ودقة أقل. وفي تدريب النماذج، تقيد طريقة DP-SGD تأثير كل مثال بقص تدرجه، ثم تضيف ضجيجًا.

## احسبها بيدك

نريد نشر عدد المرضى (1,000) بـ$\varepsilon = 1$. ضجيج لابلاس بمقياس $1/1 = 1$: متوسط حجمه المطلق 1، فالعدد المنشور نحو $1000 \pm 1$، خطأ 0.1%. مع $\varepsilon = 0.01$: المقياس 100، والعدد نحو $1000 \pm 100$، خطأ 10%. والعدد الحقيقي لمجموعة صغيرة (5 مرضى) مع $\varepsilon = 0.1$: ضجيج نحو 10، أكبر من العدد نفسه. الخصوصية التفاضلية تحمي الأفراد جيدًا، وتصعب الإحصاءات عن المجموعات الصغيرة جدًا.

## جرّبها بالكود

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier

rng = np.random.default_rng(0)
people = 50000
postcode = rng.integers(0, 200, people)
birth_year = rng.integers(1940, 2006, people)
birth_day = rng.integers(0, 365, people)
gender = rng.integers(0, 2, people)

def unique_share(*columns):
    _, inverse, counts = np.unique(np.column_stack(columns), axis=0, return_inverse=True, return_counts=True)
    return (counts[inverse] == 1).mean()                             # نسبة من لا يشاركه أحد في هذه الصفات

print(f"unique by postcode + full birth date + gender: {unique_share(postcode, birth_year, birth_day, gender):.0%}")
print(f"unique by postcode + birth year + gender:      {unique_share(postcode, birth_year, gender):.0%}")
print(f"unique by region (postcode // 20) + decade:    {unique_share(postcode // 20, birth_year // 10, gender):.0%}")

x = rng.normal(0, 1, (4000, 10))
y = (x[:, 0] + x[:, 1] + rng.normal(0, 1.5, 4000) > 0).astype(int)
members, outsiders = np.arange(2000), np.arange(2000, 4000)          # النصف في التدريب، والنصف لم يره النموذج
for name, model in (("memorising forest", RandomForestClassifier(n_estimators=50, min_samples_leaf=1, random_state=0)),
                    ("regularised forest", RandomForestClassifier(n_estimators=50, min_samples_leaf=40, random_state=0))):
    model.fit(x[members], y[members])
    confidence = model.predict_proba(x)[np.arange(4000), y]           # ثقة النموذج في التسمية الصحيحة
    threshold = np.median(confidence)
    guess_member = confidence > threshold                            # المهاجم: ثقة عالية تعني «كان في التدريب»
    attack = (guess_member[members].mean() + (1 - guess_member[outsiders].mean())) / 2
    print(f"{name:19} train {model.score(x[members], y[members]):.2f}, test {model.score(x[outsiders], y[outsiders]):.2f}, "
          f"membership attack accuracy {attack:.2f} (0.50 = guessing)")

true_counts = {"all patients": 1000, "rare disease": 5}
for epsilon in (1.0, 0.1, 0.01):
    noise = rng.laplace(0, 1 / epsilon, (10000, 2))                  # ضجيج لابلاس بمقياس 1/ε
    errors = [np.abs(noise[:, i]).mean() / count for i, count in enumerate(true_counts.values())]
    print(f"epsilon {epsilon:<4}: mean relative error, all patients {errors[0]:.1%}, rare disease {errors[1]:.0%}")
```

```text
unique by postcode + full birth date + gender: 100%
unique by postcode + birth year + gender:      15%
unique by region (postcode // 20) + decade:    0%
memorising forest   train 1.00, test 0.72, membership attack accuracy 0.74 (0.50 = guessing)
regularised forest  train 0.78, test 0.74, membership attack accuracy 0.52 (0.50 = guessing)
epsilon 1.0 : mean relative error, all patients 0.1%, rare disease 20%
epsilon 0.1 : mean relative error, all patients 1.0%, rare disease 202%
epsilon 0.01: mean relative error, all patients 9.8%, rare disease 1983%
```

الرمز البريدي مع تاريخ الميلاد الكامل والجنس يحدد الغالبية الساحقة من 50,000 شخص في بياناتنا المصطنعة، رغم غياب أي اسم. وتقليل الدقة إلى سنة الميلاد خفض النسبة كثيرًا، والمنطقة مع العقد جعلتها شبه صفر. وفي الهجوم: الغابة التي تحفظ بيانات تدريبها (دقة تدريب كاملة) كشفت العضوية بدقة واضحة فوق التخمين، أما المنظمة فاقتربت من 0.50: الفجوة بين التدريب والاختبار هي ما يستغله المهاجم. وفي الخصوصية التفاضلية: خطأ العدد الكبير صغير حتى مع حماية قوية، أما المرض النادر فيغرق في الضجيج.

## أخطاء شائعة

- **اعتبار حذف الأسماء إخفاءً للهوية.** المعرفات الضمنية تكفي.
- **مشاركة نموذج دون التفكير في بيانات تدريبه.** النموذج نفسه يكشف العضوية.
- **فرط التخصيص.** يزيد الدقة على التدريب ويسهل الهجوم.
- **ضجيج عشوائي بلا حساب.** الخصوصية التفاضلية تحدد الضجيج من ε وحساسية الاستعلام.
- **إنفاق ميزانية الخصوصية مرات بلا حد.** كل استعلام ينفق منها؛ الاستعلامات المتكررة تكشف الحقيقة.

## تمارين

**1.** ما مقياس ضجيج لابلاس لعدد بـ$\varepsilon = 0.5$؟

<details>
<summary>الحل</summary>

$1 / 0.5 = 2$.

</details>

**2.** هجوم عضوية دقته 0.50 على نموذج. ماذا يعني؟

<details>
<summary>الحل</summary>

لا أفضل من التخمين: ثقة النموذج لا تفرق بين أمثلة التدريب والأمثلة الجديدة.

</details>

**3.** كيف تقلل خطر إعادة التعرف قبل مشاركة جدول؟

<details>
<summary>الحل</summary>

قلل دقة المعرفات الضمنية (السنة بدل التاريخ، والمنطقة بدل الرمز)، واحذف ما لا يلزم، وتأكد أن كل مجموعة صفات يشترك فيها كثيرون.

</details>

## الخلاصة

- حذف الأسماء لا يكفي؛ قسنا: المعرفات الضمنية تحدد الغالبية.
- النموذج الذي يحفظ بياناته يكشف من كان فيها.
- الخصوصية التفاضلية: ضجيج محسوب من ε، يحمي الأفراد ويصعب الإحصاءات الصغيرة.
- التنظيم يقلل فرط التخصيص ويضعف الهجوم.

## المراجع

1. Sweeney (2000)، [Simple Demographics Often Identify People Uniquely](https://dataprivacylab.org/projects/identifiability/paper1.pdf)
2. Shokri et al. (2016)، [Membership Inference Attacks against Machine Learning Models](https://arxiv.org/abs/1610.05820)
3. Abadi et al. (2016)، [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133)
4. Dwork & Roth (2014)، [The Algorithmic Foundations of Differential Privacy](https://doi.org/10.1561/0400000042)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/24-safety/02-privacy.md) · [السابق: الانحياز والعدالة](../24-safety/01-bias-and-fairness.md) · [التالي: Prompt Injection](../24-safety/03-prompt-injection.md)
<!-- /nav -->
