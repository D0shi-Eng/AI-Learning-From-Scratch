<!-- nav -->
[الفهرس](README.md) · [English](../../en/24-safety/06-model-cards.md) · [السابق: تفسير النماذج](../24-safety/05-interpretability.md) · [التالي: الإحساس والتخطيط والفعل](../25-robotics-and-world-models/01-sense-plan-act.md)
<!-- /nav -->

# بطاقة النموذج والمسؤولية

## ماذا ستتعلم

- ما هي بطاقة النموذج: وثيقة قصيرة تقول ما يفعله النموذج، ولمن، وأين يفشل.
- الأقسام الأساسية: الاستعمال المقصود، والبيانات، والأداء لكل شريحة، والقيود، والمخاطر.
- توليد بطاقة من القياسات نفسها، كي لا تقول الوثيقة شيئًا لم يُقس.

## المشكلة

نشرت نموذجًا لتصنيف الأرقام المكتوبة بخط اليد على منصة عامة. شركة بنوك حملته لقراءة الشيكات، ومطور آخر استعمله لقراءة أرقام لوحات السيارات من الكاميرات. النموذج لم يُدرب على أي من الاثنين، ولم يقس أحد أداءه عليهما. لم يكذب أحد، لكن لم يقل أحد أيضًا لمن صُمم النموذج وأين يفشل. الأدوية تأتي بنشرة: الاستعمال، والجرعة، والآثار الجانبية، ومن يجب ألا يستعمله. النماذج تحتاج نشرة مثلها.

## مثال من الحياة

الملصق الغذائي على علبة الطعام: السعرات، والمكونات، ومسببات الحساسية، وتاريخ الانتهاء. لا يقول «هذا الطعام صحي»، بل يعطيك الأرقام لتقرر بنفسك. ومسببات الحساسية مكتوبة بوضوح، لأن من يتحسس من الفول السوداني يجب أن يعرف قبل الأكل، لا بعده. بطاقة النموذج ملصق غذائي: أرقام حقيقية، وتحذيرات واضحة، لمن سيستعمله.

## الفكرة بالرسم

```mermaid
flowchart RL
    C["بطاقة النموذج"] --> U["الاستعمال المقصود وغير المقصود"]
    C --> D["البيانات: المصدر والحجم والبصمة"]
    C --> P["الأداء: كلي ولكل شريحة"]
    C --> L["القيود: أين يفشل"]
    C --> R["المخاطر والاعتبارات الأخلاقية"]
```

## الشرح

**الاستعمال المقصود.** أهم قسم، وأكثرها إهمالًا. يقول لمن صُمم النموذج ولأي مهمة، وأيضًا ما لم يُصمم له صراحة: «لقراءة الأرقام في نماذج ورقية ممسوحة؛ غير مناسب للشيكات المصرفية أو صور الكاميرات». الجملة الثانية تحمي المستخدمين أكثر من الأولى.

**البيانات والأداء.** من أين جاءت بيانات التدريب والتقييم، وكم حجمها، ومتى جُمعت، وبصمتها (الوحدة 23). ثم الأداء: لا رقم واحد، بل لكل شريحة مهمة (الوحدة 23، الدرس 06). وكل رقم يجب أن يكون قابلًا للإعادة: أي مجموعة اختبار، وأي مقياس. أرقام بلا سياق تسويق، لا توثيق.

**القيود والمخاطر.** أين يفشل النموذج، بأمثلة مقاسة: «أضعف أداء على الرقم 8»، «لم يُختبر على كتابة الأطفال». والمخاطر: ماذا يحدث إذا أخطأ، ومن يتضرر. وبطاقة صادقة تذكر نتائج سيئة بوضوح. وأفضل طريقة لضمان الصدق: توليد أقسام الأرقام آليًا من القياسات نفسها، فلا يستطيع أحد كتابة رقم أجمل من الحقيقة، وتتحدث البطاقة مع كل نسخة جديدة. و«بطاقات البيانات» (Datasheets) فكرة مكملة لتوثيق مجموعات البيانات.

## احسبها بيدك

نموذج دقته الكلية 96%. لكل رقم: الرقم 1 دقته 99%، والرقم 8 دقته 88%. البطاقة التي تكتب «دقة 96%» فقط تخفي أن واحدًا من كل ثمانية من الرقم 8 خاطئ. البطاقة الجيدة تكتب: «96% كليًا؛ أضعف شريحة: الرقم 8 بـ88%؛ لا يُنصح به حين يكون الخلط بين 8 و3 مكلفًا».

## جرّبها بالكود

```python
import hashlib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

digits = load_digits()
x_train, x_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.3, random_state=0)
# توحيد المقياس وتسامح صارم: يصل التدريب إلى الحل نفسه على كل جهاز
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000, tol=1e-10)).fit(x_train, y_train)
predicted = model.predict(x_test)

per_digit = {d: (predicted[y_test == d] == d).mean() for d in range(10)}
confusion = confusion_matrix(y_test, predicted)
np.fill_diagonal(confusion, 0)
true_digit, wrong_digit = np.unravel_index(confusion.argmax(), confusion.shape)
weakest = min(per_digit, key=per_digit.get)

measured = {                                                          # كل رقم في البطاقة يأتي من هنا، لا من الكتابة اليدوية
    "overall": (predicted == y_test).mean(),
    "weakest": (weakest, per_digit[weakest]),
    "strongest": max(per_digit.items(), key=lambda item: item[1]),
    "confusion": (true_digit, wrong_digit, confusion.max()),
    "train_size": len(x_train), "test_size": len(x_test),
    "fingerprint": hashlib.sha256(np.ascontiguousarray(x_train).tobytes()).hexdigest()[:12],
}

card = f"""# Model card: handwritten digit classifier
## Intended use
Reading single digits (0-9) from 8x8 grayscale scans of handwritten forms.
Out of scope: bank cheques, licence plates, camera photos, children's handwriting (not tested).
## Data
UCI handwritten digits via scikit-learn: {measured['train_size']} training and {measured['test_size']} test images, fingerprint {measured['fingerprint']}.
## Performance
Overall accuracy {measured['overall']:.1%} on the held-out test set.
Strongest digit: {measured['strongest'][0]} at {measured['strongest'][1]:.1%}. Weakest digit: {measured['weakest'][0]} at {measured['weakest'][1]:.1%}.
## Limitations
Most common error: true {measured['confusion'][0]} read as {measured['confusion'][1]} ({measured['confusion'][2]} times in the test set).
## Risks
A misread digit changes a number silently; route low-confidence predictions to a person when errors are costly."""

required = ["## Intended use", "Out of scope", "## Data", "## Performance", "Weakest", "## Limitations", "## Risks"]
missing = [section for section in required if section not in card]
print(card)
print("\nmissing sections:", missing)
```

```text
# Model card: handwritten digit classifier
## Intended use
Reading single digits (0-9) from 8x8 grayscale scans of handwritten forms.
Out of scope: bank cheques, licence plates, camera photos, children's handwriting (not tested).
## Data
UCI handwritten digits via scikit-learn: 1257 training and 540 test images, fingerprint 24306472c89c.
## Performance
Overall accuracy 95.9% on the held-out test set.
Strongest digit: 0 at 100.0%. Weakest digit: 8 at 90.2%.
## Limitations
Most common error: true 5 read as 9 (3 times in the test set).
## Risks
A misread digit changes a number silently; route low-confidence predictions to a person when errors are costly.

missing sections: []
```

البطاقة وُلدت من القياسات مباشرة: الدقة الكلية، وأقوى رقم وأضعفه، والخطأ الأكثر تكرارًا بالضبط، وحجم البيانات وبصمتها. لم يُكتب رقم واحد باليد، فإذا أُعيد تدريب النموذج تتحدث البطاقة وحدها. وقسم «خارج النطاق» يحذر صراحة من الشيكات واللوحات، وهو ما كان سيمنع الحادثين في المشكلة. والفحص في النهاية يتأكد أن لا قسم أساسيًا مفقود: يمكن وضعه في CI (الوحدة 23) فلا يُنشر نموذج بلا بطاقة كاملة.

## أخطاء شائعة

- **بطاقة برقم واحد للأداء.** اعرض الشرائح وأضعفها.
- **غياب «خارج النطاق».** المستخدمون يستعملون النموذج لما لم يُصمم له.
- **أرقام مكتوبة باليد.** تتقادم وقد تُجمّل؛ ولّدها من القياس.
- **إخفاء النتائج السيئة.** البطاقة للمستخدم، لا للتسويق.
- **بطاقة لا تتحدث مع النسخ الجديدة.** وثيقة قديمة أسوأ من لا وثيقة.

## تمارين

**1.** اكتب جملة «خارج النطاق» لنموذج يكشف الرسائل المزعجة في البريد الإنجليزي.

<details>
<summary>الحل</summary>

مثال: «غير مختبر على لغات غير الإنجليزية ولا على الرسائل النصية القصيرة أو منصات التواصل؛ لا يُستعمل لحذف الرسائل تلقائيًا دون مراجعة».

</details>

**2.** لماذا نضع بصمة البيانات في البطاقة؟

<details>
<summary>الحل</summary>

كي يعرف القارئ أي بيانات أنتجت هذه الأرقام بالضبط، ويتأكد أن نسختين قيستا على البيانات نفسها.

</details>

**3.** أضف إلى الفحص قسمًا إلزاميًا عن «من يتضرر عند الخطأ».

<details>
<summary>الحل</summary>

قسم `"## Risks"` موجود أصلًا؛ أضف نصًا مطلوبًا مثل `"harmed"` إلى قائمة `required`، واكتب الجملة في قسم المخاطر.

</details>

## الخلاصة

- بطاقة النموذج: الاستعمال المقصود وغير المقصود، والبيانات، والأداء لكل شريحة، والقيود، والمخاطر.
- «خارج النطاق» يحمي المستخدمين أكثر من أي قسم آخر.
- ولّد الأرقام من القياس، وافحص اكتمال البطاقة في CI.

## المراجع

1. Mitchell et al. (2018)، [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)
2. Gebru et al. (2018)، [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
3. Hugging Face، [Model cards](https://huggingface.co/docs/hub/model-cards)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/24-safety/06-model-cards.md) · [السابق: تفسير النماذج](../24-safety/05-interpretability.md) · [التالي: الإحساس والتخطيط والفعل](../25-robotics-and-world-models/01-sense-plan-act.md)
<!-- /nav -->
