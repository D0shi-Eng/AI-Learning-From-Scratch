<!-- nav -->
[الفهرس](README.md) · [English](../../en/23-mlops/04-experiment-tracking.md) · [السابق: ONNX](../23-mlops/03-onnx.md) · [التالي: المراقبة والانحراف](../23-mlops/05-monitoring-and-drift.md)
<!-- /nav -->

# تتبع التجارب

## ماذا ستتعلم

- لماذا تضيع نتائج التجارب، وكيف يحفظها تتبع التجارب.
- ماذا يُسجل لكل تشغيل: الإعدادات، والمقاييس، وبصمة البيانات، وإصدار الكود.
- اختيار أفضل تجربة على بيانات التحقق، ولماذا يبقى الاختبار مختومًا حتى النهاية.

## المشكلة

جربت خلال أسبوع عشرين إعدادًا: أعماق مختلفة، ومعدلات تعلم، وتنظيفات للبيانات. أحدها أعطى دقة 94%. أيها؟ بأي نسخة من البيانات؟ هل كان قبل إصلاح الخطأ في التنظيف أم بعده؟ الملاحظات في دفتر، والأرقام في رسائل، والنماذج بأسماء مثل `model_final_v2_real.pkl`. بعد شهر، لا تستطيع إعادة النتيجة، ولا حتى التأكد أنها كانت صحيحة.

## مثال من الحياة

دفتر المختبر عند الكيميائي: كل تجربة تُسجل قبل أن تبدأ: المواد بكمياتها الدقيقة، ودرجة الحرارة، والتاريخ، ثم النتيجة. ولا تُمحى تجربة فاشلة: تُسجل لأنها معلومة أيضًا. وبعد سنوات، يستطيع أي كيميائي آخر أن يعيد التجربة من الدفتر وحده.

## الفكرة بالرسم

```mermaid
flowchart TB
    C["الإعدادات"] --> R["تشغيل"]
    D["بصمة البيانات"] --> R
    V["إصدار الكود"] --> R
    R --> M["مقاييس التحقق"]
    M --> L["سجل التجارب: سطر لكل تشغيل"]
    L --> B["اختر الأفضل على التحقق، ثم اختبر مرة"]
```

## الشرح

**ما يُسجل.** لكل تشغيل: معرف فريد، والتاريخ، وكل الإعدادات (لا «الافتراضية» فقط)، والبذرة العشوائية، وبصمة البيانات، وإصدار الكود، والمقاييس. «بصمة البيانات» رقم قصير يُحسب من محتوى البيانات نفسه (دالة تجزئة مثل SHA-256): أي تغيير، ولو رقم واحد، يغير البصمة. هكذا تعرف بيقين أن تجربتين استعملتا البيانات نفسها.

**سجل لا يُمحى.** كل تشغيل يُضاف سطرًا جديدًا إلى السجل، ولا يُعدل سطر قديم. التجارب الفاشلة تبقى: تخبرك ما جُرب ولم ينجح، فلا تكرره. وأدوات مثل MLflow وWeights & Biases تفعل هذا مع واجهات ورسوم، لكن الفكرة يمكن تنفيذها بملف نصي بسيط، سطر JSON لكل تشغيل، كما سنفعل.

**التحقق للاختيار، والاختبار للحكم.** نقسم البيانات ثلاثة أقسام (الوحدة 04): تدريب، وتحقق، واختبار. نختار أفضل إعداد بمقياس التحقق. وبيانات الاختبار تبقى «مختومة» حتى النهاية، ونستعملها مرة واحدة للنموذج المختار فقط. إذا اخترنا بالاختبار، صار رقمه متفائلًا: من بين عشرين تجربة، بعضها يبدو أفضل بالحظ على هذه العينة بالذات.

## احسبها بيدك

عشرون تجربة، دقتها الحقيقية كلها 90%، لكن قياس كل منها على 300 مثال له خطأ عشوائي بانحراف نحو 1.7 نقطة. أعلى رقم من عشرين قياسًا يقع عادة نحو 1.9 انحراف فوق المتوسط: نحو 93%. إذا اخترت بالاختبار وأعلنت 93%، فقد أعلنت حظًا لا تحسنًا. لذلك الاختبار يُستعمل مرة واحدة، بعد الاختيار.

## جرّبها بالكود

```python
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

digits = load_digits()
x_rest, x_test, y_rest, y_test = train_test_split(digits.data, digits.target, test_size=0.2, random_state=0)
x_train, x_val, y_train, y_val = train_test_split(x_rest, y_rest, test_size=0.25, random_state=0)
fingerprint = hashlib.sha256(np.ascontiguousarray(x_train).tobytes() + y_train.tobytes()).hexdigest()[:12]   # أي تغيير في البيانات يغير البصمة

log = Path(tempfile.mkdtemp()) / "runs.jsonl"

def track(params, metrics):
    entry = {"run": sum(1 for _ in log.open()) + 1 if log.exists() else 1, "data": fingerprint, "params": params, "metrics": metrics}
    with log.open("a", encoding="utf8") as f:
        f.write(json.dumps(entry) + "\n")                             # إضافة فقط؛ لا تعديل لسطر قديم

for depth in (2, 4, 6, 8, 10, 14, None):
    for leaf in (1, 5, 20):
        model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(x_train, y_train)
        track({"max_depth": depth, "min_samples_leaf": leaf, "seed": 0},
              {"train": round(model.score(x_train, y_train), 3), "val": round(model.score(x_val, y_val), 3)})

runs = [json.loads(line) for line in log.open(encoding="utf8")]
print(f"{len(runs)} runs logged, all on data {runs[0]['data']}: {all(r['data'] == fingerprint for r in runs)}")
best = max(runs, key=lambda r: r["metrics"]["val"])
worst = min(runs, key=lambda r: r["metrics"]["val"])
print("worst run:", worst["params"], worst["metrics"])
print("best run: ", best["params"], best["metrics"])
chosen = DecisionTreeClassifier(**{k: v for k, v in best["params"].items() if k != "seed"}, random_state=0).fit(x_train, y_train)
print(f"retrained from the log alone, same validation score: {round(chosen.score(x_val, y_val), 3) == best['metrics']['val']}")
print(f"test, opened once for the chosen model: {chosen.score(x_test, y_test):.3f}")

changed = x_train.copy()
changed[0, 0] += 1
print("fingerprint after changing one pixel:", hashlib.sha256(np.ascontiguousarray(changed).tobytes() + y_train.tobytes()).hexdigest()[:12] != fingerprint)
```

```text
21 runs logged, all on data 220f616ab7c2: True
worst run: {'max_depth': 2, 'min_samples_leaf': 1, 'seed': 0} {'train': 0.331, 'val': 0.289}
best run:  {'max_depth': 14, 'min_samples_leaf': 1, 'seed': 0} {'train': 1.0, 'val': 0.836}
retrained from the log alone, same validation score: True
test, opened once for the chosen model: 0.819
fingerprint after changing one pixel: True
```

سُجلت 21 تجربة، كلها على البيانات نفسها كما تثبت البصمة. أسوأها شجرة بعمق 2، وأفضلها شجرة أعمق. ومن السجل وحده أعدنا تدريب الأفضل وحصلنا على النتيجة نفسها بالضبط: هذا معنى قابلية الإعادة. ثم فتحنا الاختبار مرة واحدة. وتغيير بكسل واحد في البيانات غير البصمة، فلا يمكن خلط تجارب على بيانات مختلفة دون أن نلاحظ.

## أخطاء شائعة

- **تسجيل النتائج يدويًا بعد التجربة.** تُنسى الإعدادات والتفاصيل.
- **حذف التجارب الفاشلة.** تكررها لاحقًا دون أن تعرف.
- **بلا بصمة للبيانات.** لا تعرف هل تغيرت البيانات بين تجربتين.
- **الاختيار ببيانات الاختبار.** رقم متفائل يعكس الحظ.
- **تسجيل «الإعدادات الافتراضية» دون قيمها.** الافتراضي يتغير بين إصدارات المكتبة.

## تمارين

**1.** لماذا نسجل البذرة العشوائية؟

<details>
<summary>الحل</summary>

لأن نتائج كثير من الخوارزميات تعتمد عليها؛ بدونها لا نعيد النتيجة نفسها.

</details>

**2.** جربت 50 إعدادًا واخترت بالاختبار. هل رقم الاختبار تقدير عادل؟

<details>
<summary>الحل</summary>

لا: متفائل، لأن الاختيار من 50 يلتقط أفضلها حظًا على هذه العينة. يلزم اختبار جديد لم يُستعمل.

</details>

**3.** تجربتان لهما بصمتا بيانات مختلفتان ودقة مختلفة. ماذا تستنتج؟

<details>
<summary>الحل</summary>

لا شيء عن الإعدادات: الفرق قد يكون من البيانات. قارن فقط تجارب على البصمة نفسها.

</details>

## الخلاصة

- سجل لكل تشغيل: الإعدادات والبذرة وبصمة البيانات والمقاييس.
- السجل يُضاف إليه فقط، والتجارب الفاشلة تبقى.
- اختر بالتحقق، واختبر مرة واحدة في النهاية.
- قسنا: من السجل وحده أُعيد أفضل نموذج بالنتيجة نفسها.

## المراجع

1. Zaharia et al. (2018)، [Accelerating the Machine Learning Lifecycle with MLflow](https://people.eecs.berkeley.edu/~matei/papers/2018/ieee_mlflow.pdf)
2. Cawley & Talbot (2010)، [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.org/papers/v11/cawley10a.html)
3. Pineau et al. (2020)، [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/23-mlops/04-experiment-tracking.md) · [السابق: ONNX](../23-mlops/03-onnx.md) · [التالي: المراقبة والانحراف](../23-mlops/05-monitoring-and-drift.md)
<!-- /nav -->
