<!-- nav -->
[الفهرس](README.md) · [English](../../en/04-data/07-pipelines.md) · [السابق: وسم البيانات وجودتها](../04-data/06-labeling.md) · [التالي: الانحدار الخطي](../05-machine-learning/01-linear-regression.md)
<!-- /nav -->

# بناء خط بيانات قابل للإعادة

## ماذا ستتعلم

- بناء خط بيانات يعطي النتيجة نفسها كلما شغلته.
- اكتشاف تغير الملفات ببصمة رقمية.
- وضع فحوص توقف البيانات التالفة قبل أن تصل إلى التدريب.

## المشكلة

نجح نموذجك الشهر الماضي. اليوم أعدت التدريب بالكود نفسه فجاءت النتيجة أسوأ. هل تغيرت البيانات؟ أم التقسيم؟ أم حذفت بيدك صفوفًا في Excel ونسيت؟ إذا كان بين الملف الخام والنموذج خطوة واحدة يدوية فلن تعرف الجواب أبدًا. وفي البحث العلمي، النتيجة التي لا تتكرر ليست نتيجة.

## مثال من الحياة

مصنع ألبان: يدخل الحليب من جهة، ويمر على محطات ثابتة: فحص، ثم تعقيم، ثم تعبئة. لكل عبوة رقم يدلك على المزرعة واليوم. إذا ظهرت مشكلة عرفوا مصدرها في دقائق. ولو كان كل عامل يضيف شيئًا بحسب مزاجه لاستحال ذلك. خط البيانات مصنع مثله، ومحطاته دوال.

## الفكرة بالرسم

```mermaid
flowchart TB
    R["خام، لا يُعدّل"] --> V["فحص"]
    V -->|"تالف"| S["توقف مع سبب واضح"]
    V --> C["تنظيف"]
    C --> P["تقسيم ببصمة ثابتة"]
    P --> O["ملفات جاهزة وبيان"]
```

## الشرح

**أربعة مبادئ:**

1. **الخام مقدس.** ضع الملفات الأصلية في `data/raw` ولا تعدلها. كل ما بعدها يمكن حذفه وإعادة إنتاجه.
2. **كل خطوة كود.** لا نقرات ولا تعديل يدوي. وإذا احتجت إلى تصحيح يدوي فاكتبه في ملف تصحيحات يقرؤه الكود.
3. **النتيجة حتمية.** المدخل نفسه يعطي المخرج نفسه، حتى في ترتيب الصفوف. ثبت البذرة العشوائية ورتب قبل أن تحفظ.
4. **افشل مبكرًا وبوضوح.** توقف الآن برسالة أفضل من نموذج سيئ بعد عشر ساعات.

**البصمة (Hash).** دالة مثل SHA-256 تأخذ ملفًا من أي حجم وتعطي نصًا قصيرًا ثابت الطول. إذا تغير حرف واحد تغيرت البصمة كلها. سجل بصمة كل ملف مع نتائج التجربة، فتعرف بعد سنة هل البيانات هي نفسها.

**التقسيم بالبصمة.** التقسيم العشوائي بالبذرة يتغير كله إذا أضفت صفًا واحدًا، فتنتقل أمثلة من الاختبار إلى التدريب. البديل أن تحسب بصمة **معرّف** كل مثال، وتضعه في الاختبار إذا وقعت البصمة في أول 20%. كل مثال يبقى في قسمه إلى الأبد مهما أضفت بعده. وإذا كان المعرّف هو رقم المريض فقد حللت تسرب المجموعات أيضًا.

**الفحوص (Validation).** اكتب ما تفترضه عن البيانات: الأعمدة الموجودة، والمدى المعقول، ونسبة الناقص، وعدم تكرار المعرّف. تشغيلها رخيص، وتمسك معظم الكوارث.

**البيان (Manifest).** ملف صغير يُحفظ مع الناتج: مصدر البيانات، وبصمتها، وعدد الصفوف في كل قسم، وتاريخ التشغيل، ورقم commit للكود. وللمشاريع الكبيرة أدوات متخصصة مثل DVC، لكن الأفكار هي نفسها.

## جرّبها بالكود

```python
import hashlib, json
from pathlib import Path
import pandas as pd

def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def validate(table):
    problems = []
    if missing := {"id", "text", "label"} - set(table.columns):
        raise ValueError(f"missing columns: {missing}")
    if table["id"].duplicated().any():
        problems.append("duplicate ids")
    if not table["label"].isin([0, 1]).all():
        problems.append("labels outside 0 and 1")
    if problems:
        raise ValueError("; ".join(problems))

def is_test(identifier, share=0.2):
    return int(fingerprint(str(identifier).encode())[:8], 16) / 16 ** 8 < share

def build(raw_path, out):
    table = pd.read_csv(raw_path)
    validate(table)
    table["text"] = table["text"].str.strip().str.lower()
    table = table.sort_values("id")
    chosen = table["id"].map(is_test)
    out.mkdir(exist_ok=True)
    for name, part in [("train", table[~chosen]), ("test", table[chosen])]:
        part.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    manifest = {"raw": fingerprint(raw_path.read_bytes())[:8], "train": int((~chosen).sum()), "test": int(chosen.sum())}
    (out / "manifest.json").write_text(json.dumps(manifest))
    return manifest

def make_raw(n):
    rows = pd.DataFrame({"id": range(n), "text": [f" Example {i} " for i in range(n)], "label": [i % 2 for i in range(n)]})
    rows.to_csv("raw.csv", index=False, lineterminator="\n")

raw, out = Path("raw.csv"), Path("ready")
make_raw(1000)
first = build(raw, out); saved = fingerprint((out / "train.csv").read_bytes())
again = build(raw, out)
print(first)
print("same result again:", first == again and saved == fingerprint((out / "train.csv").read_bytes()))
```

```text
{'raw': '32b3cfdc', 'train': 788, 'test': 212}
same result again: True
```

والآن نضيف 200 صف جديد ونتأكد أن أحدًا لم ينتقل بين القسمين، ثم نفسد الملف عمدًا لنرى الفحص يعمل:

```python
old_test = set(pd.read_csv(out / "test.csv")["id"])
make_raw(1200)
print(build(raw, out))
new_test = set(pd.read_csv(out / "test.csv")["id"])
print("nobody moved:", {i for i in new_test if i < 1000} == old_test)

broken = pd.read_csv(raw)
broken.loc[5, "label"] = 7
broken.loc[6, "id"] = 5
broken.to_csv("broken.csv", index=False)
try:
    build(Path("broken.csv"), out)
except ValueError as error:
    print("stopped:", error)
```

```text
{'raw': 'e72b2b09', 'train': 944, 'test': 256}
nobody moved: True
stopped: duplicate ids; labels outside 0 and 1
```

لاحظ أننا جربنا الفحص على بيانات تالفة أيضًا. فحص لم تره يفشل مرة واحدة لا تعرف هل يعمل.

## أخطاء شائعة

- **استخدام دالة `hash()` في Python للتقسيم.** قيمتها للنصوص تتغير بين تشغيل وآخر. استخدم `hashlib`.
- **حفظ الناتج فوق الملف الخام.** تفقد الأصل ولا رجعة.
- **رفع البيانات الكبيرة إلى Git.** ارفع الكود والبيان والبصمة، واحفظ البيانات في مكان مناسب.
- **تحذير يُطبع ولا يوقف شيئًا.** لا أحد يقرأ التحذيرات في سجل طوله ألف سطر.

## تمارين

**1.** لماذا حصلنا على نحو 200 في الاختبار من 1,000 وليس 200 بالضبط؟

<details>
<summary>الحل</summary>

لأن كل مثال يُقرر وحده باحتمال 20%، فيتذبذب العدد قليلًا. هذا ثمن بسيط مقابل ثبات التقسيم.

</details>

**2.** أضف فحصًا يوقف الخط إذا كان أكثر من 5% من النصوص فارغًا.

<details>
<summary>الحل</summary>

داخل `validate`: `if table["text"].isna().mean() > 0.05: problems.append("too many empty texts")`. جربه على ملف فيه 10% نصوص فارغة لتتأكد أنه يتوقف.

</details>

**3.** لديك 5 صور لكل مريض، ومعرف كل صورة مثل `p17-3`. على ماذا تحسب البصمة؟

<details>
<summary>الحل</summary>

على رقم المريض `p17` فقط، فتبقى صوره كلها في قسم واحد. البصمة على المعرف الكامل توزع صور المريض على القسمين.

</details>

## الخلاصة

- الخام لا يُعدل، وكل خطوة بعده كود يعاد تشغيله.
- البصمة تكشف أي تغيير، والتقسيم بها ثابت.
- الفحوص توقف البيانات التالفة مبكرًا، ويجب أن تجربها وهي تفشل.
- احفظ بيانًا مع كل ناتج.

## المراجع

1. Python Docs، [hashlib](https://docs.python.org/3/library/hashlib.html)
2. DVC، [Data Version Control documentation](https://dvc.org/doc)
3. Pineau et al. (2020)، [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/04-data/07-pipelines.md) · [السابق: وسم البيانات وجودتها](../04-data/06-labeling.md) · [التالي: الانحدار الخطي](../05-machine-learning/01-linear-regression.md)
<!-- /nav -->
