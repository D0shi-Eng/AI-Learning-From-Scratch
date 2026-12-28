<!-- nav -->
[الفهرس](README.md) · [English](../../en/02-python/09-pandas-and-plots.md) · [السابق: NumPy: الحساب بالمصفوفات](../02-python/08-numpy.md) · [التالي: الدوال والرسوم: لغة النماذج](../03-mathematics/01-functions-and-graphs.md)
<!-- /nav -->

# Pandas والرسوم البيانية

## ماذا ستتعلم

- فتح جدول بيانات وفهمه في خمسة أسطر.
- التصفية والتجميع وحساب المتوسطات.
- رسم منحنى التدريب وقراءته: هل النموذج يتعلم أم يحفظ؟

## المشكلة

لديك جدول فيه آلاف الصفوف وأعمدة من أنواع مختلفة: أسماء وتواريخ وأسعار، وبعضها ناقص. لا تصلح NumPy وحدها، لأن عناصرها من نوع واحد وأعمدتها بلا أسماء. وبعد التدريب لديك مئات الأرقام للخسارة، ولا تستطيع العين أن تفهم قائمة طويلة، لكنها تفهم الرسم فورًا.

## مثال من الحياة

Pandas تشبه جدول Excel تتحكم فيه بالأوامر بدل النقر. في Excel تنقر عشر مرات لتصفي وتجمع، ولو طُلب منك تكرار ذلك غدًا على ملف جديد فستعيد كل النقرات وقد تخطئ في واحدة. أما الأوامر فمكتوبة، تعيد تشغيلها فتحصل على الخطوات نفسها بالضبط، ويستطيع غيرك أن يراجعها.

## الفكرة بالرسم

```mermaid
flowchart TB
    F["ملف CSV"] --> D["DataFrame"]
    D --> L["انظر<br/>head, info, describe"]
    L --> C["نظّف<br/>dropna, fillna"]
    C --> G["لخّص<br/>groupby"]
    G --> P["ارسم<br/>matplotlib"]
```

## الشرح

**الجدول (DataFrame)** أعمدة لها أسماء، وكل عمود من نوع واحد. نصنع ملفًا صغيرًا ثم نفتحه كما ستفتح أي ملف حقيقي:

```python
from pathlib import Path
import pandas as pd

Path("homes.csv").write_text("""city,area,rooms,price
Riyadh,120,3,600
Jeddah,90,2,400
Riyadh,200,5,1100
Jeddah,150,4,
Dammam,110,3,420
Riyadh,80,2,390
""", encoding="utf-8")

homes = pd.read_csv("homes.csv")
print(homes.shape)
print(homes.isna().sum().to_dict())
print(homes["price"].describe()[["count", "mean", "min", "max"]].to_dict())
```

```text
(6, 4)
{'city': 0, 'area': 0, 'rooms': 0, 'price': 1}
{'count': 5.0, 'mean': 582.0, 'min': 390.0, 'max': 1100.0}
```

ابدأ دائمًا بهذه الأسئلة: كم صفًا وعمودًا؟ وأين القيم الناقصة؟ وهل المدى منطقي؟ وجدنا سعرًا ناقصًا، ولاحظ أن `count` يساوي 5 لا 6، لأن Pandas تتجاهل القيم الناقصة عند الحساب.

| المهمة | الأمر |
|---|---|
| أول خمسة صفوف | `homes.head()` |
| عمود واحد | `homes["area"]` |
| صفوف تحقق شرطًا | `homes[homes["area"] > 100]` |
| حذف الصفوف الناقصة | `homes.dropna()` |
| الترتيب | `homes.sort_values("price")` |
| عمود جديد | `homes["ratio"] = homes["price"] / homes["area"]` |

**التجميع (Group by)** يقسم الجدول بحسب عمود، ويحسب لكل مجموعة، ثم يجمع النتائج:

```python
clean = homes.dropna().assign(per_metre=lambda t: t["price"] / t["area"])
print(clean.groupby("city")["per_metre"].agg(["count", "mean"]).round(2))
```

```text
        count  mean
city
Dammam      1  3.82
Jeddah      1  4.44
Riyadh      3  5.12
```

انظر إلى `count` قبل أن تثق بالمتوسط. متوسط جدة والدمام مبني على بيت واحد لكل منهما، فلا يصح أن تستنتج منه شيئًا. وهذه عادة تحميك من كثير من الاستنتاجات الخاطئة.

**دمج جدولين.** كثيرًا ما تكون المعلومات موزعة: جدول للبيوت وآخر لأسماء الأحياء. يربط `homes.merge(districts, on="city")` الصفوف التي تشترك في قيمة العمود نفسه. قارن عدد الصفوف قبل الدمج وبعده دائمًا، فإذا زاد فهناك تكرار في أحد الجدولين.

**الرسم.** اختر الشكل بحسب السؤال: الخط للتغير مع الزمن، والأعمدة لمقارنة الفئات، والنقاط للعلاقة بين رقمين، والمدرج التكراري (Histogram) لتوزيع رقم واحد.

## جرّبها بالكود

نرسم أهم رسم في هذه الدورة: خسارة التدريب مقابل خسارة التحقق. الأرقام هنا مصنوعة للتوضيح:

```python
import matplotlib
matplotlib.use("Agg")                    # يحفظ الرسم في ملف دون فتح نافذة
import matplotlib.pyplot as plt

log = pd.DataFrame({
    "epoch": range(1, 11),
    "train": [2.3, 1.7, 1.3, 1.0, 0.8, 0.6, 0.45, 0.33, 0.25, 0.19],
    "valid": [2.3, 1.8, 1.45, 1.2, 1.08, 1.02, 1.04, 1.11, 1.2, 1.32],
})
best = log.loc[log["valid"].idxmin()]

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(log["epoch"], log["train"], label="train")
ax.plot(log["epoch"], log["valid"], label="validation")
ax.axvline(best["epoch"], linestyle="--", color="gray", label="best")
ax.set(xlabel="epoch", ylabel="loss", title="Learning or memorising?")
ax.legend()
fig.savefig("curve.png", dpi=120)

print("best epoch:", int(best["epoch"]), "validation loss:", best["valid"])
```

```text
best epoch: 6 validation loss: 1.02
```

افتح `curve.png`. ينزل المنحنيان معًا حتى الدورة السادسة، وهذا **تعلم**. بعدها يستمر التدريب في النزول ويصعد التحقق، وهذا **حفظ** (Overfitting): يتحسن النموذج على ما رآه ويسوء على ما لم يره. النسخة التي تحفظها هي نسخة الدورة السادسة، لا الأخيرة.

## أخطاء شائعة

- **رسم بلا أسماء للمحاور.** بعد أسبوع لن تتذكر ما الذي رسمته.
- **محور لا يبدأ من الصفر في رسم الأعمدة.** يجعل فرقًا صغيرًا يبدو ضخمًا.
- **حذف الصفوف الناقصة دون سؤال.** ربما كانت الأسعار الناقصة هي أغلى البيوت، فيصبح المتوسط مضللًا.
- **التعديل على جزء مصفى من الجدول.** اكتب التعديل بصيغة `homes.loc[condition, "price"] = 0` كي تتأكد أنه يصل إلى الجدول الأصلي.
- **الاكتفاء بالمتوسط.** ارسم التوزيع أيضًا، فقد تخفي أرقام متساوية أشكالًا مختلفة تمامًا.

## تمارين

**1.** اكتب أمرًا يعطي البيوت في الرياض التي مساحتها أكبر من 100.

<details>
<summary>الحل</summary>

`homes[(homes["city"] == "Riyadh") & (homes["area"] > 100)]`. استخدم `&` بدل `and`، وضع كل شرط بين قوسين. الناتج بيتان.

</details>

**2.** لديك منحنيان مرتفعان ومتقاربان، ولا ينزلان كثيرًا. هل هذا حفظ؟

<details>
<summary>الحل</summary>

لا، هذا نقص في التعلم (Underfitting): النموذج ضعيف حتى على بيانات التدريب. جرّب نموذجًا أكبر أو تدريبًا أطول أو معدل تعلم مختلفًا.

</details>

**3.** متوسط الراتب في شركة 20 ألفًا، ووسيطه (Median) 7 آلاف. ماذا تستنتج؟

<details>
<summary>الحل</summary>

توجد رواتب قليلة عالية جدًا ترفع المتوسط، ونصف الموظفين يتقاضون 7 آلاف أو أقل. الوسيط أصدق في وصف الموظف المعتاد هنا.

</details>

## الخلاصة

- ابدأ كل جدول بالشكل والقيم الناقصة والمدى.
- يلخص `groupby` كل مجموعة، وانظر إلى العدد قبل المتوسط.
- يفترق المنحنيان عندما يبدأ الحفظ، واحفظ نموذج أقل خسارة تحقق.
- سمِّ المحاور في كل رسم.

## المراجع

1. pandas، [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html)
2. Matplotlib، [Quick start guide](https://matplotlib.org/stable/users/explain/quick_start.html)
3. Google، [Machine Learning Crash Course: Overfitting](https://developers.google.com/machine-learning/crash-course/overfitting/overfitting)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/02-python/09-pandas-and-plots.md) · [السابق: NumPy: الحساب بالمصفوفات](../02-python/08-numpy.md) · [التالي: الدوال والرسوم: لغة النماذج](../03-mathematics/01-functions-and-graphs.md)
<!-- /nav -->
