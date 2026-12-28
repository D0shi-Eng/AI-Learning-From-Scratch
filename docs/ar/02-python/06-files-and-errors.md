<!-- nav -->
[الفهرس](README.md) · [English](../../en/02-python/06-files-and-errors.md) · [السابق: الدوال](../02-python/05-functions.md) · [التالي: الأصناف والكائنات](../02-python/07-classes.md)
<!-- /nav -->

# الملفات ومعالجة الأخطاء

## ماذا ستتعلم

- قراءة ملفات النص وCSV وJSON وكتابتها.
- قراءة رسالة الخطأ من آخر سطر فيها.
- التعامل مع بيانات تالفة دون إخفاء المشكلة.

## المشكلة

البيانات تعيش في ملفات، والبيانات الحقيقية فوضوية: سطر فارغ، وعمر مكتوب «ثلاثون» بدل 30، وعمود ناقص. إذا تركت البرنامج يتوقف عند أول سطر تالف فلن تتقدم. وإذا تجاهلت كل الأخطاء فقد تتدرب على نصف البيانات دون أن تعرف. تحتاج إلى حل وسط: تجاوز التالف، وعدّه، وأخبر المستخدم.

## مثال من الحياة

موظف يفرز البريد. إذا وصلته رسالة بلا عنوان فلن يوقف العمل كله، ولن يرميها بصمت. يضعها في صندوق خاص ويكتب في نهاية اليوم: «وصلت 500 رسالة، منها 3 بلا عنوان». وإذا كانت 400 رسالة بلا عنوان، فالمشكلة ليست في الرسائل، بل في مصدرها.

## الفكرة بالرسم

```mermaid
flowchart TB
    F["ملف البيانات"] --> R["اقرأ سطرًا"]
    R --> Q{"هل هو صالح؟"}
    Q -->|"نعم"| G["أضفه إلى البيانات"]
    Q -->|"لا"| B["سجّل رقمه وسببه"]
    G --> S["تقرير: كم قُبل وكم رُفض"]
    B --> S
```

## الشرح

**فتح الملفات.** أسهل طريقة في Python الحديثة هي `Path`. اكتب الترميز `encoding="utf-8"` دائمًا، وإلا فقد تظهر الحروف العربية رموزًا غريبة على Windows:

```python
from pathlib import Path

path = Path("people.csv")
path.write_text("name,age\nsara,31\nomar,thirty\n\nhuda,27\n", encoding="utf-8")
text = path.read_text(encoding="utf-8")
print(len(text.splitlines()), "lines")
```

```text
5 lines
```

إذا كان الملف أكبر من ذاكرتك فلا تقرأه دفعة واحدة. اكتب `with path.open(encoding="utf-8") as file:` ثم `for line in file:`، فتقرأ سطرًا واحدًا في كل مرة. وكلمة `with` تضمن إغلاق الملف حتى لو حدث خطأ في الوسط.

| الصيغة | شكلها | متى تستخدمها |
|---|---|---|
| TXT | نص عادي | نصوص تدريب نموذج لغوي |
| CSV | جدول، والفاصل فاصلة | بيانات جدولية |
| JSON | قواميس وقوائم متداخلة | إعدادات ونتائج |
| JSONL | كائن JSON في كل سطر | بيانات محادثات كبيرة |

**قراءة رسالة الخطأ.** ابدأ من **آخر سطر**: فيه نوع الخطأ وسببه. ثم اصعد إلى أول سطر يذكر ملفك أنت، ففيه المكان. مثلًا `ValueError: invalid literal for int() with base 10: 'thirty'` تقول إن الدالة `int` استلمت النص `thirty`.

لا تخف من الرسالة الطويلة. معظم أسطرها يصف طريق البرنامج داخل المكتبات، ولا يلزمك أن تفهمه. وهذه أشهر الأنواع ومعناها:

| الخطأ | السبب المعتاد |
|---|---|
| `NameError` | اسم لم يُعرّف، أو خطأ إملائي |
| `TypeError` | نوع لا يناسب العملية، مثل جمع نص ورقم |
| `ValueError` | النوع صحيح والقيمة غير مقبولة |
| `FileNotFoundError` | المسار خاطئ، أو الطرفية في مجلد آخر |

**معالجة الخطأ.** تجرب Python ما تحت `try`، فإذا حدث الخطأ المذكور في `except` نفذت ما تحته. القاعدة الذهبية: اذكر الخطأ الذي تتوقعه **بالاسم**، واجعل ما تحت `try` أقصر ما يمكن. كتابة `except:` وحدها تخفي كل شيء، حتى أخطاءك الإملائية.

## جرّبها بالكود

```python
import csv, json

def load_people(path):
    good, bad = [], []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            try:
                good.append({"name": row["name"], "age": int(row["age"])})
            except ValueError as error:
                bad.append(f"{row['name']}: {error}")
    return good, bad

people, rejected = load_people(path)
print(f"accepted={len(people)} rejected={len(rejected)}")
for reason in rejected:
    print("  ", reason)

result = {"people": people, "rejected": len(rejected)}
Path("result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
print(json.loads(Path("result.json").read_text(encoding="utf-8")) == result)
```

```text
accepted=2 rejected=1
   omar: invalid literal for int() with base 10: 'thirty'
True
```

تجاوزت أداة `csv` السطر الفارغ وحدها، ورفضنا سطرًا واحدًا وذكرنا سببه. والسطر الأخير يتأكد أن ما حفظناه يُقرأ كما هو. والخيار `ensure_ascii=False` يحفظ الحروف العربية مقروءة بدل رموز مثل `\u0645`.

أضف قاعدة أمان في مشروعك: إذا زادت نسبة المرفوض على حد تختاره، مثل 5%، فأوقف البرنامج بالأمر `raise ValueError(...)`. الخطأ الكبير يستحق أن يتوقف العمل من أجله.

## أخطاء شائعة

- **نسيان `encoding="utf-8"`.** يعمل الكود على جهازك ويفشل على جهاز آخر.
- **كتابة `except: pass`.** هذا يخفي المشكلة ولا يحلها، وقد تتدرب على بيانات فارغة.
- **تقطيع CSV بالدالة `split(",")`.** يفشل إذا احتوى النص على فاصلة. استخدم `csv`.
- **فتح ملف بالوضع `"w"` وأنت تريد الإضافة.** هذا الوضع يمسح المحتوى القديم. استخدم `"a"`.
- **مسار مكتوب لجهازك فقط** مثل `C:\Users\me\data.csv`. استخدم مسارًا نسبيًا داخل المشروع.

## تمارين

**1.** ما الخطأ الذي يظهر إذا كان عمود `age` غير موجود في الملف أصلًا؟ وهل تلتقطه الدالة؟

<details>
<summary>الحل</summary>

`KeyError: 'age'`، ولا تلتقطه الدالة لأنها تلتقط `ValueError` فقط. وهذا هو السلوك الصحيح: غياب العمود يعني أن الملف كله خاطئ، فيجب أن يتوقف البرنامج.

</details>

**2.** عمر أحد الأشخاص `-5`. هل ترفضه الدالة؟ وكيف تصلحها؟

<details>
<summary>الحل</summary>

لا، لأن `int("-5")` صحيح. أضف فحصًا بعد التحويل: إذا كان العمر خارج المدى من 0 إلى 120 فارفع `ValueError`. النوع الصحيح لا يعني قيمة منطقية.

</details>

**3.** لديك ملف نصي حجمه 40 جيجابايت وذاكرتك 16. كيف تعد أسطره؟

<details>
<summary>الحل</summary>

`with path.open(encoding="utf-8") as f: print(sum(1 for _ in f))`. تقرأ سطرًا في كل مرة، فلا تتجاوز الذاكرة حجم أطول سطر تقريبًا.

</details>

## الخلاصة

- استخدم `Path` مع ترميز UTF-8، ومكتبتي `csv` و`json` للصيغ الجاهزة.
- اقرأ رسالة الخطأ من آخرها.
- التقط الخطأ المتوقع بالاسم، وعدّ ما رفضته، وأعلن العدد.
- توقف إذا كانت نسبة التالف كبيرة.

## المراجع

1. Python Docs، [Errors and Exceptions](https://docs.python.org/3/tutorial/errors.html)
2. Python Docs، [pathlib](https://docs.python.org/3/library/pathlib.html)
3. Python Docs، [csv](https://docs.python.org/3/library/csv.html)
4. Python Docs، [json](https://docs.python.org/3/library/json.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/02-python/06-files-and-errors.md) · [السابق: الدوال](../02-python/05-functions.md) · [التالي: الأصناف والكائنات](../02-python/07-classes.md)
<!-- /nav -->
