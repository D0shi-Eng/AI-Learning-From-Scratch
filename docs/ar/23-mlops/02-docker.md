<!-- nav -->
[الفهرس](README.md) · [English](../../en/23-mlops/02-docker.md) · [السابق: انشر نموذجك كـAPI](../23-mlops/01-serve-an-api.md) · [التالي: ONNX](../23-mlops/03-onnx.md)
<!-- /nav -->

# Docker

## ماذا ستتعلم

- لماذا «يعمل على جهازي» ليست كافية، وكيف تحل الحاويات (Docker) ذلك.
- كتابة ملف Dockerfile جيد: صورة أساس مثبتة، وترتيب يستفيد من الطبقات، ومستخدم بلا صلاحيات.
- فحص Dockerfile آليًا بقواعد مكتوبة، وحساب ما يُعاد بناؤه عند كل تغيير.

## المشكلة

خادم النموذج من الدرس السابق يعمل على جهازك: بايثون 3.12، وsklearn 1.10، ومكتبات نظام معينة. على الخادم في الشركة بايثون 3.9 وsklearn قديمة، فيفشل التحميل أو، أسوأ، يعمل بنتائج مختلفة قليلًا. وزميلك على ويندوز، والخادم على لينكس. كيف تشحن «البيئة كلها» مع الكود، فيعمل في كل مكان بالطريقة نفسها؟

## مثال من الحياة

حاوية الشحن: قبلها، كانت البضائع تُحمّل قطعة قطعة، وكل ميناء يتعامل معها بطريقته. بعدها، صندوق معدني بمقاس قياسي: يُحمّل في المصنع مرة، ويُنقل بسفينة أو قطار أو شاحنة دون أن يُفتح. حاوية Docker صندوق قياسي للبرامج: الكود والمكتبات والإعدادات معًا، تعمل كما هي على أي جهاز فيه Docker.

## الفكرة بالرسم

```mermaid
flowchart TB
    D["Dockerfile"] --> B["بناء الصورة: طبقة لكل تعليمة"]
    B --> L1["1. صورة الأساس: python:3.12-slim"]
    L1 --> L2["2. المكتبات: requirements.txt"]
    L2 --> L3["3. الكود: يتغير كثيرًا"]
    L3 --> R["تشغيل حاوية: نسخة معزولة من الصورة"]
```

## الشرح

**الصورة والحاوية.** «الصورة» قالب ثابت للقراءة فقط: نظام ملفات صغير فيه بايثون والمكتبات والكود. و«الحاوية» نسخة عاملة من الصورة، معزولة عن الجهاز وعن الحاويات الأخرى. تبني الصورة مرة، وتشغل منها حاويات كثيرة. والحاوية ليست آلة افتراضية: تشارك نواة النظام المضيف، فتبدأ في ثوانٍ وتستهلك ذاكرة قليلة.

**Dockerfile والطبقات.** ملف Dockerfile وصفة البناء: كل تعليمة (`FROM`، `COPY`، `RUN`) تنشئ «طبقة». وDocker يحفظ الطبقات: إذا لم يتغير شيء في تعليمة وما قبلها، تُؤخذ الطبقة من الذاكرة بلا إعادة. لكن إذا تغيرت طبقة، تُعاد كل الطبقات بعدها. لذلك الترتيب مهم: ما يتغير نادرًا (صورة الأساس، المكتبات) أولًا، وما يتغير كثيرًا (الكود) أخيرًا. ترتيب خاطئ يعني إعادة تثبيت كل المكتبات مع كل تعديل في سطر كود.

**قواعد السلامة والثبات.** ثبت إصدار صورة الأساس (`python:3.12-slim` لا `python:latest`)، وإلا تغيرت البيئة تحت قدميك. ثبت إصدارات المكتبات في requirements.txt. لا تضع أسرارًا في الصورة (`ENV API_KEY=...`): كل من يحصل على الصورة يقرؤها؛ مررها عند التشغيل. شغل البرنامج بمستخدم عادي (`USER`) لا بـroot، كي لا يملك المهاجم كل شيء إن اخترق الخادم. وملف `.dockerignore` يمنع نسخ البيانات الكبيرة والملفات السرية إلى الصورة.

## احسبها بيدك

ترتيب سيئ: `FROM`، ثم `COPY . .` (كل الكود)، ثم `RUN pip install`. تعديل سطر في الكود يغير طبقة `COPY`، فتُعاد هي وكل ما بعدها: تثبيت المكتبات من جديد، دقائق في كل مرة. ترتيب جيد: `FROM`، ثم `COPY requirements.txt`، ثم `RUN pip install`، ثم `COPY . .`. تعديل الكود يغير الطبقة الأخيرة وحدها: ثوانٍ.

## جرّبها بالكود

```python
import re

bad = """FROM python:latest
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
ENV API_KEY=sk-123
CMD python serve.py"""

good = """FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "serve.py"]"""

def lint(dockerfile):
    lines = [l.strip() for l in dockerfile.splitlines() if l.strip()]
    rules = {
        "base image pinned": lambda: re.match(r"FROM \S+:(?!latest)\S+", lines[0]) is not None,
        "libraries installed before the code is copied": lambda: (
            min([i for i, l in enumerate(lines) if l.startswith("RUN pip")], default=99)
            < min([i for i, l in enumerate(lines) if re.match(r"COPY \. ", l)], default=99)),
        "no secrets in ENV": lambda: not any(re.match(r"ENV \S*(KEY|TOKEN|PASSWORD|SECRET)", l, re.I) for l in lines),
        "runs as a non-root user": lambda: any(l.startswith("USER ") and l != "USER root" for l in lines),
        "has a health check": lambda: any(l.startswith("HEALTHCHECK") for l in lines),
    }
    return [name for name, passes in rules.items() if not passes()]   # القواعد التي فشلت

def rebuilt(dockerfile, changed):
    """أول طبقة تتأثر بالتغيير، وكل ما بعدها يُعاد"""
    lines = [l.strip() for l in dockerfile.splitlines() if l.strip() and not l.startswith(("EXPOSE", "CMD", "HEALTHCHECK", "USER", "ENV", "WORKDIR"))]
    first = next(i for i, l in enumerate(lines) if l.startswith("COPY") and (". " in l or changed in l))
    return lines[first:]

print("bad Dockerfile fails:", lint(bad))
print("good Dockerfile fails:", lint(good))
for name, dockerfile in (("bad", bad), ("good", good)):
    layers = rebuilt(dockerfile, "serve.py")
    print(f"{name}: editing serve.py rebuilds {len(layers)} layers, reinstalls libraries: {any('pip install' in l for l in layers)}")
```

```text
bad Dockerfile fails: ['base image pinned', 'libraries installed before the code is copied', 'no secrets in ENV', 'runs as a non-root user', 'has a health check']
good Dockerfile fails: []
bad: editing serve.py rebuilds 2 layers, reinstalls libraries: True
good: editing serve.py rebuilds 2 layers, reinstalls libraries: False
```

الفاحص وجد خمسة أخطاء في الملف السيئ: صورة غير مثبتة، ومكتبات بعد الكود، وسر في ENV، وتشغيل بـroot، وبلا فحص صحة. والملف الجيد اجتاز القواعد كلها. وفي حساب الطبقات: تعديل ملف الكود في الملف السيئ يعيد تثبيت كل المكتبات، وفي الجيد يعيد نسخ الكود فقط ثم الطبقة التي بعده. هذه القواعد تُفحص آليًا في CI (الدرس 06)، لأن الإنسان ينساها.

## أخطاء شائعة

- **صورة أساس `latest`.** البيئة تتغير بلا إنذار.
- **نسخ الكود قبل تثبيت المكتبات.** كل تعديل يعيد التثبيت.
- **أسرار في الصورة.** كل من يملك الصورة يقرؤها؛ مررها عند التشغيل.
- **التشغيل بـroot.** اختراق الخادم يعني امتلاك كل شيء.
- **نسخ البيانات والأوزان الضخمة إلى الصورة بلا .dockerignore.** صورة بالغيغابايتات وأسرار مسربة.

## تمارين

**1.** ما الفرق بين الصورة والحاوية؟

<details>
<summary>الحل</summary>

الصورة قالب ثابت للقراءة فقط، والحاوية نسخة عاملة معزولة منها؛ صورة واحدة تشغل حاويات كثيرة.

</details>

**2.** Dockerfile فيه 6 طبقات، وتغيرت الطبقة الثالثة. كم طبقة تُعاد؟

<details>
<summary>الحل</summary>

4: الثالثة وكل ما بعدها.

</details>

**3.** كيف تعطي الحاوية مفتاح API دون وضعه في الصورة؟

<details>
<summary>الحل</summary>

عند التشغيل، كمتغير بيئة أو ملف أسرار يوفره نظام النشر، مثل `docker run -e API_KEY=...` من مخزن أسرار.

</details>

## الخلاصة

- الحاوية تشحن البيئة كلها مع الكود.
- كل تعليمة طبقة؛ ما يتغير نادرًا أولًا.
- ثبت الإصدارات، ولا أسرار في الصورة، وشغل بمستخدم عادي.
- قسنا: الترتيب الجيد يجنب إعادة تثبيت المكتبات مع كل تعديل.

## المراجع

1. Docker، [Dockerfile best practices](https://docs.docker.com/build/building/best-practices/)
2. Docker، [Dockerfile reference](https://docs.docker.com/reference/dockerfile/)
3. Docker، [What is Docker? An overview](https://docs.docker.com/get-started/docker-overview/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/23-mlops/02-docker.md) · [السابق: انشر نموذجك كـAPI](../23-mlops/01-serve-an-api.md) · [التالي: ONNX](../23-mlops/03-onnx.md)
<!-- /nav -->
