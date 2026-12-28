<div align="center">

![تعلّم الذكاء الاصطناعي من الصفر: 144 وزنًا قبل التدريب وبعده](assets/cover.png)

<a href="README.ar.md"><img src="assets/readme/ar-on.svg" alt="العربية" height="48"></a>&nbsp;<a href="README.md"><img src="assets/readme/en-off.svg" alt="English" height="48"></a>&nbsp;<a href="https://d0shi-eng.github.io/AI-Learning-From-Scratch/ar/"><img src="assets/readme/site-ar.svg" alt="افتح الموقع" height="48"></a>

# تعلّم الذكاء الاصطناعي من الصفر

**من أول سطر Python إلى نموذج درّبته بنفسك.**

[![فحص الدروس](https://github.com/D0shi-Eng/AI-Learning-From-Scratch/actions/workflows/check.yml/badge.svg)](https://github.com/D0shi-Eng/AI-Learning-From-Scratch/actions/workflows/check.yml)

</div>

<div dir="rtl">

دورة ومرجع مجاني ومفتوح للمبتدئين. يشرح الذكاء الاصطناعي مجالًا بعد مجال، بلغة سهلة وكود تشغّله بنفسك. وكل درس موجود بالعربية والإنجليزية.

## ماذا ستجد؟

| المحتوى | العدد |
|---|---|
| الوحدات، من الخطوة الأولى إلى البحث العلمي | 27 |
| [الدروس](docs/ar/README.md)، وكل درس باللغتين | 200 |
| التمارين مع حلولها | 600 |
| الرسوم التوضيحية | 200 |
| مصطلحات [القاموس](docs/ar/glossary.md) | 309 |
| [المراجع](docs/ar/references.md)، وكلها متحقَّق منها | 509 |
| [مشاريع التخرج](docs/ar/projects.md)، ولكل منها نهاية قابلة للقياس | 12 |

كل درس يسير على الخطوات نفسها: المشكلة، ومثال من الحياة، ورسم، وشرح، وحساب باليد، وكود يعمل، وأخطاء شائعة، وثلاثة تمارين محلولة، ومراجع.

## من أين تبدأ؟

| أنت | ابدأ من هنا |
|---|---|
| فضولي بلا خبرة برمجية | [الجولة السريعة](docs/ar/quick-tour/README.md) |
| جديد على البرمجة | [ابدأ هنا](docs/ar/00-start-here/README.md) |
| مطور | [كتابة الأوامر وRAG](docs/ar/21-prompting-and-rag/README.md) |
| تريد تدريب نموذجك | [درّب من الصفر](docs/ar/16-train-from-scratch/README.md) |
| باحث | [البحث العلمي](docs/ar/26-research/README.md) |

</div>

```mermaid
flowchart RL
    A["أ. من الصفر"] --> B["ب. الأساس"]
    B --> C["ج. المجالات"]
    B --> D["د. درّب نموذجك"]
    C --> E["هـ. البناء والبحث"]
    D --> E
```

<div dir="rtl">

## طريقة الاستخدام

### 1. اقرأ

افتح [الموقع](https://d0shi-eng.github.io/AI-Learning-From-Scratch/ar/) لتستفيد من البحث والوضع الليلي، أو اقرأ [منهج الدورة](docs/ar/README.md) هنا على GitHub.

### 2. درّب أول نموذج في ثوانٍ

تحتاج Python 3.12 أو أحدث فقط، دون مكتبات ولا بطاقة رسومية.

</div>

```bash
git clone https://github.com/D0shi-Eng/AI-Learning-From-Scratch.git
cd AI-Learning-From-Scratch
python labs/train.py data/ar --out runs/ar.json
python labs/generate.py runs/ar.json
```

<div dir="rtl">

هذا هو النموذج اللغوي الظاهر في صورة الغلاف، وفيه 144 وزنًا. تبدأ أوزانه عشوائية، وبعد 30 دورة يتعلم أن الاسم يتبعه فعل، وأن الفعل يتبعه مفعول.

### 3. شغّل الدروس

من مجلد المشروع، أنشئ بيئة خاصة وفعّلها.

في Windows (PowerShell):

</div>

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

<div dir="rtl">

إذا قالت PowerShell إن تشغيل السكربتات معطّل فنفّذ `Set-ExecutionPolicy -Scope Process RemoteSigned` ثم أعد التفعيل. أثره في النافذة الحالية فقط.

في macOS أو Linux:

</div>

```bash
python3 -m venv .venv
source .venv/bin/activate
```

<div dir="rtl">

ثم ثبّت المكتبات وشغّل وحدة كاملة. يقارن الأمر كل نتيجة بالمكتوبة في الدرس.

</div>

```bash
pip install -r requirements.txt
python tools/course.py run 05-machine-learning
```

<div dir="rtl">

أول مرة تفعل هذا؟ اتبع [درس التثبيت](docs/ar/00-start-here/02-install-python.md) خطوة بخطوة.

### 4. اعرف ما يحتاجه الدرس

| العلامة | معناها |
|---|---|
| 📖 | قراءة فقط |
| 🟢 | يعمل على أي جهاز |
| 🟡 | يعمل على Google Colab المجاني |
| 🔴 | يحتاج بطاقة رسومية |

<details>
<summary>ابنِ الموقع على جهازك</summary>

<div dir="ltr">

```bash
python tools/course.py site
python -m http.server -d site
```

</div>

ثم افتح http://localhost:8000

</details>

## كيف نتأكد من صحة الدروس؟

- **الكود:** يُشغَّل كود الدروس آليًا وتُقارن نتيجته بالمكتوب في الصفحة.
- **اللغتان:** نسختا الدرس بالبنية والكود والمراجع نفسها.
- **الأرقام:** أرقام الأداء مقيسة، ومعها الجهاز والإعدادات.
- **المراجع:** فُحصت كلها: عناوين arXiv ومعرّفات DOI والروابط.
- **الأنظمة:** تعمل الفحوص على Linux وWindows مع كل رفعة.

## المساهمة

نرحب بالتصحيحات والأفكار. اقرأ [دليل المساهمة](CONTRIBUTING.md) أولًا، وأبلغ عن المشكلات الأمنية كما في [سياسة الأمان](SECURITY.md).

## الرخصة

| الجزء | الرخصة |
|---|---|
| الكود | [MIT](LICENSE) |
| الدروس والرسوم | [CC BY 4.0](LICENSE-CONTENT.txt): استخدمها وعدّلها مع ذكر المصدر |

</div>
