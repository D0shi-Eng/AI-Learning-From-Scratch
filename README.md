![AI Learning From Scratch: 144 model weights before and after training](assets/cover.png)

# AI Learning From Scratch

**[🇸🇦 ابدأ بالعربية](docs/ar/README.md)　·　[🇬🇧 Start in English](docs/en/README.md)**

[![Course checks](https://github.com/D0shi-Eng/AI-Learning-From-Scratch/actions/workflows/check.yml/badge.svg)](https://github.com/D0shi-Eng/AI-Learning-From-Scratch/actions/workflows/check.yml)

الشبكتان في الصورة هما نموذج لغوي حقيقي من 144 وزنًا في هذا المستودع. على اليسار أوزان عشوائية، وعلى اليمين الأوزان نفسها بعد 30 دورة: تعلّم النموذج أن الاسم يتبعه فعل، والفعل يتبعه مفعول. تستطيع تدريبه الآن على جهازك في ثوانٍ.

The two grids are a real 144-weight language model from this repository. On the left its weights are random. On the right are the same weights after 30 epochs: it has learned that a name is followed by a verb, and a verb by an object. You can train it on your own computer in seconds.

```bash
git clone https://github.com/D0shi-Eng/AI-Learning-From-Scratch.git
cd AI-Learning-From-Scratch
python labs/train.py data/ar --out runs/ar.json
python labs/generate.py runs/ar.json
```

Python 3.12+ · CPU · no packages needed / دون تثبيت أي مكتبة

## من أين أبدأ؟ · Where do I start?

| أنت · You are | ابدأ من هنا · Start here |
|---|---|
| 🟢 فضولي بلا برمجة · Curious, no coding | [الجولة السريعة](docs/ar/quick-tour/README.md) · [Quick tour](docs/en/quick-tour/README.md) |
| 🔵 مبتدئ في البرمجة · New to programming | [ابدأ هنا](docs/ar/00-start-here/README.md) · [Start here](docs/en/00-start-here/README.md) |
| 🟡 مطور · Developer | [Prompting وRAG](docs/ar/21-prompting-and-rag/README.md) · [Prompting and RAG](docs/en/21-prompting-and-rag/README.md) |
| 🟠 تريد تدريب نموذجك · Training your own model | [درّب من الصفر](docs/ar/16-train-from-scratch/README.md) · [Train from scratch](docs/en/16-train-from-scratch/README.md) |
| 🔴 باحث · Researcher | [البحث العلمي](docs/ar/26-research/README.md) · [Research](docs/en/26-research/README.md) |

## خريطة التعلم · Learning map

```mermaid
flowchart LR
    A["أ · من الصفر<br/>A · From zero"] --> B["ب · الأساس<br/>B · Foundations"]
    B --> C["ج · المجالات<br/>C · Fields of AI"]
    B --> D["د · درّب نموذجك<br/>D · Train your model"]
    C --> E["هـ · البناء والبحث<br/>E · Build and research"]
    D --> E
```

| 27 | 200 × 2 | 600 | 200 | 309 | 509 | 12 |
|---|---|---|---|---|---|---|
| وحدة · modules | درس بكل لغة · lessons per language | تمرين محلول · solved exercises | رسم · diagrams | [مصطلح](docs/ar/glossary.md) · [terms](docs/en/glossary.md) | [مرجع](docs/ar/references.md) · [references](docs/en/references.md) | [مشروع تخرج](docs/ar/projects.md) · [capstones](docs/en/projects.md) |

كل درس: المشكلة، ومثال من الحياة، ورسم، وشرح، وحساب يدوي، وكود يعمل، وأخطاء شائعة، وثلاثة تمارين بحلولها، ومراجع.

Every lesson: the problem, an everyday example, a diagram, the explanation, a hand calculation, working code, common mistakes, three solved exercises, and references.

## طريقة الاستخدام · How to use

**1. اقرأ في الموقع · Read on the website:** https://d0shi-eng.github.io/AI-Learning-From-Scratch/ (بحث، ووضع ليلي، واتجاه RTL · search, dark mode, right-to-left Arabic). أو اقرأ على GitHub مباشرة · or read on GitHub: افتح [الفهرس العربي](docs/ar/README.md) أو [the English contents](docs/en/README.md). كل درس يربط بنسخته في اللغة الأخرى.

**2. شغّل الدروس على جهازك · Run the lessons on your computer.** ([درس التثبيت](docs/ar/00-start-here/02-install-python.md) · [install lesson](docs/en/00-start-here/02-install-python.md))

Windows (PowerShell):

```powershell
git clone https://github.com/D0shi-Eng/AI-Learning-From-Scratch.git
cd AI-Learning-From-Scratch
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python tools/course.py run 05-machine-learning
```

macOS / Linux:

```bash
git clone https://github.com/D0shi-Eng/AI-Learning-From-Scratch.git
cd AI-Learning-From-Scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tools/course.py run 05-machine-learning
```

الأمر الأخير يشغّل كود وحدة كاملة ويقارنه بالمكتوب في الدروس. / The last command runs a module's code and compares it with the pages.

**3. ابنِ الموقع بالبحث والوضع الليلي · Build the website with search and dark mode.** `python tools/course.py site` ثم `python -m http.server -d site` وافتح http://localhost:8000.

**4. علامة كل درس تقول ما يحتاجه · Each lesson's badge says what it needs:** 📖 قراءة · Reading، 🟢 أي جهاز · Any computer، 🟡 Colab، 🔴 بطاقة رسومية · GPU.

## كيف نتأكد من صحة الدروس؟ · How are lessons checked?

- كل كود داخل الدروس يُشغَّل آليًا وتُقارن نتيجته بالمكتوب. / Code in lessons is run automatically and its output is compared with the page.
- كل درس موجود بالعربية والإنجليزية بالبنية والمراجع نفسها. / Every lesson exists in both languages with the same structure and references.
- أرقام الأداء مقيسة، ومعها الجهاز والإعدادات. / Performance numbers are measured and state the hardware and settings.
- كل مرجع تحقق منه: أوراق arXiv بعناوينها، والـDOI عبر Crossref، والروابط تعمل. / Every reference was checked: arXiv titles, DOIs through Crossref, and working links.
- الفحص نفسه يعمل في CI على Linux وWindows مع كل رفعة. / The same checks run in CI on Linux and Windows on every push.

## المساهمة والرخصة · Contributing and licence

[دليل المساهمة · Contributing](CONTRIBUTING.md) · [الأمان · Security](SECURITY.md)

الكود برخصة [MIT](LICENSE)، والدروس والرسومات برخصة [CC BY 4.0](LICENSE-CONTENT.txt): استخدمها وعدّلها مع ذكر المصدر.

Code is under [MIT](LICENSE). Lessons and diagrams are under [CC BY 4.0](LICENSE-CONTENT.txt): use and adapt them with credit.
