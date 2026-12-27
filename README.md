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

المنهج 27 وحدة و200 درس بكل لغة، ويُكتب على دفعات. كل درس في [الفهرس](docs/ar/README.md) عليه علامة ✅ جاهز أو 🚧 قيد الإعداد.

The curriculum has 27 modules and 200 lessons in each language, written in batches. Every lesson in the [contents](docs/en/README.md) is marked ✅ ready or 🚧 in progress.

## كيف نتأكد من صحة الدروس؟ · How are lessons checked?

- كل كود داخل الدروس يُشغَّل آليًا وتُقارن نتيجته بالمكتوب. / Code in lessons is run automatically and its output is compared with the page.
- كل درس موجود بالعربية والإنجليزية بالبنية والمراجع نفسها. / Every lesson exists in both languages with the same structure and references.
- أرقام الأداء مقيسة، ومعها الجهاز والإعدادات. / Performance numbers are measured and state the hardware and settings.

## المساهمة والرخصة · Contributing and licence

[دليل المساهمة · Contributing](CONTRIBUTING.md) · [الأمان · Security](SECURITY.md)

الكود برخصة [MIT](LICENSE)، والدروس والرسومات برخصة [CC BY 4.0](LICENSE-CONTENT.txt): استخدمها وعدّلها مع ذكر المصدر.

Code is under [MIT](LICENSE). Lessons and diagrams are under [CC BY 4.0](LICENSE-CONTENT.txt): use and adapt them with credit.
