<!-- nav -->
[الفهرس](README.md) · [English](../../en/00-start-here/04-git-and-github.md) · [السابق: الطرفية ومحرر الأكواد دون خوف](../00-start-here/03-terminal-and-editor.md) · [التالي: Jupyter وColab: مختبرك المجاني](../00-start-here/05-notebooks-and-colab.md)
<!-- /nav -->

# Git وGitHub للمبتدئين

## ماذا ستتعلم

- الفرق بين Git وGitHub.
- أربعة أوامر تحفظ بها عملك وتعود بها إلى أي نسخة سابقة.
- لماذا لا يختفي مفتاح سري رفعته بالخطأ بمجرد حذفه، وماذا تفعل عندها.

## المشكلة

في مجلدك الآن: `train.py` و`train_final.py` و`train_final_2.py` و`train_works_dont_touch.py`. النموذج كان ممتازًا يوم الثلاثاء، ثم غيّرت شيئًا ولم يعد يعمل، ولا تذكر ماذا غيّرت.

في تدريب النماذج هذه المشكلة أخطر من غيرها، لأن تغيير رقم واحد قد يغير النتيجة كلها. تحتاج إلى سجل دقيق: ماذا تغير، ومتى، ولماذا.

## مثال من الحياة

في ألعاب المغامرات تحفظ تقدمك قبل مواجهة الزعيم. إذا خسرت عدت إلى نقطة الحفظ، لا إلى بداية اللعبة. وتستطيع أن تحتفظ بأكثر من نقطة وتكتب لكل منها وصفًا.

**Git** هو نظام نقاط الحفظ على جهازك. و**GitHub** موقع ترفع إليه هذه النقاط لتشاركها أو تحتفظ بنسخة احتياطية منها. يعمل Git وحده دون إنترنت، وتوجد مواقع أخرى تؤدي دور GitHub.

## الفكرة بالرسم

```mermaid
flowchart TB
    W["ملفاتك<br/>تعدّل كما تشاء"] -->|"git add"| S["منطقة التجهيز<br/>ما ستحفظه"]
    S -->|"git commit"| C["السجل المحلي<br/>نقاط حفظ دائمة"]
    C -->|"git push"| G["GitHub<br/>نسخة على الإنترنت"]
    G -->|"git pull"| W
```

## الشرح

**التجهيز لمرة واحدة.** ثبّت Git من [الموقع الرسمي](https://git-scm.com/downloads)، ثم عرّفه باسمك وبريدك، لأنهما يُكتبان في كل نقطة حفظ:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

هذا البريد يراه كل من يفتح مستودعًا عامًا رفعت إليه. إذا أردت إخفاءه فاستخدم عنوان `noreply` الذي يوفره GitHub في صفحة Emails من إعدادات حسابك.

**الدورة اليومية.** افتح الطرفية في مجلد مشروعك:

| الأمر | متى تستخدمه |
|---|---|
| `git init` | مرة واحدة، لتحويل المجلد إلى مستودع (Repository) |
| `git status` | دائمًا، لترى ما تغير وما لم يُحفظ |
| `git add train.py` | لاختيار ما سيدخل في نقطة الحفظ |
| `git commit -m "وصف"` | لإنشاء نقطة الحفظ |
| `git log --oneline` | لعرض السجل |
| `git diff` | لترى التعديلات سطرًا سطرًا |

**الوصف الجيد يجيب عن «لماذا».** عبارة «تعديل» لا تفيدك بعد شهر. اكتب مثلًا: «خفض معدل التعلم لأن الخسارة كانت تتأرجح».

**العودة إلى الماضي.** لاستعادة ملف كما كان في آخر نقطة حفظ:

```bash
git restore train.py
```

انتبه: هذا الأمر يحذف تعديلاتك غير المحفوظة في ذلك الملف. استخدم `git diff` قبله.

**الرفع إلى GitHub.** أنشئ مستودعًا فارغًا في الموقع، وسيعرض لك الأوامر المناسبة. أهمها `git push` الذي يرفع نقاط الحفظ. ولتحميل مشروع موجود، مثل هذه الدورة، استخدم `git clone` مع عنوانه.

**ملف `.gitignore`.** قائمة بما لا يجب أن يدخل السجل. في مشاريع الذكاء الاصطناعي تضع فيه عادة:

```text
.venv/
.env
data/private/
*.safetensors
```

السطر الأول للبيئة، لأنها كبيرة ويمكن إعادة إنشائها. والثاني للمفاتيح السرية. والثالث للبيانات الخاصة. والرابع لملفات الأوزان، لأنها ضخمة، ويرفض GitHub الملفات التي تتجاوز 100 ميبيبايت [1]. تُنشر الأوزان في مواقع مخصصة لها مثل Hugging Face.

## جرّبها بالكود

سنثبت بالتجربة أهم قاعدة في هذا الدرس. ينشئ البرنامج مستودعًا مؤقتًا، ويحفظ فيه مفتاحًا **وهميًا**، ثم يحذفه ويحفظ من جديد:

```python
import subprocess
from pathlib import Path

def git(*args):
    who = ["-c", "user.name=Sara", "-c", "user.email=sara@example.com"]
    done = subprocess.run(["git", *who, *args], capture_output=True, encoding="utf-8", check=True)
    return done.stdout.strip()

git("init", "--quiet")
file = Path("settings.py")

file.write_text('KEY = "not-a-real-key"\n')
git("add", "settings.py")
git("commit", "--quiet", "-m", "Add settings")

file.write_text("KEY = None\n")
git("commit", "--quiet", "-am", "Remove the key")

print("commits:", git("rev-list", "--count", "HEAD"))
print("in the file now:", "not-a-real-key" in file.read_text())
print("in the history: ", "not-a-real-key" in git("log", "-p"))
```

```text
commits: 2
in the file now: False
in the history:  True
```

اختفى المفتاح من الملف وبقي في السجل، ويستطيع أي شخص يحمّل المستودع أن يقرأه. هذه الميزة نفسها التي تنقذ عملك تحفظ أخطاءك أيضًا.

**إذا رفعت مفتاحًا حقيقيًا:** ألغِه فورًا من الموقع الذي أصدره، وأنشئ مفتاحًا جديدًا. هذه هي الخطوة الأهم. تنظيف السجل يأتي بعدها، لأن المفتاح ربما نُسخ خلال دقائق.

## أخطاء شائعة

- **استخدام `git add .` دون نظر.** اكتب `git status` أولًا، فقد يكون بين الملفات ما لا تريد نشره.
- **نقطة حفظ واحدة في الأسبوع.** احفظ بعد كل خطوة صغيرة تعمل، فيسهل عليك تحديد ما أفسد البرنامج.
- **الاعتقاد بأن `commit` يرفع العمل.** هو يحفظ على جهازك فقط. الرفع يحتاج إلى `git push`.
- **إضافة ملف إلى `.gitignore` بعد حفظه.** الملف الذي دخل السجل يبقى متابَعًا. أزله من المتابعة بالأمر `git rm --cached` مع اسمه.
- **رفع بيانات أشخاص.** المستودع العام يقرؤه الجميع، ولا تستطيع أن تسترجع ما نُسخ منه.

## تمارين

**1.** رتّب الأوامر لحفظ ملف معدّل ثم رفعه: `git push`، `git add`، `git status`، `git commit`.

<details>
<summary>الحل</summary>

`git status` لترى ما تغير، ثم `git add`، ثم `git commit`، ثم `git push`.

</details>

**2.** اكتب وصفًا جيدًا لنقطة حفظ أضفت فيها 200 جملة إلى بيانات التدريب، لأن النموذج كان يخطئ في الأسئلة.

<details>
<summary>الحل</summary>

مثال: «إضافة 200 جملة استفهامية لأن النموذج يخطئ في الأسئلة». يذكر ما تغير وسببه، وتستطيع لاحقًا أن تربطه بتغير النتائج.

</details>

**3.** زميلك رفع ملف `.env` فيه كلمة مرور قاعدة البيانات، ثم حذفه بعد خمس دقائق وقال إن المشكلة انتهت. بماذا ترد؟

<details>
<summary>الحل</summary>

كلمة المرور ما زالت في السجل كما أثبتت التجربة، وربما نُسخت. يجب تغييرها الآن، ثم إضافة `.env` إلى `.gitignore`، ثم مراجعة سجل الدخول إلى قاعدة البيانات، وبعد ذلك تنظيف السجل.

</details>

## الخلاصة

- Git يحفظ نقاطًا على جهازك، وGitHub يستضيفها على الإنترنت.
- الدورة اليومية: `status` ثم `add` ثم `commit` ثم `push`.
- لا ترفع أسرارًا أو بيانات خاصة أو ملفات ضخمة، واستخدم `.gitignore` من أول يوم.
- المفتاح المسرّب يُلغى، ولا يكفي حذفه.

## المراجع

1. GitHub Docs، [About large files on GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
2. [Pro Git](https://git-scm.com/book/en/v2)، كتاب مجاني بالإنجليزية.
3. GitHub Docs، [Removing sensitive data from a repository](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository).

<!-- nav -->
[الفهرس](README.md) · [English](../../en/00-start-here/04-git-and-github.md) · [السابق: الطرفية ومحرر الأكواد دون خوف](../00-start-here/03-terminal-and-editor.md) · [التالي: Jupyter وColab: مختبرك المجاني](../00-start-here/05-notebooks-and-colab.md)
<!-- /nav -->
