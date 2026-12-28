<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/03-agent-loop.md) · [السابق: استدعاء الأدوات](../22-agents/02-tool-calling.md) · [التالي: التخطيط والتصحيح](../22-agents/04-planning.md)
<!-- /nav -->

# حلقة الوكيل من الصفر

## ماذا ستتعلم

- حلقة الوكيل: فكر، افعل، لاحظ، كرر، ثم أجب.
- بناء وكيل يستعمل أدوات حقيقية تقرأ ملفات هذا المرجع.
- التعافي من خطأ أداة، والحد الأقصى للخطوات حين يدور الوكيل.

## المشكلة

عندنا أدوات تعمل (الدرس السابق)، لكن المهمة الحقيقية تحتاج أكثر من أداة واحدة: «ما أطول درس في وحدة التعلم المعزز؟» تحتاج أولًا قائمة الدروس، ثم عدد كلمات كل درس، ثم مقارنة. عدد الاستدعاءات غير معروف مسبقًا: يعتمد على عدد الدروس. ونتيجة كل خطوة تحدد الخطوة التالية. نحتاج حلقة تعطي النموذج نتيجة كل أداة، وتسأله: ماذا بعد؟

## مثال من الحياة

محقق في قضية: يقرأ الملف، ثم يقرر «أحتاج سجل المكالمات». يطلبه ويقرؤه، فيجد اسمًا جديدًا، فيقرر «أحتاج مقابلة هذا الشخص». كل دليل يحدد السؤال التالي. وحين تكفي الأدلة، يكتب تقريره. ولو اتبع طريقًا مسدودًا، يعود ويجرب غيره. وإذا مضى شهر بلا تقدم، يغلق القضية مؤقتًا بدل أن يبحث إلى الأبد.

## الفكرة بالرسم

```mermaid
flowchart TB
    T["المهمة"] --> M["النموذج يقرأ المهمة + كل ما سبق"]
    M -->|"أداة"| X["نفذ الأداة"]
    X --> O["أضف النتيجة أو الخطأ إلى السجل"]
    O --> L{"بلغ حد الخطوات؟"}
    L -->|"لا"| M
    L -->|"نعم"| S["توقف بلا جواب"]
    M -->|"جواب"| A["الجواب النهائي"]
```

## الشرح

**الحلقة.** الحلقة بسيطة بشكل مدهش: نرسل للنموذج المهمة وسجل ما حدث حتى الآن. النموذج يرد إما بطلب أداة، وإما بالجواب النهائي. إذا طلب أداة، ننفذها ونضيف النتيجة إلى السجل، ونكرر. هذا هو قلب كل وكيل تقريبًا، من مساعدات البرمجة إلى وكلاء البحث. الفرق بينها في الأدوات والنموذج والتعليمات، لا في الحلقة.

**فكر ثم افعل (ReAct).** طريقة شائعة: قبل كل فعل، يكتب النموذج «فكرة» قصيرة تشرح لماذا يختار هذه الأداة. التفكير المكتوب يحسن القرارات، كما رأينا في الاستدلال (الوحدة 11)، ويجعل سلوك الوكيل مقروءًا لنا: حين يخطئ، نرى أين انحرف تفكيره.

**الأخطاء جزء من الحلقة.** أداة تفشل لأن الاسم خاطئ، فتعود رسالة الخطأ في السجل كأي نتيجة. النموذج يقرؤها ويصحح: «لا توجد وحدة بهذا الاسم؛ المتاح هو...». لهذا كتبنا رسائل خطأ مفيدة في الدرس السابق. رسالة «خطأ» وحدها لا تعلم النموذج شيئًا.

**حد الخطوات.** الوكيل قد يدور: يستدعي الأداة نفسها مرارًا، أو يتنقل بين أداتين بلا تقدم. كل خطوة تكلف مالًا ووقتًا. لذلك نضع حدًا أقصى، ونوقف الوكيل عنده بلا جواب، ونسجل الحالة لنفهم لماذا دار. «لا جواب» أفضل من حلقة بلا نهاية.

## احسبها بيدك

وحدة فيها 7 دروس. الخطوات: استدعاء واحد لقائمة الدروس، ثم 7 استدعاءات لعد الكلمات، ثم الجواب: 8 استدعاءات أدوات. ولو أخطأ الوكيل في اسم الوحدة أولًا، تصير 9. لذلك حد من 8 خطوات يكفي هذه المهمة بلا خطأ، لكنه يقطعها إذا أخطأ مرة واحدة. والحد يُختار من حجم المهام المتوقعة، مع هامش.

## جرّبها بالكود

```python
import re
from pathlib import Path
from labs.rag import DOCS as ROOT
from labs.toolkit import Tools

DOCS = ROOT / "en"                                                  # مسار مطلق من المختبر، لا يعتمد على مجلد التشغيل
tools = Tools()

@tools.register
def list_lessons(module: str) -> list:
    """List the lesson files of a course module."""
    folder = DOCS / module
    if not folder.is_dir():
        available = sorted(p.name for p in DOCS.iterdir() if p.is_dir() and p.name[:2].isdigit())
        raise ValueError(f"no module {module!r}; available: {available}")   # خطأ مفيد يذكر الأسماء الصحيحة
    return sorted(p.stem for p in folder.glob("*.md") if p.stem != "README")

@tools.register
def count_words(module: str, lesson: str) -> int:
    """Count the words in one lesson."""
    return len((DOCS / module / f"{lesson}.md").read_text(encoding="utf8").split())

def model(task, record):
    """بديل حتمي لنموذج لغوي: يقرأ السجل ويقرر كما يفعل نموذج يتبع ReAct"""
    if not record:
        return {"thought": "I need the module's lessons.", "tool": "list_lessons", "args": {"module": "15-rl"}}
    action, observation = record[-1]
    if not observation["ok"] and "available" in observation["error"]:
        names = re.findall(r"'([^']+)'", observation["error"].split("available: ")[1])   # نقرأ الأسماء بنمط، لا eval
        module = next(m for m in names if m.startswith("15"))
        return {"thought": f"Wrong name; the list says {module}.", "tool": "list_lessons", "args": {"module": module}}
    listed = next(obs["result"] for act, obs in record if act["tool"] == "list_lessons" and obs["ok"])
    module = next(act["args"]["module"] for act, obs in record if act["tool"] == "list_lessons" and obs["ok"])
    counted = {act["args"]["lesson"]: obs["result"] for act, obs in record if act["tool"] == "count_words"}
    missing = [lesson for lesson in listed if lesson not in counted]
    if missing:
        return {"thought": f"Count {missing[0]}.", "tool": "count_words", "args": {"module": module, "lesson": missing[0]}}
    longest = max(counted, key=counted.get)
    return {"answer": f"The longest lesson is {longest} with {counted[longest]} words."}

def run(task, policy, max_steps):
    record = []
    while len(record) < max_steps:
        action = policy(task, record)
        if "answer" in action:
            return action["answer"], record
        observation = tools.call({"tool": action["tool"], "args": action["args"]})   # نفذ، ثم أضف النتيجة أو الخطأ إلى السجل
        record.append((action, observation))
        print(f"  {len(record)}. {action['thought']:44} -> {str(observation.get('result', observation.get('error')))[:60]}")
    return None, record

task = "Which lesson in the reinforcement learning module is the longest?"
answer, record = run(task, model, max_steps=12)
print(f"answer after {len(record)} tool calls: {answer}")

stubborn = lambda task, record: {"thought": "Let me list again to be sure.", "tool": "list_lessons", "args": {"module": "15-reinforcement-learning"}}
answer, record = run(task, stubborn, max_steps=4)
print(f"looping agent stopped after {len(record)} calls, answer: {answer}")
```

```text
  1. I need the module's lessons.                 -> ValueError: no module '15-rl'; available: ['00-start-here',
  2. Wrong name; the list says 15-reinforcement-learning. -> ['01-agent-and-reward', '02-bandits', '03-q-learning', '04-d
  3. Count 01-agent-and-reward.                   -> 1357
  4. Count 02-bandits.                            -> 1096
  5. Count 03-q-learning.                         -> 1287
  6. Count 04-deep-q-networks.                    -> 1371
  7. Count 05-policy-gradients.                   -> 1174
  8. Count 06-ppo.                                -> 1422
  9. Count 07-rlhf.                               -> 1499
answer after 9 tool calls: The longest lesson is 07-rlhf with 1499 words.
  1. Let me list again to be sure.                -> ['01-agent-and-reward', '02-bandits', '03-q-learning', '04-d
  2. Let me list again to be sure.                -> ['01-agent-and-reward', '02-bandits', '03-q-learning', '04-d
  3. Let me list again to be sure.                -> ['01-agent-and-reward', '02-bandits', '03-q-learning', '04-d
  4. Let me list again to be sure.                -> ['01-agent-and-reward', '02-bandits', '03-q-learning', '04-d
looping agent stopped after 4 calls, answer: None
```

الوكيل أخطأ في اسم الوحدة أولًا، فعادت رسالة خطأ فيها الأسماء الصحيحة، فصحح نفسه. ثم عد كلمات كل درس واحدًا بعد الآخر، ثم أجاب. كل قرار جاء من قراءة السجل. والوكيل العنيد الذي يكرر الأداة نفسها أوقفه حد الخطوات بلا جواب، بدل أن يدور إلى الأبد. ملاحظة: «النموذج» هنا قواعد مكتوبة، كي يعمل الكود بلا خادم. النموذج اللغوي الحقيقي يتخذ القرارات نفسها من قراءة السجل، لكن الحلقة والأدوات والسجل هي نفسها حرفيًا.

## أخطاء شائعة

- **بلا حد للخطوات.** وكيل يدور يستهلك المال بلا نهاية.
- **إخفاء الأخطاء عن النموذج.** لا يستطيع التصحيح مما لا يراه.
- **سجل يكبر بلا حد.** نتائج أدوات طويلة تملأ نافذة السياق؛ اختصرها.
- **الثقة بالجواب دون فحص السجل.** الوكيل قد يجيب قبل أن يجمع ما يكفي.
- **أدوات تفعل أكثر من شيء.** أداة واحدة لكل عمل واضح أسهل على النموذج.

## تمارين

**1.** وحدة فيها 10 دروس. كم استدعاء أداة يحتاج الوكيل في الكود بلا أخطاء؟

<details>
<summary>الحل</summary>

11: قائمة واحدة و10 عدّات.

</details>

**2.** لماذا نضيف رسالة الخطأ إلى السجل بدل إيقاف الوكيل؟

<details>
<summary>الحل</summary>

كي يقرأها النموذج ويصحح طلبه، كما صحح الوكيل اسم الوحدة.

</details>

**3.** كيف تكتشف أن وكيلًا يدور قبل أن يبلغ الحد؟

<details>
<summary>الحل</summary>

مثلًا: إذا تكرر الطلب نفسه بالمعاملات نفسها مرتين متتاليتين، فالنتيجة لن تتغير؛ أوقفه أو نبهه.

</details>

## الخلاصة

- حلقة الوكيل: النموذج يقرأ السجل، فيطلب أداة أو يجيب.
- ReAct: فكرة مكتوبة قبل كل فعل، تحسن القرار وتجعله مقروءًا.
- رسائل الخطأ المفيدة تجعل الوكيل يصحح نفسه.
- قسنا: الوكيل صحح اسمًا خاطئًا، والحد أوقف وكيلًا يدور.

## المراجع

1. Yao et al. (2022)، [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
2. Shinn et al. (2023)، [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)
3. Anthropic (2024)، [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/03-agent-loop.md) · [السابق: استدعاء الأدوات](../22-agents/02-tool-calling.md) · [التالي: التخطيط والتصحيح](../22-agents/04-planning.md)
<!-- /nav -->
