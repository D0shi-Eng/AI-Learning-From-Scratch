<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/06-multi-agent.md) · [السابق: MCP](../22-agents/05-mcp.md) · [التالي: تقييم الوكلاء](../22-agents/07-evaluating-agents.md)
<!-- /nav -->

# الأنظمة متعددة الوكلاء

## ماذا ستتعلم

- متى يفيد تقسيم العمل بين عدة وكلاء، ومتى يضر.
- نمط المنسق والعمال، ونمط المراجع، ونمط التصويت.
- لماذا تتراكم الأخطاء في سلسلة وكلاء، وكيف يوقفها المراجع، بقياس.

## المشكلة

مهمة كبيرة، مثل «اكتب تقريرًا عن سوق السيارات الكهربائية»، تحتاج بحثًا في مصادر كثيرة، وتحليل أرقام، وكتابة، ومراجعة. وكيل واحد بسياق واحد يمتلئ سياقه بنتائج البحث، ويضيع بين الأدوار. الفكرة الجذابة: فريق وكلاء، لكل وكيل دور. لكن كل وكيل يخطئ أحيانًا، وكل تسليم بين وكيلين فرصة لضياع معلومة. فهل الفريق أفضل فعلًا؟

## مثال من الحياة

خط تجميع في مصنع: عشر محطات، كل محطة تتقن عملها بنسبة 95%. يبدو ممتازًا. لكن القطعة تمر بالمحطات العشر، فلا تخرج سليمة إلا إذا نجحت كلها: $0.95^{10} \approx 60\%$. لذلك تضع المصانع محطات فحص بين المراحل: قطعة معيبة تُكتشف مبكرًا وتُصلح، بدل أن تمر بالمحطات كلها.

## الفكرة بالرسم

```mermaid
flowchart TB
    O["المنسق: يقسم ويجمع"] --> W1["عامل 1"]
    O --> W2["عامل 2"]
    O --> W3["عامل 3"]
    W1 --> R["المراجع: يفحص قبل الدمج"]
    W2 --> R
    W3 --> R
    R --> O
```

## الشرح

**المنسق والعمال.** وكيل منسق يقسم المهمة إلى أجزاء مستقلة، ويرسل كل جزء إلى عامل بسياق نظيف، ثم يجمع النتائج. الفائدة الحقيقية: كل عامل يرى جزءه فقط، فيبقى سياقه صغيرًا ومركزًا، والأجزاء المستقلة تعمل بالتوازي فتنتهي أسرع. ينجح هذا حين تكون الأجزاء مستقلة فعلًا، مثل البحث في عشرة مصادر مختلفة.

**تراكم الأخطاء.** في سلسلة، كل وكيل يبني على ناتج سابقه. إذا كان كل وكيل صحيحًا باحتمال $p$، فالسلسلة كلها صحيحة باحتمال $p^n$. والأسوأ: الخطأ لا يبقى صغيرًا، فالوكيل التالي يبني عليه بثقة. لهذا السلاسل الطويلة من الوكلاء هشة، وكل وكيل إضافي يجب أن يبرر وجوده.

**المراجع.** وكيل مراجع يفحص ناتج كل خطوة قبل أن يمر، كمحطة الفحص في المصنع. إذا اكتشف خطأ، تُعاد الخطوة. المراجع لا يكتشف كل خطأ، لكن حتى مراجع يكتشف 80% من الأخطاء يغير النتيجة كثيرًا، كما سنقيس. وأفضل مراجعة تستعمل طريقة مستقلة عن الحل (الدرس 04)، لا مجرد وكيل آخر يقرأ ويوافق.

**التصويت.** عدة وكلاء يحلون المسألة نفسها مستقلين، ونأخذ جواب الأغلبية، كتصويت الأغلبية في الاستدلال (الوحدة 11). يفيد حين تكون الأخطاء مستقلة وكل وكيل أفضل من الصدفة. لكنه يضاعف التكلفة، ولا يفيد إذا شارك الوكلاء الخطأ نفسه، كأن يكونوا نسخًا من النموذج نفسه بالطلب نفسه.

## احسبها بيدك

سلسلة من 5 وكلاء، كل منهم صحيح بنسبة 95%: $0.95^5 = 0.774$. مع مراجع بعد كل خطوة يكتشف 80% من الأخطاء وتُعاد الخطوة مرة: الخطوة تفشل فقط إذا أخطأت ولم يُكتشف الخطأ ($0.05 \times 0.2 = 0.01$)، أو اكتُشف وأخطأت الإعادة ($0.05 \times 0.8 \times 0.05 = 0.002$). نجاح الخطوة 0.988، والسلسلة $0.988^5 = 0.94$.

## جرّبها بالكود

```python
from pathlib import Path
import numpy as np
from labs.rag import DOCS
from labs.toolkit import Tools

tools = Tools()

@tools.register
def count_words(path: str) -> int:
    """Count the words in one course file."""
    return len(Path(path).read_text(encoding="utf8").split())

def worker(name, paths):
    results = {p: tools.call({"tool": "count_words", "args": {"path": p}})["result"] for p in paths}   # العامل يرى جزءه فقط
    print(f"  {name}: {len(paths)} files, {sum(results.values())} words")
    return results

def orchestrator(modules, workers=3):
    files = sorted(str(p) for m in modules for p in (DOCS / "en" / m).glob("0*.md"))
    shares = [files[i::workers] for i in range(workers)]               # أجزاء مستقلة: تعمل بالتوازي في نظام حقيقي
    merged = {}
    for i, share in enumerate(shares, 1):
        merged.update(worker(f"worker {i}", share))
    return {m: Path(max((p for p in merged if Path(p).parent.name == m), key=merged.get)).stem for m in modules}

print("longest lesson per module:", orchestrator(["13-audio", "14-multimodal", "15-reinforcement-learning"]))

rng = np.random.default_rng(0)
trials, p = 20000, 0.95

def chain(n, review=None):
    correct = np.ones(trials, bool)
    calls = np.zeros(trials)
    for _ in range(n):
        ok = rng.random(trials) < p
        calls += 1
        if review:
            caught = ~ok & (rng.random(trials) < review)                 # المراجع يكتشف جزءًا من الأخطاء
            calls += 1 + caught
            ok = np.where(caught, rng.random(trials) < p, ok)          # أعد الخطوة مرة واحدة
        correct &= ok
    return correct.mean(), calls.mean()

print()
for n in (1, 3, 5, 10):
    plain, plain_calls = chain(n)
    reviewed, reviewed_calls = chain(n, review=0.8)
    print(f"chain of {n:2}: alone {plain:.1%} ({plain_calls:.0f} calls), with reviewer {reviewed:.1%} ({reviewed_calls:.1f} calls)")

single = rng.random(trials) < 0.7
votes = (rng.random((trials, 5)) < 0.7).sum(1) >= 3                  # خمسة مستقلون، والأغلبية تفوز
shared = np.repeat(rng.random((trials, 1)) < 0.7, 5, axis=1).sum(1) >= 3   # خمس نسخ تشارك الخطأ نفسه
print(f"\none agent 70%: {single.mean():.1%}; vote of 5 independent: {votes.mean():.1%}; vote of 5 identical copies: {shared.mean():.1%}")
```

```text
  worker 1: 6 files, 8243 words
  worker 2: 5 files, 6353 words
  worker 3: 5 files, 6575 words
longest lesson per module: {'13-audio': '05-audio-classification', '14-multimodal': '02-clip', '15-reinforcement-learning': '07-rlhf'}

chain of  1: alone 95.0% (1 calls), with reviewer 98.8% (2.0 calls)
chain of  3: alone 85.8% (3 calls), with reviewer 96.4% (6.1 calls)
chain of  5: alone 77.1% (5 calls), with reviewer 94.0% (10.2 calls)
chain of 10: alone 60.1% (10 calls), with reviewer 88.8% (20.4 calls)

one agent 70%: 70.1%; vote of 5 independent: 83.7%; vote of 5 identical copies: 70.1%
```

المنسق قسم 16 ملفًا بين ثلاثة عمال، كل عامل رأى جزءه فقط، ثم دمج النتائج. وفي المحاكاة: السلسلة وحدها تنهار مع الطول، من 95% لوكيل واحد إلى نحو 60% لعشرة، تمامًا كما في حساب المصنع. والمراجع أبقاها فوق 88% حتى مع عشرة وكلاء، مقابل نحو ضعف الاستدعاءات. وفي التصويت: خمسة وكلاء مستقلون رفعوا الدقة من 70% إلى نحو 84%، أما خمس نسخ تشارك الخطأ نفسه فلم تضف شيئًا: الاستقلال شرط التصويت.

## أخطاء شائعة

- **فريق وكلاء لمهمة يكفيها وكيل واحد.** تكلفة أكثر وأخطاء تسليم أكثر.
- **سلسلة طويلة بلا فحص.** الأخطاء تتراكم أُسيًا.
- **تصويت بين نسخ متطابقة.** الخطأ المشترك لا يصححه التصويت.
- **تقسيم مهمة أجزاؤها مترابطة.** العمال يحتاجون ما لا يرونه.
- **مراجع يوافق على كل شيء.** المراجعة تحتاج طريقة مستقلة، لا قراءة ثانية فقط.

## تمارين

**1.** سلسلة من 4 وكلاء، كل منهم صحيح بنسبة 90%. ما احتمال صحة السلسلة؟

<details>
<summary>الحل</summary>

$0.9^4 = 0.656$.

</details>

**2.** ثلاثة وكلاء مستقلون، كل منهم صحيح بنسبة 80%، والأغلبية تفوز. ما احتمال صحة الأغلبية؟

<details>
<summary>الحل</summary>

$0.8^3 + 3 \times 0.8^2 \times 0.2 = 0.512 + 0.384 = 0.896$.

</details>

**3.** متى يكون تقسيم المهمة بين عمال فكرة سيئة؟

<details>
<summary>الحل</summary>

حين تعتمد الأجزاء على بعضها، كفصول قصة واحدة يجب أن تتسق، فكل عامل يحتاج ما كتبه الآخرون.

</details>

## الخلاصة

- المنسق والعمال يفيد للأجزاء المستقلة، بسياقات صغيرة وتوازٍ.
- السلسلة صحيحة باحتمال $p^n$؛ قسنا: من 95% إلى نحو 60% بعشرة وكلاء.
- المراجع أبقى السلسلة فوق 88% بنحو ضعف الاستدعاءات.
- التصويت يفيد بين وكلاء مستقلين فقط.

## المراجع

1. Anthropic (2025)، [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
2. Du et al. (2023)، [Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://arxiv.org/abs/2305.14325)
3. Cemri et al. (2025)، [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/06-multi-agent.md) · [السابق: MCP](../22-agents/05-mcp.md) · [التالي: تقييم الوكلاء](../22-agents/07-evaluating-agents.md)
<!-- /nav -->
