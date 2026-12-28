<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/04-bpe-from-scratch.md) · [السابق: Tokens: كيف يقرأ النموذج النص؟](../09-nlp/03-tokenization.md) · [التالي: Embeddings: المعنى كموقع](../09-nlp/05-embeddings.md)
<!-- /nav -->

# ابنِ BPE من الصفر

## ماذا ستتعلم

- خوارزمية BPE خطوة بخطوة: عد الأزواج، ودمج الأكثر تكرارًا، والتكرار.
- كتابة tokenizer كامل في أقل من أربعين سطرًا.
- الترميز وفك الترميز، ولماذا يجب أن يطبق الدمج بالترتيب نفسه.

## المشكلة

عرفنا ماذا تفعل قطع الكلمات. لكن من يقرر أن «ال» قطعة و«تاب» قطعة؟ لا أحد يكتب هذه القائمة باليد. BPE خوارزمية بسيطة تبنيها من البيانات وحدها، وهي أساس الـtokenizers في أغلب النماذج الكبيرة. أفضل طريقة لفهمها أن تكتبها.

## مثال من الحياة

كاتب يختصر في ملاحظاته: يلاحظ أنه يكتب «الذكاء الاصطناعي» كثيرًا، فيستبدلها بـ«ذ.ص». ثم يلاحظ أن «ذ.ص» تتبعها «التوليدي» غالبًا، فيختصر الاثنين معًا. كل اختصار جديد يبنى على السابق. BPE يفعل هذا على مستوى الحروف.

## الفكرة بالرسم

```mermaid
flowchart TB
    A["ابدأ بالحروف"] --> B["عد كل زوج متجاور"]
    B --> C["ادمج الزوج الأكثر تكرارًا في رمز جديد"]
    C --> D{"بلغت المفردات الحجم المطلوب؟"}
    D -->|"لا"| B
    D -->|"نعم"| E["قائمة الدمج المرتبة = الـtokenizer"]
```

## الشرح

**التدريب.** نقسم النص إلى كلمات، وكل كلمة إلى حروف. نعد كل زوج من الرموز المتجاورة في كل الكلمات، مع تكرار الكلمة. نأخذ الزوج الأكثر تكرارًا، مثلًا «ا» و«ل»، ونستبدله في كل مكان برمز جديد «ال». نسجل هذا الدمج، ونكرر. بعد آلاف الدمجات تصير الكلمات الشائعة رمزًا واحدًا.

**الترميز.** لترميز نص جديد، نقسمه إلى حروف، ونطبق الدمجات بالترتيب الذي تعلمناه: الدمج الأول أولًا. الترتيب مهم: لو طبقنا دمجًا متأخرًا قبل مبكر، قد نحصل على قطع مختلفة عن التي رآها النموذج في التدريب. وفك الترميز سهل: نلصق نصوص الرموز ببعضها.

**في الواقع.** tokenizer نموذجنا في الوحدة 16 يعمل على البايتات بدل الحروف، كي يقرأ أي لغة ورمز تعبيري، ويستخدم كومة أولويات كي يتدرب على ملايين الكلمات في ثوانٍ. لكن الفكرة هي نفسها التي نكتبها هنا في صورتها البسيطة.

## احسبها بيدك

الكلمات وتكرارها: «low» خمس مرات، و«lower» مرتان، و«lowest» مرة. الأزواج: «l o» يظهر $5 + 2 + 1 = 8$ مرات، و«o w» كذلك 8، و«w e» يظهر $2 + 1 = 3$. الأكثر «l o» (التعادل يُحسم بأول ظهور)، فندمجه إلى «lo». الآن «lo w» يظهر 8 مرات، فندمجه إلى «low». بعد دمجين صارت «low» رمزًا واحدًا، و«lower» صارت «low» ثم «e» ثم «r».

## جرّبها بالكود

```python
from collections import Counter

def pairs(words):
    counts = Counter()
    for word, n in words.items():
        for pair in zip(word, word[1:]):
            counts[pair] += n
    return counts

def apply(word, pair):
    out, i = [], 0
    while i < len(word):
        if word[i:i + 2] == pair:
            out.append(word[i] + word[i + 1])
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)

def train(text, merges_wanted):
    words = Counter(tuple(w) for w in text.split())
    merges = []
    for _ in range(merges_wanted):
        counts = pairs(words)
        if not counts:
            break
        best = max(counts, key=counts.get)          # أول زوج بأعلى عدد يفوز عند التعادل
        merges.append(best)
        words = Counter({apply(w, best): n for w, n in words.items()})
    return merges

def encode(word, merges):
    word = tuple(word)
    for pair in merges:                              # بالترتيب الذي تعلمناه
        word = apply(word, pair)
    return list(word)

text = "low " * 5 + "lower " * 2 + "lowest"
print("first pair counts:", dict(sorted(pairs(Counter(tuple(w) for w in text.split())).items(), key=lambda kv: -kv[1])[:3]))
merges = train(text, 4)
print("merges:", ["".join(m) for m in merges])
for word in ("low", "lower", "lowest", "slow", "newer"):
    print(f"{word:7} -> {encode(word, merges)}")

arabic = "الكتاب " * 4 + "الكاتب " * 3 + "المكتبة " * 2 + "كتب " * 3 + "يكتب " * 2
merges_ar = train(arabic, 6)
print("Arabic merges:", ["".join(m) for m in merges_ar])
for word in ("الكتب", "مكتب", "يكتبون"):
    pieces = encode(word, merges_ar)
    print(f"{word} -> {pieces}  decoded back: {''.join(pieces) == word}")
```

```text
first pair counts: {('l', 'o'): 8, ('o', 'w'): 8, ('w', 'e'): 3}
merges: ['lo', 'low', 'lowe', 'lower']
low     -> ['low']
lower   -> ['lower']
lowest  -> ['lowe', 's', 't']
slow    -> ['s', 'low']
newer   -> ['n', 'e', 'w', 'e', 'r']
Arabic merges: ['كت', 'ال', 'كتب', 'الكت', 'الكتا', 'الكتاب']
الكتب -> ['ال', 'كتب']  decoded back: True
مكتب -> ['م', 'كتب']  decoded back: True
يكتبون -> ['ي', 'كتب', 'و', 'ن']  decoded back: True
```

بعد دمجين صارت «low» رمزًا، ثم تعلمت الخوارزمية «lowe» و«lower» لأن «lower» تكررت أكثر من «lowest». والكلمة الجديدة «slow» قُسّمت إلى «s» و«low» دون أن تراها، أما «newer» فبقيت حروفًا لأن لا شيء منها في القائمة. وفي العربية تعلمت «كت» و«ال» أولًا لأنهما الأكثر تكرارًا، ثم «كتب»، ثم بنت «الكتاب» قطعة قطعة، فقسمت «يكتبون» إلى «ي» و«كتب» و«و» و«ن». وفك الترميز يعيد الكلمة كما هي دائمًا.

## أخطاء شائعة

- **تطبيق الدمجات بترتيب مختلف عن التدريب.** يعطي قطعًا لم يرها النموذج.
- **الدمج عبر حدود الكلمات.** ينشئ رموزًا مثل «في ال» تضيع المعنى.
- **عد الأزواج دون تكرار الكلمة.** الكلمة الشائعة يجب أن تؤثر أكثر.
- **إعادة عد كل الأزواج بعد كل دمج على نص ضخم.** بطيء جدًا؛ النسخ الحقيقية تحدّث العد محليًا.
- **الحروف بدل البايتات في tokenizer حقيقي.** حرف لم يُرَ في التدريب يصير مجهولًا.

## تمارين

**1.** الكلمات «ab» ثلاث مرات و«abc» مرتين. ما أول دمج وما الثاني؟

<details>
<summary>الحل</summary>

«a b» يظهر 5 مرات فهو الأول، ثم «ab c» مرتين فهو الثاني.

</details>

**2.** كم رمزًا في المفردات بعد 1000 دمج إذا بدأنا بـ256 بايتًا؟

<details>
<summary>الحل</summary>

$256 + 1000 = 1256$: كل دمج يضيف رمزًا واحدًا.

</details>

**3.** لماذا قسمت خوارزميتنا «يكتبون» إلى «ي» و«كتب» و«و» و«ن» لا إلى «ي» و«كتب» و«ون»؟

<details>
<summary>الحل</summary>

لأن «ون» لم تظهر في نص التدريب الصغير، فلم يتعلم دمجها. مع نص أكبر تصير لاحقة شائعة فتُدمج.

</details>

## الخلاصة

- BPE: ابدأ بالحروف، وادمج الزوج الأكثر تكرارًا، وكرر.
- الـtokenizer هو قائمة الدمج المرتبة.
- الترميز يطبق الدمجات بالترتيب نفسه، وفك الترميز لصق.
- الكلمات الجديدة تُقسم إلى قطع معروفة دون رمز مجهول.

## المراجع

1. Kudo (2018)، [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959)
2. Sennrich, Haddow & Birch (2015)، [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
3. Radford et al. (2019)، [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/04-bpe-from-scratch.md) · [السابق: Tokens: كيف يقرأ النموذج النص؟](../09-nlp/03-tokenization.md) · [التالي: Embeddings: المعنى كموقع](../09-nlp/05-embeddings.md)
<!-- /nav -->
