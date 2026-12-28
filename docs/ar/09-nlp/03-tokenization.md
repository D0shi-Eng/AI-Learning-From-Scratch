<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/03-tokenization.md) · [السابق: خصوصية اللغة العربية](../09-nlp/02-arabic-nlp.md) · [التالي: ابنِ BPE من الصفر](../09-nlp/04-bpe-from-scratch.md)
<!-- /nav -->

# Tokens: كيف يقرأ النموذج النص؟

## ماذا ستتعلم

- ثلاث طرق لتقسيم النص: الحروف، والكلمات، وقطع الكلمات (subwords).
- الموازنة بين حجم المفردات وطول السلسلة.
- كيف يقسم tokenizer نموذجنا العربية والإنجليزية فعلًا.

## المشكلة

رأينا أن الكلمات العربية كثيرة جدًا ونادرة. لو قسمنا بالحروف، تصير المفردات صغيرة، لكن الجملة الواحدة تصبح سلسلة طويلة جدًا، والنموذج يدفع ثمن كل رمز في الحساب وفي نافذة السياق. نحتاج إلى وحدة وسطى: أكبر من الحرف وأصغر من الكلمة، تتكرر بما يكفي للتعلم.

## مثال من الحياة

لعبة المكعبات: بالمكعبات الصغيرة جدًا تبني أي شكل، لكن تحتاج إلى آلاف القطع ووقتًا طويلًا. بقطع جاهزة كبيرة، مثل باب ونافذة، تبني بسرعة، لكن لا تستطيع بناء شكل لم تُصنع له قطعة. المجموعة الذكية فيها قطع صغيرة للتفاصيل، وقطع كبيرة للأجزاء الشائعة.

## الفكرة بالرسم

```mermaid
flowchart TB
    T["«والكتاب مفيد»"]
    T --> C["حروف: 13 رمزًا، مفردات صغيرة"]
    T --> W["كلمات: 2 رمزان، مفردات ضخمة"]
    T --> S["قطع: والك + تاب + مفيد"]
```

## الشرح

**الحروف.** المفردات صغيرة جدًا، ولا توجد كلمة مجهولة أبدًا. لكن السلسلة طويلة، والنموذج يتعلم بصعوبة أن «ك ت ا ب» وحدة واحدة. وكلفة الانتباه تكبر بمربع الطول.

**الكلمات.** السلسلة قصيرة، لكن المفردات ضخمة، وأي كلمة لم تُرَ في التدريب تصير رمزًا مجهولًا `<unk>`. في العربية، مع كثرة الصيغ، هذا يحدث كثيرًا.

**قطع الكلمات.** نبدأ بالحروف أو البايتات، ونضيف إلى المفردات أكثر القطع تكرارًا، حتى نبلغ حجمًا نختاره، مثل 8192 أو 100 ألف. الكلمات الشائعة تصير رمزًا واحدًا، والنادرة تتكون من عدة قطع، ولا كلمة مجهولة أبدًا لأن البايتات تبقى في المفردات. هذه طريقة BPE التي تستخدمها أغلب النماذج الحديثة.

**العدل بين اللغات.** الـtokenizer الذي تعلم من نص أغلبه إنجليزي يقسم العربية إلى قطع أكثر لكل كلمة. النتيجة أن الجملة العربية تكلف رموزًا أكثر: أبطأ، وأغلى إذا كنت تدفع لكل رمز، وتملأ نافذة السياق أسرع. هذا من أسباب ضعف بعض النماذج في العربية.

## احسبها بيدك

جملة «the cat sat on the mat» فيها 22 حرفًا، و6 كلمات. بالحروف 22 رمزًا، وبالكلمات 6. نافذة سياق بطول 256 رمزًا تتسع لنحو 256 / 22 × 6 ≈ 70 كلمة بالحروف، و256 كلمة بالكلمات. وقطع الكلمات بمتوسط 1.65 رمز لكل كلمة تتسع لنحو $256 / 1.65 \approx 155$ كلمة.

## جرّبها بالكود

```python
import re
from collections import Counter

train = "the cat sat on the mat . the dog sat on the log . a cat and a dog played"
test = "the cats sat on a mat"

characters = sorted(set(train))
words = sorted(set(train.split()))
print(f"character vocabulary: {len(characters)}  word vocabulary: {len(words)}")
print("characters:", len(test), "tokens  words:", len(test.split()), "tokens")
unknown = [w for w in test.split() if w not in words]
print("words never seen in training:", unknown)

# قطع بسيطة: الكلمة كاملة إن عرفناها، وإلا أطول بادئة معروفة ثم الباقي حرفًا حرفًا
def subwords(word):
    if word in words:
        return [word]
    for end in range(len(word) - 1, 0, -1):
        if word[:end] in words:
            return [word[:end]] + [f"##{c}" for c in word[end:]]
    return [f"##{c}" if i else c for i, c in enumerate(word)]

print("subwords:", [piece for w in test.split() for piece in subwords(w)])
```

```text
character vocabulary: 16  word vocabulary: 11
characters: 21 tokens  words: 6 tokens
words never seen in training: ['cats']
subwords: ['the', 'cat', '##s', 'sat', 'on', 'a', 'mat']
```

الحروف لا تجهل شيئًا لكنها طويلة، والكلمات قصيرة لكنها جهلت «cats». القطع البسيطة عرفت «cat» وأضافت «s». الـtokenizer الحقيقي يتعلم قطعه من البيانات. هذا tokenizer نموذجنا من الوحدة 16، بمفردات 8192، تعلم من نص ربعه تقريبًا عربي:

> تحتاج هذه الكتلة إلى ملفات على جهازك. أنشئها أولًا بأوامر درس [درّب نموذج 1M](../16-train-from-scratch/09-train-1m.md).

<!-- skip: needs the trained tokenizer and the Wikipedia files on the author's machine -->
```python
import re
from pathlib import Path
from labs.llm.corpus import clean, read_parquet
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
folder = Path("datasets/wikipedia")
for name, file in (("Arabic", "20231101.ar-train-00004-of-00007.parquet"), ("English", "20231101.simple-train-00000-of-00001.parquet")):
    text = " ".join(clean(t) for _, t in read_parquet(folder / file, 200_000))[:200_000]
    tokens = tokenizer.encode(text)
    word_count = len(re.findall(r"[^\W\d_]+", text))
    print(f"{name}: {len(tokens) / word_count:.2f} tokens per word, {len(text) / len(tokens):.2f} characters per token")
for word in ("والكتاب", "بالمدرسة", "يكتبون", "the", "international"):
    print(f"  {word:15} -> {[tokenizer.decode([t]) for t in tokenizer.encode(' ' + word)]}")
```

```text
Arabic: 1.96 tokens per word, 3.13 characters per token
English: 1.65 tokens per word, 3.66 characters per token
  والكتاب         -> [' والك', 'تاب']
  بالمدرسة        -> [' بالم', 'درسة']
  يكتبون          -> [' ي', 'كتب', 'ون']
  the             -> [' the']
  international   -> [' international']
```

الكلمة العربية تكلف رموزًا أكثر من الإنجليزية، مع أن tokenizer نموذجنا دُرّب على العربية أيضًا. ولاحظ أنه فصل «يكتبون» إلى سابقة وجذر ولاحقة دون أن نعلمه الصرف. لكنه قسم «والكتاب» إلى «والك» و«تاب»: القطع تتبع التكرار في البيانات، لا قواعد اللغة.

## أخطاء شائعة

- **مقارنة نماذج بعدد الرموز.** مئة رمز من tokenizer تختلف عن مئة من آخر.
- **تغيير الـtokenizer بعد التدريب.** النموذج تعلم أرقام رموز محددة.
- **نسيان المسافة في بداية الكلمة.** « the» و«the» رمزان مختلفان غالبًا.
- **tokenizer بمفردات صغيرة جدًا لنموذج كبير.** السلاسل تطول بلا داعٍ.
- **تجاهل كلفة العربية في الرموز** عند تقدير السعر أو طول السياق.

## تمارين

**1.** مستند عربي فيه 1000 كلمة، والـtokenizer يعطي 1.96 رمز لكل كلمة. كم رمزًا؟ وكم لو كان 3 رموز لكل كلمة؟

<details>
<summary>الحل</summary>

1960 رمزًا، و3000 رمز: أكثر بـ53%، فالكلفة والزمن أكثر بالنسبة نفسها تقريبًا.

</details>

**2.** لماذا لا يوجد رمز مجهول في BPE على مستوى البايت؟

<details>
<summary>الحل</summary>

لأن البايتات الـ256 كلها في المفردات، فأي نص يمكن كتابته بها في أسوأ الأحوال.

</details>

**3.** ما عيب مفردات بمليون رمز؟

<details>
<summary>الحل</summary>

طبقة التضمين وطبقة الإخراج تصيران ضخمتين، وأغلب الرموز نادرة فلا يتعلمها النموذج جيدًا.

</details>

## الخلاصة

- الحروف: مفردات صغيرة وسلاسل طويلة. الكلمات: العكس، ومع كلمات مجهولة.
- قطع الكلمات وسط: الشائع رمز واحد، والنادر قطع، ولا مجهول.
- قسنا: العربية 1.96 رمز للكلمة، والإنجليزية 1.65، في tokenizer نموذجنا.
- القطع تتبع التكرار لا الصرف.

## المراجع

1. Sennrich, Haddow & Birch (2015)، [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
2. Kudo & Richardson (2018)، [SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226)
3. Petrov et al. (2023)، [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/03-tokenization.md) · [السابق: خصوصية اللغة العربية](../09-nlp/02-arabic-nlp.md) · [التالي: ابنِ BPE من الصفر](../09-nlp/04-bpe-from-scratch.md)
<!-- /nav -->
