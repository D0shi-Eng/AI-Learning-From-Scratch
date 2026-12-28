<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/02-arabic-nlp.md) · [السابق: النص كبيانات](../09-nlp/01-text-as-data.md) · [التالي: Tokens: كيف يقرأ النموذج النص؟](../09-nlp/03-tokenization.md)
<!-- /nav -->

# خصوصية اللغة العربية

## ماذا ستتعلم

- ما الذي يجعل العربية صعبة على الحاسوب: الصرف الغني، والسوابق واللواحق، والتشكيل، وأشكال الحروف.
- توحيد الكتابة: الهمزات والألف المقصورة والتاء المربوطة والتطويل.
- قياس أثر ذلك على حجم المفردات في ويكيبيديا العربية الحقيقية.

## المشكلة

في الإنجليزية، «book» و«books» كلمتان. في العربية، من الجذر «كتب» نحصل على كتاب، وكتب، وكاتب، ومكتبة، ويكتبون، وسيكتبونها، وبالكتاب، وللكتاب، وكلها كلمات منفصلة إذا قسمنا النص بالمسافات. وتكتب الكلمة نفسها بأشكال مختلفة: «إسلام» و«اسلام»، و«مكتبة» و«مكتبه». النموذج الذي يعامل كل شكل كوحدة مستقلة يرى كلمات نادرة كثيرة، ويتعلم من كل منها القليل.

## مثال من الحياة

قاموس يضع كل صيغة في مدخل منفصل: «كتب»، و«يكتب»، و«كاتب»، و«بالكتاب». يصير القاموس ضخمًا، وتجد كلمة في صفحة وأختها في صفحة بعيدة. القاموس العربي الحقيقي يرتب حسب الجذر، فتجد العائلة كلها معًا.

## الفكرة بالرسم

```mermaid
flowchart TB
    R["جذر: ك ت ب"] --> P["وزن: كاتب، مكتوب، مكتبة"]
    P --> A["لواصق: و + ب + ال + كتاب"]
    A --> W["كلمة مكتوبة واحدة: وبالكتاب"]
```

## الشرح

**الصرف.** الكلمة العربية تتكون غالبًا من جذر ثلاثي يوضع في وزن، ثم تلتصق بها حروف: العطف «و» و«ف»، والجر «ب» و«ل» و«ك»، والتعريف «ال»، والضمائر في آخرها مثل «ها» و«هم». كلمة واحدة مكتوبة قد تساوي جملة إنجليزية: «فسيكفيكهم» تعني «so He will suffice you against them».

**أشكال الحروف.** الألف تكتب أ وإ وآ وا، وكثير من الكتّاب لا يهتمون بالهمزة. الياء في آخر الكلمة تكتب ى أو ي. والتاء المربوطة ة تكتب أحيانًا ه. والتطويل «ـ» يمد الكلمة للزينة. والتشكيل غائب عن أغلب النصوص، فكلمة «علم» قد تكون عِلم أو عَلَم أو عُلِّم. لذلك نوحد الكتابة قبل المعالجة: نحذف التطويل والتشكيل، ونوحد الألف، وأحيانًا الياء والتاء.

**الثمن.** التوحيد يدمج كلمات مختلفة فعلًا: «مكتبة» و«مكتبه» (مكتبُه) تصيران واحدة. وحذف السوابق بقواعد بسيطة يخطئ: «وصل» ليست «و» + «صل». الحل الحديث لا يعتمد على قواعد نكتبها: الـtokenizer بطريقة BPE يتعلم من البيانات أن «ال» و«و» قطع متكررة، فيفصلها وحده، كما سنرى في الدرسين التاليين.

## احسبها بيدك

كلمة «بالكتابة» تبدأ بالسابقة «بال»، فنحذفها وتبقى «كتابة»، وطولها 5 أحرف أي ثلاثة أو أكثر، فنقبل. أما «وصل»: لو حذفنا «و» تبقى «صل»، حرفان فقط، فالقاعدة «أبقِ ثلاثة أحرف على الأقل» تمنع الحذف. لكن القاعدة نفسها تحذف الكاف من «كثيرون» فتبقى «ثيرون»، لأن الكاف قد تكون حرف تشبيه. القواعد تنقذ حالات وتفسد أخرى.

## جرّبها بالكود

```python
import re
from collections import defaultdict
from labs.llm.corpus import clean

def normalise(word):
    word = re.sub("[إأآ]", "ا", word)               # توحيد الألف
    return word.replace("ى", "ي").replace("ة", "ه")

PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ل", "ك")
def strip_prefix(word):
    for p in PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3:   # أبقِ ثلاثة أحرف على الأقل
            return word[len(p):]
    return word

raw = "ذهبَ الطـــلاب إلى المكتبة، وقرأوا الكتاب. وبالكتاب يتعلم الطالب، وللكتاب قيمة، وفي مكتبه كتب. كتب عن الإسلام كثيرون، وقرأ الطالب عن الاسلام."
text = clean(raw)
print("cleaned:", text)
words = re.findall(r"[^\W\d_]+", text)
print("words:", len(words), " unique:", len(set(words)))
print("unique after normalising:", len(set(map(normalise, words))))
stems = [strip_prefix(normalise(w)) for w in words]
print("unique after stripping prefixes:", len(set(stems)))
groups = defaultdict(set)
for word, stem in zip(words, stems):
    groups[stem].add(word)
for stem, forms in groups.items():
    if len(forms) > 1:
        print(f"  {stem} <- {sorted(forms)}")
print("protected short word:", strip_prefix("وصل"))
```

```text
cleaned: ذهب الطلاب إلى المكتبة، وقرأوا الكتاب. وبالكتاب يتعلم الطالب، وللكتاب قيمة، وفي مكتبه كتب. كتب عن الإسلام كثيرون، وقرأ الطالب عن الاسلام.
words: 22  unique: 19
unique after normalising: 18
unique after stripping prefixes: 17
  مكتبه <- ['المكتبة', 'مكتبه']
  اسلام <- ['الإسلام', 'الاسلام']
protected short word: وصل
```

التنظيف حذف التشكيل والتطويل. وتوحيد الألف مع حذف «ال» جمع «الإسلام» و«الاسلام» في كلمة واحدة، وهذا صحيح. لكن توحيد التاء جمع أيضًا «المكتبة» و«مكتبه» (مكتبُه)، وهما كلمتان مختلفتان. ولاحظ أن «وبالكتاب» لم تلتحق بـ«الكتاب»، لأن قاعدتنا تحذف سابقة واحدة فقط. والآن على ويكيبيديا العربية الحقيقية: ثلاثة ملايين حرف، مقارنة بثلاثة ملايين حرف من ويكيبيديا الإنجليزية المبسطة:

> تحتاج هذه الكتلة إلى ملفات ويكيبيديا. نزّلها أولًا كما في درس [اجمع بياناتك](../16-train-from-scratch/02-collect-a-corpus.md).

<!-- skip: needs the Wikipedia files on the author's machine -->
```python
import re
from collections import Counter
from pathlib import Path
from labs.llm.corpus import clean, read_parquet

folder = Path("datasets/wikipedia")
arabic = " ".join(clean(t) for _, t in read_parquet(folder / "20231101.ar-train-00004-of-00007.parquet", 3_000_000))
english = " ".join(clean(t) for _, t in read_parquet(folder / "20231101.simple-train-00000-of-00001.parquet", 3_000_000))
words = lambda s: re.findall(r"[^\W\d_]+", s)
ar, en = words(arabic), words(english.lower())
print(f"Arabic:  {len(ar):,} words, {len(set(ar)):,} unique")
print(f"English: {len(en):,} words, {len(set(en)):,} unique")
print(f"Arabic unique after normalising: {len(set(map(normalise, ar))):,}")
print(f"Arabic unique after stripping prefixes: {len(set(strip_prefix(normalise(w)) for w in ar)):,}")
once = lambda ws: sum(1 for c in Counter(ws).values() if c == 1) / len(set(ws))
print(f"share of unique words seen only once: Arabic {once(ar):.0%}, English {once(en):.0%}")
```

```text
Arabic:  327,159 words, 55,377 unique
English: 414,325 words, 22,653 unique
Arabic unique after normalising: 54,049
Arabic unique after stripping prefixes: 36,405
share of unique words seen only once: Arabic 56%, English 45%
```

بعدد حروف متساوٍ، العربية أقل كلمات لكنها أكثر من ضعفي الكلمات المختلفة. وأكثر من نصف كلماتها المختلفة ظهرت مرة واحدة فقط، فالنموذج لا يرى أغلبها إلا نادرًا. توحيد الحروف وفّر قليلًا، لأن `clean` حذف التشكيل مسبقًا. أما حذف السوابق فخفض المفردات نحو الثلث. هذه المشكلة نفسها هي ما يحله الـtokenizer بتقسيم الكلمات إلى قطع.

## أخطاء شائعة

- **حذف السوابق بلا حد أدنى للطول.** «وصل» تصير «صل».
- **توحيد التاء المربوطة دائمًا.** يدمج كلمات مختلفة؛ قرر حسب المهمة.
- **حذف التشكيل في نص يعتمد عليه**، مثل القرآن الكريم أو الشعر أو تعليم القراءة.
- **تقييم النموذج بنص موحد وتشغيله بنص غير موحد.** وحّد بالطريقة نفسها في الحالتين.
- **نسيان اللهجات.** نص وسائل التواصل يختلف كثيرًا عن الفصحى في ويكيبيديا.

## تمارين

**1.** طبّق `strip_prefix` على «فالمدرسة» و«بيت».

<details>
<summary>الحل</summary>

«فالمدرسة» تصير «مدرسة»، و«بيت» تبقى كما هي لأن حذف «ب» يترك حرفين.

</details>

**2.** لماذا توحيد الألف آمن غالبًا والتاء المربوطة أقل أمانًا؟

<details>
<summary>الحل</summary>

لأن إهمال الهمزة خطأ إملائي شائع لا يغير الكلمة غالبًا، أما التاء والهاء فتفرقان بين كلمات حقيقية مثل مكتبة ومكتبه.

</details>

**3.** 56% من الكلمات المختلفة ظهرت مرة واحدة. ماذا يعني ذلك لنموذج يعامل الكلمة كوحدة؟

<details>
<summary>الحل</summary>

أن أغلب مفرداته يرى لكل منها مثالًا واحدًا لا يكفي للتعلم، ويقابل في الاستخدام كلمات لم يرها أبدًا.

</details>

## الخلاصة

- العربية غنية الصرف: جذر ووزن ولواصق في كلمة مكتوبة واحدة.
- وحّد التطويل والتشكيل والألف قبل المعالجة، وقرر الباقي حسب المهمة.
- قسنا: ضعفا الكلمات المختلفة مقارنة بالإنجليزية، و56% منها مرة واحدة.
- القواعد اليدوية تساعد وتخطئ، والـtokenizer يتعلم التقسيم من البيانات.

## المراجع

1. Habash (2010)، [Introduction to Arabic Natural Language Processing](https://doi.org/10.2200/S00277ED1V01Y201008HLT010)
2. Obeid et al. (2020)، [CAMeL Tools: An Open Source Python Toolkit for Arabic Natural Language Processing](https://aclanthology.org/2020.lrec-1.868/)
3. Antoun, Baly & Hajj (2020)، [AraBERT: Transformer-based Model for Arabic Language Understanding](https://arxiv.org/abs/2003.00104)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/02-arabic-nlp.md) · [السابق: النص كبيانات](../09-nlp/01-text-as-data.md) · [التالي: Tokens: كيف يقرأ النموذج النص؟](../09-nlp/03-tokenization.md)
<!-- /nav -->
