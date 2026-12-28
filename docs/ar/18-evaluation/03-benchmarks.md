<!-- nav -->
[الفهرس](README.md) · [English](../../en/18-evaluation/03-benchmarks.md) · [السابق: Perplexity](../18-evaluation/02-perplexity.md) · [التالي: ابنِ اختبارك الخاص](../18-evaluation/04-build-your-eval.md)
<!-- /nav -->

# المعايير وكيف تخدعك

## ماذا ستتعلم

- كيف تقيس المقاييس المعيارية نموذجًا بأسئلة اختيار من متعدد دون أن يكتب جوابًا.
- انحياز الطول وتصحيحه بالقسمة على عدد الرموز.
- التلوث: حين تظهر أسئلة الاختبار في بيانات التدريب.

## المشكلة

تقرأ أن نموذجًا حقق 85% في MMLU أو HellaSwag. ماذا يعني الرقم؟ كيف قاسوه؟ النموذج الصغير لا يستطيع أن يكتب «ب» جوابًا لسؤال، فكيف يُقاس؟ والأهم: هل رأى النموذج الأسئلة نفسها أثناء تدريبه على الإنترنت؟ هذا الدرس يبني مقياسًا معياريًا صغيرًا لنموذجينا ويجيب عن الأسئلة الثلاثة.

## مثال من الحياة

امتحان شفهي لطفل لا يكتب بعد: تقرأ عليه أربع نهايات لجملة وتراقب أيها يبدو له طبيعيًا. لا تطلب منه أن يكتب، بل تقيس أي خيار يعرفه أكثر. لكن احذر: الخيار الطويل يبدو غريبًا لمجرد طوله.

## الفكرة بالرسم

```mermaid
flowchart TB
    P["بداية الجملة"] --> A["خيار 1"]
    P --> B["خيار 2"]
    P --> C["خيار 3"]
    P --> D["خيار 4"]
    A & B & C & D --> S["مجموع log p لكل خيار"]
    S --> M["الأعلى هو جواب النموذج"]
```

## الشرح

**الاختيار بالاحتمال.** نضع بداية السؤال، ثم نحسب احتمال كل خيار بعدها: مجموع لوغاريتم احتمال رموزه واحدًا تلو الآخر. الخيار الأعلى احتمالًا هو جواب النموذج. هكذا يُقاس حتى النموذج الذي لا يتبع التعليمات، وهذه طريقة أدوات مثل lm-evaluation-harness في أغلب المقاييس.

**انحياز الطول.** كل رمز إضافي يضيف رقمًا سالبًا إلى المجموع، فالخيارات الطويلة تخسر لمجرد طولها. التصحيح الشائع: نقسم المجموع على عدد الرموز، فنقارن متوسط الاحتمال للرمز. وهناك من يقسم على عدد الأحرف أو البايتات. القسمة ليست دائمًا أفضل، فقد تفضل خيارًا طويلًا غريبًا، لذلك نقيس الطريقتين.

**مقياسنا.** أخذنا 200 جملة عربية و200 إنجليزية من النصف المخصص للاختبار. لكل جملة قطعناها عند كلمة عشوائية، وجعلنا الخيارات الكلمة الحقيقية التالية وثلاث كلمات عشوائية من جمل أخرى باللغة نفسها. الصدفة تعطي 25%. هذا يشبه مقاييس الإكمال مثل LAMBADA وHellaSwag، بشكل أبسط.

**التلوث.** النماذج الكبيرة تُدرب على الإنترنت، والمقاييس المعيارية منشورة على الإنترنت. إذا رأى النموذج السؤال وجوابه، فدرجته تقيس الحفظ. الفحص الشائع: نبحث عن تسلسلات من عدة كلمات متطابقة بين أسئلة الاختبار وبيانات التدريب. فحصنا أول ثماني كلمات من جمل الاختبار في نص التدريب كله، فوجدنا بعضها: ويكيبيديا تكرر عبارات بين مقالاتها حتى بعد إزالة الصفحات المكررة. نسبتها صغيرة فلا تغير الصورة، لكنها تبين أن التلوث يحدث حتى حين تحاول منعه.

## احسبها بيدك

بداية واحدة وخياران. الأول رمز واحد احتماله 0.05: $\ln 0.05 = -3.0$. والثاني ثلاثة رموز احتمالاتها 0.2 و0.5 و0.6: المجموع $-1.61 - 0.69 - 0.51 = -2.81$. بالمجموع يفوز الثاني بفارق صغير. وبالمتوسط: الأول $-3.0$ والثاني $-0.94$، فيفوز الثاني بفارق كبير. الطريقتان اتفقتا هنا، لكن لو كان احتمال الرمز الأول في الخيار الثاني 0.1 لفاز الأول بالمجموع والثاني بالمتوسط.

## جرّبها بالكود

```python
import math

options = {"one rare token": [0.05], "three common tokens": [0.1, 0.5, 0.6]}
for name, probs in options.items():
    total = sum(math.log(p) for p in probs)
    print(f"{name:20} sum={total:.2f} mean={total / len(probs):.2f}")

def ngrams(text, n):
    words = text.split()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}

train_text = "the river flows north through the old city and reaches the sea after two hundred kilometres"
questions = ["the river flows north through the old city", "a new bridge crosses the river near the market"]
train_grams = ngrams(train_text, 5)
for q in questions:
    print(f"contaminated={bool(ngrams(q, 5) & train_grams)}: {q}")
```

```text
one rare token       sum=-3.00 mean=-3.00
three common tokens  sum=-3.51 mean=-1.17
contaminated=True: the river flows north through the old city
contaminated=False: a new bridge crosses the river near the market
```

والآن مقياسنا الحقيقي على نموذجي 1M و10M، بالطريقتين، مع فترة ثقة سنشرحها في الدرس السادس، وفحص التلوث:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained models and a graphics card -->
```python
import random, numpy as np
from pathlib import Path
from labs.llm.evaluate import bootstrap, pick
from labs.llm.finetune import sentences
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
_, test_sentences = sentences(tok, data)
rng, items = random.Random(0), []
for lang in ("ar", "en"):
    pool = [w for s in test_sentences[lang] for w in s.split()]
    for s in rng.sample(test_sentences[lang], 200):
        words = s.split()
        k = rng.randint(5, len(words) - 1)
        options = [words[k]] + rng.sample([w for w in pool if w != words[k]], 3)
        rng.shuffle(options)
        items.append((lang, " ".join(words[:k]), [" " + o for o in options], options.index(words[k])))

for size in ("1m", "10m"):
    model, _ = load(f"runs/{size}/best.pt", "cuda")
    for normalise in (False, True):
        hits = [int(pick(model, tok, p, c, normalise) == a) for _, p, c, a in items]
        by_lang = {l: np.mean([h for h, item in zip(hits, items) if item[0] == l]) for l in ("ar", "en")}
        low, high = bootstrap(hits)
        print(f"{size:3} {'mean' if normalise else 'sum ':4} accuracy={np.mean(hits):.3f} [{low:.3f}, {high:.3f}] ar={by_lang['ar']:.2f} en={by_lang['en']:.2f}")

train_text = tok.decode(np.fromfile(data / "train.bin", dtype=np.uint16).tolist())
for lang in ("ar", "en"):
    sample = random.Random(0).sample(test_sentences[lang], 200)
    found = sum(" ".join(s.split()[:8]) in train_text for s in sample)
    print(f"{lang}: test sentences whose first 8 words appear in training: {found} of 200")
```

```text
1m  sum  accuracy=0.468 [0.417, 0.515] ar=0.43 en=0.51
1m  mean accuracy=0.535 [0.487, 0.585] ar=0.47 en=0.60
10m sum  accuracy=0.615 [0.565, 0.660] ar=0.59 en=0.64
10m mean accuracy=0.662 [0.615, 0.710] ar=0.58 en=0.74
ar: test sentences whose first 8 words appear in training: 5 of 200
en: test sentences whose first 8 words appear in training: 6 of 200
```

الصدفة 25%. نموذج المليون فوقها بوضوح، والعشرة ملايين أعلى منه بفارق أكبر من فترتي الثقة. والقسمة على عدد الرموز رفعت الدقة الكلية في النموذجين، وجاء أغلب الكسب من الإنجليزية، أما عربية نموذج العشرة ملايين فلم تتغير تقريبًا. والتلوث موجود في عدد قليل من الجمل في اللغتين.

## أخطاء شائعة

- **مقارنة أرقام قيست بإعدادات مختلفة.** المجموع والمتوسط وعدد الأمثلة في السؤال تغير الرقم كثيرًا.
- **نسيان المسافة قبل الخيار.** الرمز « كلمة» يختلف عن «كلمة»، والنموذج تعلم الأول.
- **تصديق رقم دون فحص التلوث.**
- **مقياس بلا خط أساس.** 40% تبدو ضعيفة حتى تعرف أن الصدفة 25%.
- **أرقام بلا فترة ثقة.** 200 سؤال تعطي هامشًا بعدة نقاط.

## تمارين

**1.** سؤال بخمسة خيارات. ما دقة الصدفة؟ ودقة نموذج يختار دائمًا الخيار الأقصر إذا كان الصحيح هو الأقصر في 30% من الأسئلة؟

<details>
<summary>الحل</summary>

الصدفة 20%. والنموذج الذي يختار الأقصر يحصل على 30% دون أي فهم، لهذا يجب فحص انحيازات المقياس نفسه.

</details>

**2.** لماذا نقطع الجملة عند الكلمة الخامسة على الأقل؟

<details>
<summary>الحل</summary>

كي يكون هناك سياق كاف يميز الكلمة الصحيحة. بعد كلمة أو كلمتين تصلح كلمات كثيرة.

</details>

**3.** وجدت أن 40% من أسئلة مقياس موجودة حرفيًا في بيانات التدريب. ماذا تفعل؟

<details>
<summary>الحل</summary>

تقيس الدقة على الأسئلة النظيفة وحدها وتنشرها مع الرقم الكامل، أو تبني أسئلة جديدة لم تُنشر.

</details>

## الخلاصة

- المقاييس المعيارية تختار الخيار الأعلى احتمالًا، فلا يحتاج النموذج إلى الكتابة.
- المجموع ينحاز ضد الخيارات الطويلة، والمتوسط يصحح جزئيًا. قِس الاثنين.
- افحص التلوث بتسلسلات كلمات متطابقة مع التدريب.
- نموذجنا: 1M ثم 10M فوق الصدفة بفارق واضح وبفترات ثقة لا تتداخل.

## المراجع

1. Hendrycks et al. (2020)، [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300)
2. Zellers et al. (2019)، [HellaSwag: Can a Machine Really Finish Your Sentence?](https://arxiv.org/abs/1905.07830)
3. Paperno et al. (2016)، [The LAMBADA dataset](https://arxiv.org/abs/1606.06031)
4. EleutherAI، [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
5. Sainz et al. (2023)، [NLP Evaluation in trouble: On the Need to Measure LLM Data Contamination](https://arxiv.org/abs/2310.18018)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/18-evaluation/03-benchmarks.md) · [السابق: Perplexity](../18-evaluation/02-perplexity.md) · [التالي: ابنِ اختبارك الخاص](../18-evaluation/04-build-your-eval.md)
<!-- /nav -->
