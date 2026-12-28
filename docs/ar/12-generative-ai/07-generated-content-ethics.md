<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/07-generated-content-ethics.md) · [السابق: توليد الفيديو](../12-generative-ai/06-video-generation.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# المحتوى المولّد وكشفه

## ماذا ستتعلم

- مخاطر المحتوى المولد: التزييف، والتضليل، وحقوق النشر، والتحيز.
- لماذا لا تنجح كاشفات «هل هذا مولد؟» بشكل موثوق.
- العلامة المائية الإحصائية في النصوص: كيف تعمل، وقياس كشفها.

## المشكلة

صار بإمكان أي شخص أن يولد صورة واقعية لحدث لم يقع، أو صوتًا يقلد شخصًا حقيقيًا، أو آلاف المقالات المزيفة في ساعة. والسؤال العملي: كيف نعرف أن محتوى ما مولد؟ وما مسؤولية من يبني هذه النماذج ومن يستعملها؟ الأدوات التقنية تساعد، لكنها ليست حلًا كاملًا.

## مثال من الحياة

النقود الورقية: لا يُعتمد على أن الناس يميزون المزيف بالعين. البنك يضع علامات خفية عند الطباعة: خيط أمان، وعلامة مائية، وحبر متغير. الفحص يبحث عن هذه العلامات، لا عن «مظهر الورقة المزيفة». العلامة المائية في المحتوى المولد تطبق الفكرة نفسها: يضعها المولد، ويبحث عنها الفاحص.

## الفكرة بالرسم

```mermaid
flowchart LR
    P["الرمز السابق"] --> H["تجزئة: تقسم المفردات إلى «أخضر» و«أحمر»"]
    H --> B["المولد يرفع درجات الأخضر قليلًا"]
    B --> T["نص يبدو عاديًا"]
    T --> D["الفاحص يعد الرموز الخضراء: z-score"]
```

## الشرح

**المخاطر.** التزييف العميق لأشخاص حقيقيين بلا إذنهم، والتضليل السياسي والإعلامي، والاحتيال الصوتي، وانتهاك حقوق الفنانين والكتاب الذين دُربت النماذج على أعمالهم، وتكرار التحيزات الموجودة في البيانات: نموذج يرسم «طبيبًا» رجلًا دائمًا. بعض هذه قانونية، وبعضها أخلاقي، والقوانين تتغير بسرعة في دول كثيرة.

**الكاشفات العامة.** مصنفات تحاول معرفة «هل كتب هذا نموذج؟» من النص وحده. مشكلتها أن النماذج تتحسن باستمرار، وأن تعديلًا بسيطًا يخدعها، والأخطر أنها تتهم كتابات بشرية حقيقية، خصوصًا من غير الناطقين باللغة الأصليين. لا تُستعمل وحدها لاتهام أحد.

**العلامة المائية.** طريقة أقوى، لكنها تحتاج تعاون صانع النموذج. عند توليد كل رمز، نستعمل الرمز السابق لنقسم المفردات عشوائيًا إلى نصفين: «أخضر» و«أحمر»، ونضيف مقدارًا صغيرًا $\delta$ لدرجات الأخضر. النص يبقى طبيعيًا، لكن نسبة الرموز الخضراء فيه أكثر من النصف. الفاحص يعرف طريقة التقسيم، فيعد الأخضر ويحسب z-score: كم انحرافًا معياريًا تبعد النسبة عن النصف المتوقع في نص بشري.

**الأصل والمصدر.** للصور والفيديو، توجد معايير مثل C2PA تضيف إلى الملف سجلًا موقعًا رقميًا بمصدره وتعديلاته. ومنصات كثيرة تطلب الإفصاح عن المحتوى المولد. والقاعدة لك كمطور: لا تولد محتوى ينتحل شخصًا حقيقيًا، وأفصح عن المحتوى المولد، واحترم رخص البيانات.

## احسبها بيدك

نص من 200 رمز، والأخضر نصف المفردات. في نص بشري نتوقع 100 رمز أخضر، بانحراف معياري $\sqrt{200 \times 0.5 \times 0.5} = 7.07$. وجدنا 140 رمزًا أخضر: $z = (140 - 100) / 7.07 = 5.7$. احتمال أن يحدث هذا بالصدفة في نص بشري أقل من واحد في مئة مليون. ولو وجدنا 105: $z = 0.7$، لا دليل.

## جرّبها بالكود

```python
import numpy as np

VOCAB, LENGTH, DELTA = 1000, 200, 2.0

def green(previous):
    return np.random.default_rng(previous).permutation(VOCAB) < VOCAB // 2   # تقسيم يعتمد على الرمز السابق فقط

def write(rng, watermark):
    logits = rng.normal(0, 1, VOCAB)                       # تفضيلات «النموذج» الثابتة لهذا النص
    tokens = [int(rng.integers(VOCAB))]
    for _ in range(LENGTH - 1):
        scores = logits + rng.normal(0, 1, VOCAB)
        if watermark:
            scores = scores + DELTA * green(tokens[-1])
        p = np.exp(scores - scores.max())
        tokens.append(int(rng.choice(VOCAB, p=p / p.sum())))
    return tokens

def z_score(tokens):
    hits = sum(green(a)[b] for a, b in zip(tokens, tokens[1:]))
    n = len(tokens) - 1
    return (hits - n / 2) / np.sqrt(n / 4)

rng = np.random.default_rng(0)
human = [z_score(write(rng, False)) for _ in range(200)]
marked = [z_score(write(rng, True)) for _ in range(200)]
threshold = 4.0
print(f"z-score: plain texts mean {np.mean(human):.1f}, watermarked texts mean {np.mean(marked):.1f}")
print(f"threshold z > {threshold}: plain texts wrongly flagged {np.mean(np.array(human) > threshold):.0%}, watermarked texts caught {np.mean(np.array(marked) > threshold):.0%}")

edited = write(np.random.default_rng(7), True)
for share in (0.0, 0.25, 0.5):
    copy = list(edited)
    swap = np.random.default_rng(1).random(LENGTH) < share
    copy = [int(np.random.default_rng(i).integers(VOCAB)) if s else t for i, (t, s) in enumerate(zip(copy, swap))]
    print(f"after replacing {share:.0%} of the tokens: z = {z_score(copy):.1f}")
```

```text
z-score: plain texts mean -0.1, watermarked texts mean 10.7
threshold z > 4.0: plain texts wrongly flagged 0%, watermarked texts caught 100%
after replacing 0% of the tokens: z = 10.1
after replacing 25% of the tokens: z = 6.7
after replacing 50% of the tokens: z = 3.3
```

النصوص العادية تعطي z-score حول الصفر، والنصوص الموسومة حول عشرة. بعتبة 4، لم يُتهم أي نص عادي من مئتين، وكُشفت كل النصوص الموسومة. لكن العلامة ليست حصينة: استبدال ربع الرموز يخفض z بوضوح، واستبدال نصفها ينزله تحت عتبة الكشف، لأن كل رمز مستبدل يكسر زوجين. إعادة الصياغة بنموذج آخر تمحو العلامة غالبًا. لذلك العلامة المائية أداة واحدة من عدة أدوات، لا ضمان.

## أخطاء شائعة

- **اتهام شخص بناءً على كاشف عام.** نسبة الخطأ عالية، وتظلم غير الناطقين الأصليين.
- **ظن أن العلامة المائية لا تُمحى.** إعادة الصياغة تزيلها.
- **توليد صور أو أصوات لأشخاص حقيقيين دون إذنهم.** ضرر حقيقي وقد يكون جريمة.
- **تجاهل رخص بيانات التدريب.** حقوق المؤلفين قضية قانونية قائمة.
- **نشر محتوى مولد دون إفصاح.** يضلل الجمهور ويخالف سياسات منصات كثيرة.

## تمارين

**1.** نص من 100 رمز فيه 65 رمزًا أخضر. ما z-score؟

<details>
<summary>الحل</summary>

المتوقع 50 والانحراف $\sqrt{25} = 5$: $z = 15 / 5 = 3$.

</details>

**2.** لماذا تحتاج العلامة المائية نصًا طويلًا نسبيًا؟

<details>
<summary>الحل</summary>

لأن z يكبر مع جذر الطول: في نص قصير جدًا لا يكفي الفرق في عدد الأخضر لتجاوز الصدفة.

</details>

**3.** ما الفرق بين العلامة المائية ومعيار C2PA؟

<details>
<summary>الحل</summary>

العلامة مخفية في المحتوى نفسه إحصائيًا، وC2PA سجل موقع مرفق بالملف يوثق مصدره وتعديلاته.

</details>

## الخلاصة

- المحتوى المولد يحمل مخاطر تزييف وتضليل وحقوق وتحيز.
- الكاشفات العامة غير موثوقة، ولا تُستعمل وحدها للاتهام.
- العلامة المائية الإحصائية تُكشف بـz-score، وقسنا كشفًا كاملًا بلا اتهام خاطئ.
- التعديل الكثير يضعفها، فهي أداة لا ضمان.

## المراجع

1. Kirchenbauer et al. (2023)، [A Watermark for Large Language Models](https://arxiv.org/abs/2301.10226)
2. Liang et al. (2023)، [GPT detectors are biased against non-native English writers](https://arxiv.org/abs/2304.02819)
3. C2PA، [Coalition for Content Provenance and Authenticity](https://c2pa.org/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/12-generative-ai/07-generated-content-ethics.md) · [السابق: توليد الفيديو](../12-generative-ai/06-video-generation.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
