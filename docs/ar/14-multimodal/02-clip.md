<!-- nav -->
[الفهرس](README.md) · [English](../../en/14-multimodal/02-clip.md) · [السابق: لماذا نجمع الوسائط؟](../14-multimodal/01-why-multimodal.md) · [التالي: نماذج اللغة والرؤية](../14-multimodal/03-vision-language-models.md)
<!-- /nav -->

# CLIP: ربط الصورة بالنص

## ماذا ستتعلم

- كيف يتعلم CLIP أن يضع الصور والنصوص في فضاء واحد.
- الخسارة التباينية: قرّب الأزواج الصحيحة وأبعد الخاطئة.
- تدريب CLIP صغير، والتصنيف بلا تدريب (zero-shot) بأسئلة لم يرها كما هي.

## المشكلة

المصنفات العادية تتعلم قائمة فئات ثابتة: لو دربت نموذجًا على ألف فئة، لا يعرف الفئة الألف وواحدة. وكل فئة جديدة تحتاج أمثلة معلمة جديدة. لكن الإنترنت مليء بصور مع نصوص تصفها: مئات الملايين من الأزواج المجانية. هل يمكن أن نتعلم منها مباشرة، ونسأل النموذج عن أي شيء بالكلمات؟

## مثال من الحياة

لعبة المطابقة: على الطاولة عشر صور وعشر بطاقات وصف، والمطلوب أن تصل كل صورة بوصفها. لا أحد يخبرك «هذه فئة القطط». تتعلم بالمقارنة: هذا الوصف يناسب هذه الصورة أكثر من غيرها. بعد آلاف الجولات، تستطيع أن تقرأ أي وصف جديد وتختار الصورة المناسبة.

## الفكرة بالرسم

```mermaid
flowchart LR
    I["دفعة صور"] --> EI["مشفر الصور"] --> VI["متجهات صور"]
    T["نصوصها"] --> ET["مشفر النص"] --> VT["متجهات نصوص"]
    VI --> S["مصفوفة التشابه N × N: القطر صحيح"]
    VT --> S
```

## الشرح

**مشفران وفضاء واحد.** CLIP فيه شبكتان: مشفر صور (محول رؤية أو ResNet) ومشفر نصوص (محول). كل منهما يخرج متجهًا بالطول نفسه، ونطبعه ليكون طوله واحدًا. الهدف: أن يكون متجه صورة الكلب قريبًا من متجه نص «صورة كلب»، وبعيدًا عن متجه «صورة سيارة». القرب يقاس بحاصل الضرب النقطي، أي جيب تمام الزاوية.

**الخسارة التباينية.** نأخذ دفعة من $N$ زوج صورة-نص، ونحسب مصفوفة التشابه $N \times N$ بين كل صورة وكل نص. القطر هو الأزواج الصحيحة، والباقي خاطئ. ثم نطبق softmax على كل صف (لكل صورة: أي النصوص يخصها؟) وعلى كل عمود (لكل نص: أي الصور تخصه؟)، والخسارة الانتروبيا التقاطعية مع القطر. كل زوج صحيح يُقرّب، وكل زوج خاطئ في الدفعة يُبعد. CLIP الأصلي درب على 400 مليون زوج بدفعات من 32,768.

**التصنيف بلا تدريب.** بعد التدريب، لتصنيف صورة بين فئات لم نحددها مسبقًا، نكتب نصًا لكل فئة («صورة كلب»، «صورة قطة»...)، ونشفرها، ونختار النص الأقرب إلى متجه الصورة. لا تدريب إضافي ولا أمثلة معلمة. CLIP حقق بهذا دقة ResNet-50 المدرب خصيصًا على ImageNet دون أن يرى صورة واحدة من صور تدريبه بفئاتها.

**الاستعمالات.** البحث عن الصور بالكلمات، وتوجيه نماذج توليد الصور (الوحدة 12)، ومشفر الصور في نماذج الرؤية واللغة (الدرس التالي). وعيوبه معروفة: ضعيف في العد والمواضع النسبية («القطة يسار الكلب»)، ويرث تحيزات النصوص التي دُرب عليها.

## احسبها بيدك

دفعة من صورتين ونصين. التشابهات بعد الضرب في مقياس الحرارة 10: الصورة 1 مع النص 1: $10 \times 0.9 = 9$، ومع النص 2: $10 \times 0.1 = 1$. softmax على الصف: $e^9 / (e^9 + e^1) = 0.9997$، فالخسارة $-\log 0.9997 = 0.0003$. لو كان التشابهان 0.5 و0.4: $e^5 / (e^5 + e^4) = 0.73$، والخسارة $0.31$، فالتدرج يدفع لزيادة الفرق.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

NAMES = "zero one two three four five six seven eight nine".split()
VOCAB = NAMES + ["odd", "even", "large", "small"]
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split((X / 16).astype(np.float32), y, test_size=0.3, random_state=0)

def caption(digit, rng):
    words = [NAMES[digit], "odd" if digit % 2 else "even", "large" if digit >= 5 else "small"]
    rng.shuffle(words)                                         # «سبعة فردي كبير» بترتيب عشوائي
    return words

def encode_words(words):
    vector = torch.zeros(len(VOCAB))
    for w in words:
        vector[VOCAB.index(w)] = 1
    return vector

torch.manual_seed(0)
image_encoder = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32))
text_encoder = nn.Sequential(nn.Linear(len(VOCAB), 64), nn.ReLU(), nn.Linear(64, 32))
for p in [*image_encoder.parameters(), *text_encoder.parameters()]:
    nn.init.normal_(p, 0, 0.1) if p.dim() > 1 else nn.init.zeros_(p)
optimizer = torch.optim.Adam([*image_encoder.parameters(), *text_encoder.parameters()], 3e-3)
embed_images = lambda x: nn.functional.normalize(image_encoder(x), dim=1)
embed_texts = lambda t: nn.functional.normalize(text_encoder(t), dim=1)
rng, images = np.random.default_rng(0), torch.tensor(X_train)
for step in range(1500):
    batch = rng.choice(len(X_train), 128, replace=False)
    texts = torch.stack([encode_words(caption(y_train[j], rng)) for j in batch])
    logits = 10 * embed_images(images[batch]) @ embed_texts(texts).T          # مصفوفة تشابه 128 × 128
    same = torch.tensor(y_train[batch][:, None] == y_train[batch][None]).float()
    target = same / same.sum(1, keepdim=True)                  # أي نص لرقم مماثل صحيح أيضًا
    loss = -((target * logits.log_softmax(1)).sum(1).mean() + (target * logits.log_softmax(0)).sum(0).mean()) / 2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    test_vectors = embed_images(torch.tensor(X_test))
    prompts = embed_texts(torch.stack([encode_words([name]) for name in NAMES]))   # الاسم وحده: لم يُرَ هكذا في التدريب
    zero_shot = ((test_vectors @ prompts.T).argmax(1).numpy() == y_test).mean()
    print(f"zero-shot classification with the bare digit name, accuracy over 90%: {zero_shot > 0.9}")
    checks = {"odd": lambda d: d % 2 == 1, "even": lambda d: d % 2 == 0, "large": lambda d: d >= 5, "small": lambda d: d < 5}
    for query in (["odd"], ["large"], ["odd", "large"], ["even", "small"]):
        score = (test_vectors @ embed_texts(encode_words(query)[None]).T)[:, 0]
        top = y_test[score.argsort(descending=True)[:50].numpy()]
        precision = np.mean([all(checks[w](d) for w in query) for d in top])
        print(f"search {' + '.join(query):12}: share of the top 50 images that match, 90% or more: {precision >= 0.9}")
```

```text
zero-shot classification with the bare digit name, accuracy over 90%: True
search odd         : share of the top 50 images that match, 90% or more: True
search large       : share of the top 50 images that match, 90% or more: True
search odd + large : share of the top 50 images that match, 90% or more: True
search even + small: share of the top 50 images that match, 90% or more: False
```

النموذج تدرب على تعليقات من ثلاث كلمات دائمًا. ومع ذلك، حين سألناه بكلمة واحدة، اسم الرقم وحده، صنف صور الاختبار بدقة تتجاوز 90% دون أي مصنف. وحين بحثنا عن «فردي» أو «كبير» أو «فردي كبير»، جاءت 90% على الأقل من أعلى 50 صورة مطابقة للطلب. لم نعلمه أبدًا فئة «فردي كبير»؛ تعلم معنى كل كلمة من مقارنة الأزواج، فاستطاع أن يجمعها. لكن «زوجي صغير» فشل: على جهازنا جاءت صور الرقم 2 مختلطة بكثير من صور 8، وهو زوجي لكنه كبير. الجمع بين كلمتين ليس مضمونًا، فالنموذج قد يتبع كلمة ويهمل الأخرى. هذا ضعف معروف في CLIP الحقيقي أيضًا، ولهذا نقيس كل نوع من الأسئلة ولا نفترض.

## أخطاء شائعة

- **دفعات صغيرة جدًا.** الأزواج الخاطئة في الدفعة هي ما يعلم النموذج، والقليل منها لا يكفي.
- **نسيان تطبيع المتجهات.** يصير الطول جزءًا من التشابه، فيضطرب التدريب.
- **صياغة سيئة للفئات في التصنيف بلا تدريب.** «صورة لـ...» تعمل أفضل من الاسم وحده في CLIP الحقيقي، لأنها تشبه نصوص التدريب.
- **الثقة بـCLIP في العد والمواضع.** نقاط ضعف معروفة.
- **اعتبار تشابه CLIP «فهمًا».** هو ارتباط إحصائي تعلمه من أزواج الإنترنت.

## تمارين

**1.** دفعة من 4 أزواج. كم زوجًا خاطئًا في مصفوفة التشابه؟

<details>
<summary>الحل</summary>

$16 - 4 = 12$.

</details>

**2.** كيف تستعمل CLIP لتصنيف صورة بين «تفاحة» و«برتقالة» دون تدريب؟

<details>
<summary>الحل</summary>

تشفر النصين «صورة تفاحة» و«صورة برتقالة» والصورة، وتختار النص ذا التشابه الأكبر مع الصورة.

</details>

**3.** لماذا عدلنا الهدف ليعتبر نصوص الرقم نفسه صحيحة؟

<details>
<summary>الحل</summary>

لأن الدفعة فيها صور كثيرة للرقم نفسه، واعتبار نصوصها «خاطئة» يدفع النموذج لإبعاد ما يجب تقريبه.

</details>

## الخلاصة

- CLIP يضع الصور والنصوص في فضاء واحد بمشفرين.
- الخسارة التباينية تقرب الأزواج الصحيحة وتبعد الخاطئة في كل دفعة.
- التصنيف بلا تدريب: اختر النص الأقرب إلى الصورة.
- قسنا: تصنيف باسم الرقم وحده فوق 90%، وبحث «فردي كبير» نجح، و«زوجي صغير» فشل: الجمع غير مضمون.

## المراجع

1. Radford et al. (2021)، [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
2. Oord, Li & Vinyals (2018)، [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)
3. Zhai et al. (2023)، [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/14-multimodal/02-clip.md) · [السابق: لماذا نجمع الوسائط؟](../14-multimodal/01-why-multimodal.md) · [التالي: نماذج اللغة والرؤية](../14-multimodal/03-vision-language-models.md)
<!-- /nav -->
