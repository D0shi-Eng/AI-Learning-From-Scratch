<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/05-embeddings.md) · [السابق: ابنِ BPE من الصفر](../09-nlp/04-bpe-from-scratch.md) · [التالي: نماذج N-gram](../09-nlp/06-ngram-models.md)
<!-- /nav -->

# Embeddings: المعنى كموقع

## ماذا ستتعلم

- التضمين: كل كلمة نقطة في فضاء، والكلمات المتشابهة متجاورة.
- «تعرف الكلمة من رفقتها»: بناء تضمينات من التواجد المشترك.
- ماذا تعلمت طبقة التضمين في نموذجنا المدرب.

## المشكلة

في التمثيل الأحادي، كل كلمتين على البعد نفسه. «القاهرة» بعيدة عن «بغداد» بعدها عن «برتقال». النموذج لا يستطيع أن يعمم: ما تعلمه عن «القطة» لا يفيده في «الهرة». نريد تمثيلًا تكون فيه الكلمات المتقاربة في المعنى متقاربة في الأرقام، فيعمم النموذج من كلمة إلى جاراتها.

## مثال من الحياة

خريطة مدينة: المطاعم متجمعة في شارع، والمدارس في حي، والمستشفيات قرب بعضها. لا أحد قرر ذلك بقانون، بل تجمعت الأشياء المتشابهة لأنها تخدم الحاجات نفسها. التضمين خريطة للكلمات، والكلمات التي تظهر في المواقف نفسها تتجاور.

## الفكرة بالرسم

```mermaid
flowchart TB
    C["نص كثير"] --> M["من يجاور من؟ جدول التواجد"]
    M --> R["ضغط إلى أبعاد قليلة"]
    R --> E["متجه لكل كلمة"]
    E --> S["قطة ≈ كلب، أرز ≈ خبز"]
```

## الشرح

**الفرضية التوزيعية.** الكلمات التي تظهر في سياقات متشابهة لها معانٍ متشابهة. «القطة تأكل السمك» و«الكلب يأكل اللحم»: القطة والكلب يظهران قبل «تأكل»، والسمك واللحم بعدها. لو جمعنا لكل كلمة الكلمات التي تجاورها، لصار هذا الجمع وصفًا لمعناها.

**من العد إلى المتجه.** نبني جدولًا: صف لكل كلمة، وعمود لكل كلمة سياق، والخانة عدد مرات تجاورهما في نافذة صغيرة. الأعداد الخام تهيمن عليها الكلمات الشائعة، فنحولها إلى PPMI: كم يزيد تجاورهما عما نتوقعه بالصدفة. ثم نضغط الجدول بتحليل القيم المنفردة (SVD) إلى أبعاد قليلة. كل صف مضغوط هو تضمين الكلمة.

**التعلم بدل العد.** Word2Vec (2013) يتعلم التضمينات مباشرة: شبكة صغيرة تتنبأ بالكلمات المجاورة من الكلمة. والنماذج اللغوية الحديثة تبدأ بطبقة تضمين: جدول بصف لكل رمز، يتعلمه النموذج مع بقية الأوزان أثناء التنبؤ بالرمز التالي. النتيجة متشابهة: الكلمات المتقاربة في الاستخدام تتجاور.

## احسبها بيدك

PPMI لكلمتين: في 1000 زوج متجاور، «قطة» في 50 منها، و«تأكل» في 40، وظهرتا معًا 10 مرات. بالصدفة نتوقع $1000 \times (50/1000) \times (40/1000) = 2$ مرة. النسبة $10/2 = 5$، و$\log 5 = 1.61$، فـPPMI يساوي 1.61. ولو ظهرتا معًا مرة واحدة فقط، $\log(1/2)$ سالب، فـPPMI يساوي صفرًا: لا نحتفظ إلا بالارتباط الموجب.

## جرّبها بالكود

```python
import numpy as np

rng = np.random.default_rng(0)
groups = {"animal": ["cat", "dog", "horse", "camel"], "food": ["bread", "rice", "dates", "fish"],
          "city": ["riyadh", "cairo", "paris", "tokyo"], "eat": ["eats", "likes"], "live": ["lives", "works"]}
sentences = []
for _ in range(3000):
    animal = rng.choice(groups["animal"])
    if rng.random() < 0.5:
        sentences.append(f"the {animal} {rng.choice(groups['eat'])} {rng.choice(groups['food'])}")
    else:
        sentences.append(f"the {animal} {rng.choice(groups['live'])} in {rng.choice(groups['city'])}")
print("example sentences:", sentences[:2])

words = sorted({w for s in sentences for w in s.split()})
index = {w: i for i, w in enumerate(words)}
counts = np.zeros((len(words), len(words)))
for s in sentences:
    tokens = s.split()
    for i, w in enumerate(tokens):
        for j in range(max(0, i - 2), min(len(tokens), i + 3)):      # نافذة من كلمتين على كل جانب
            if j != i:
                counts[index[w], index[tokens[j]]] += 1

total = counts.sum()
expected = counts.sum(1, keepdims=True) * counts.sum(0, keepdims=True) / total
with np.errstate(divide="ignore"):
    ppmi = np.maximum(np.log(counts / expected), 0)
U, S, _ = np.linalg.svd(ppmi)
embedding = U[:, :4] * S[:4]
embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)
print(f"{len(words)} words, table {counts.shape}, embeddings {embedding.shape}")
for word in ("cat", "rice", "paris", "eats"):
    similarity = embedding @ embedding[index[word]]
    print(f"{word:6} nearest: {[words[i] for i in np.argsort(-similarity)[1:4]]}")
```

```text
example sentences: ['the camel likes rice', 'the cat eats fish']
18 words, table (18, 18), embeddings (18, 4)
cat    nearest: ['dog', 'camel', 'horse']
rice   nearest: ['dates', 'fish', 'bread']
paris  nearest: ['tokyo', 'cairo', 'riyadh']
eats   nearest: ['likes', 'horse', 'camel']
```

لم نخبر الخوارزمية بأي مجموعة. من التجاور وحده، صارت أقرب جارات «cat» حيوانات، و«rice» أطعمة، و«paris» مدنًا. الفعل «eats» جاره «likes» لأنهما يظهران في الموضع نفسه، ثم حيوانات لأنها تسبقه دائمًا. والآن طبقة التضمين في نموذج العشرة ملايين الذي دربناه في الوحدة 16، دون أي تعديل:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model on the author's machine -->
```python
from pathlib import Path
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
model, _ = load("runs/10m/best.pt", "cpu")
table = model.tokens.weight.detach()
table = table / table.norm(dim=1, keepdim=True)
print("embedding table:", tuple(table.shape))
for word in (" king", " London", " red", " القاهرة"):
    (token,) = tokenizer.encode(word)
    nearest = (table @ table[token]).topk(6).indices[1:].tolist()
    print(f"{word!r:12} -> {[tokenizer.decode([t]) for t in nearest]}")
```

```text
embedding table: (8192, 320)
' king'      -> [' King', ' queen', ' mole', ' rul', ' monarchy']
' London'    -> [' Berlin', ' England', ' Moscow', 'ondon', 'enmark']
' red'       -> [' blue', ' white', ' green', ' Red', ' black']
' القاهرة'   -> [' بغداد', ' ستوكهولم', ' باريس', ' المغرب', ' الرباط']
```

النموذج لم يُطلب منه أبدًا أن يجمع العواصم أو الألوان. تعلم هذه الخريطة جانبيًا لأنها تساعده على التنبؤ بالرمز التالي. «القاهرة» جاورت بغداد وباريس والرباط، و«red» جاورت بقية الألوان. وبعض الجيران قطع كلمات مثل «ondon» لأن الـtokenizer يقسم الكلمة أحيانًا دون مسافة.

## أخطاء شائعة

- **مقارنة التضمينات بالمسافة الإقليدية دون تطبيع.** الكلمات الشائعة لها متجهات أطول.
- **ظن أن التضمين يفهم المعنى.** يعكس الاستخدام، بما فيه تحيزات النص.
- **مقارنة تضمينات نموذجين مختلفين مباشرة.** كل نموذج له محاوره الخاصة.
- **نسيان أن الكلمة قد تُقسم إلى عدة رموز.** تضمين الكلمة حينها ليس صفًا واحدًا.
- **تضمين واحد لكل كلمة متعددة المعاني.** «عين» الماء و«عين» الإنسان صف واحد في طبقة التضمين؛ المحولات تفرقهما بالسياق.

## تمارين

**1.** احسب PPMI إذا كانت الكلمتان في 100 و200 زوج من 10000، وظهرتا معًا 4 مرات.

<details>
<summary>الحل</summary>

المتوقع $10000 \times 0.01 \times 0.02 = 2$، والنسبة 2، فـPPMI يساوي $\log 2 = 0.69$.

</details>

**2.** كم معاملًا في طبقة تضمين لمفردات 8192 وعرض 320؟

<details>
<summary>الحل</summary>

$8192 \times 320 = 2{,}621{,}440$، أي أكثر من ربع نموذج العشرة ملايين.

</details>

**3.** لماذا جاور «eats» الحيوانات في تجربتنا؟

<details>
<summary>الحل</summary>

لأن النافذة كلمتان، و«eats» تأتي دائمًا بعد حيوان، فتشترك معه في كلمات السياق نفسها.

</details>

## الخلاصة

- التضمين متجه لكل كلمة، والمتقاربون في الاستخدام متجاورون.
- من العد: تواجد ثم PPMI ثم SVD.
- النماذج اللغوية تتعلم طبقة التضمين أثناء التنبؤ.
- نموذجنا جمع العواصم والألوان دون أن يُطلب منه.

## المراجع

1. Firth (1957)، [A synopsis of linguistic theory, 1930–1955](https://cs.brown.edu/courses/csci2952d/readings/lecture1-firth.pdf)
2. Mikolov et al. (2013)، [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
3. Pennington, Socher & Manning (2014)، [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/05-embeddings.md) · [السابق: ابنِ BPE من الصفر](../09-nlp/04-bpe-from-scratch.md) · [التالي: نماذج N-gram](../09-nlp/06-ngram-models.md)
<!-- /nav -->
