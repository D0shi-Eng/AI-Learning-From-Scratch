<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/01-text-as-data.md) · [السابق: Vision Transformer](../08-computer-vision/08-vision-transformers.md) · [التالي: خصوصية اللغة العربية](../09-nlp/02-arabic-nlp.md)
<!-- /nav -->

# النص كبيانات

## ماذا ستتعلم

- كيف نحوّل النص إلى أرقام: المفردات، والتمثيل الأحادي، وحقيبة الكلمات.
- وزن TF-IDF، ولماذا الكلمات النادرة أهم.
- البحث عن المستندات بتشابه جيب التمام.

## المشكلة

النموذج يضرب أرقامًا في أوزان، والنص حروف. قبل أي ذكاء اصطناعي لغوي، يجب أن نقرر كيف تصير «القطة تأكل السمك» أرقامًا. الطرق الأولى بسيطة جدًا، ومع ذلك ما زالت تعمل في محركات البحث والتصنيف السريع، وفهمها يشرح لماذا احتجنا لاحقًا إلى التضمينات والمحولات.

## مثال من الحياة

أمينة مكتبة تفهرس الكتب: لكل كتاب بطاقة فيها الكلمات المهمة وعدد مرات ظهورها. حين تسأل عن «تدريب الشبكات العصبية»، تبحث عن البطاقات التي تتكرر فيها هذه الكلمات، وتتجاهل كلمات مثل «في» و«من» لأنها في كل كتاب.

## الفكرة بالرسم

```mermaid
flowchart LR
    T["«القطة تأكل السمك»"] --> V["المفردات: لكل كلمة رقم"]
    V --> B["حقيبة الكلمات: عدد كل كلمة"]
    B --> W["TF-IDF: وزن أكبر للنادر"]
    W --> S["جيب التمام: تشابه المستندات"]
```

## الشرح

**المفردات.** نجمع كل الكلمات المختلفة في البيانات ونعطي كل كلمة رقمًا. التمثيل الأحادي (one-hot) للكلمة متجه طوله حجم المفردات، كله أصفار عدا واحد في موضعها. المشكلة: كل كلمتين متعامدتان، فـ«قطة» بعيدة عن «هرة» بعدها عن «طائرة».

**حقيبة الكلمات.** نمثل المستند بعدد مرات ظهور كل كلمة فيه، ونتجاهل الترتيب. «الكلب عض الرجل» و«الرجل عض الكلب» لهما التمثيل نفسه. التمثيل يفقد المعنى المرتبط بالترتيب، لكنه يكفي لمعرفة موضوع المستند.

**TF-IDF.** الكلمات الشائعة مثل «في» تظهر في كل مكان فلا تميز شيئًا. نضرب تكرار الكلمة في المستند (TF) في ندرتها عبر المستندات (IDF): $\text{idf}(w) = \log(N / \text{df}(w))$، حيث $N$ عدد المستندات و$\text{df}$ عدد المستندات التي فيها الكلمة. الكلمة الموجودة في كل المستندات وزنها صفر.

**التشابه.** نقيس تشابه مستندين بجيب تمام الزاوية بين متجهيهما: حاصل الضرب النقطي مقسومًا على حاصل ضرب الطولين. يساوي 1 للاتجاه نفسه و0 لعدم وجود أي كلمة مشتركة. الطول لا يؤثر، فالمستند الطويل لا يتفوق لمجرد طوله.

## احسبها بيدك

ثلاثة مستندات. كلمة «الشبكة» في مستند واحد: $\text{idf} = \log(3/1) = 1.10$. كلمة «في» في الثلاثة: $\log(3/3) = 0$. لو ظهرت «الشبكة» مرتين في المستند الأول، فوزنها فيه $2 \times 1.10 = 2.20$، ووزن «في» صفر مهما تكررت.

## جرّبها بالكود

```python
import math
from collections import Counter

documents = [
    "the network learns weights from data",
    "the cat sleeps in the sun",
    "we train the network on data in batches",
    "the cat chases the mouse in the garden",
]
tokenised = [d.split() for d in documents]
vocabulary = sorted({w for words in tokenised for w in words})
print("vocabulary size:", len(vocabulary))
one_hot = [int(w == "cat") for w in vocabulary]
print("one-hot of 'cat' has", sum(one_hot), "one and", len(one_hot) - 1, "zeros")

N = len(documents)
df = Counter(w for words in tokenised for w in set(words))
idf = {w: math.log(N / df[w]) for w in vocabulary}
print("idf: the =", round(idf["the"], 2), " in =", round(idf["in"], 2), " network =", round(idf["network"], 2), " mouse =", round(idf["mouse"], 2))

def vector(words):
    counts = Counter(words)
    return [counts[w] * idf[w] for w in vocabulary]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0

vectors = [vector(words) for words in tokenised]
query = vector("train a network".split())
ranked = sorted(range(N), key=lambda i: -cosine(query, vectors[i]))
for i in ranked:
    print(f"{cosine(query, vectors[i]):.2f}  {documents[i]}")
print("word order ignored:", Counter("the dog bit the man".split()) == Counter("the man bit the dog".split()))
```

```text
vocabulary size: 17
one-hot of 'cat' has 1 one and 16 zeros
idf: the = 0.0  in = 0.29  network = 0.69  mouse = 1.39
0.52  we train the network on data in batches
0.12  the network learns weights from data
0.00  the cat sleeps in the sun
0.00  the cat chases the mouse in the garden
word order ignored: True
```

كلمتا «the» و«in» وزنهما صفر أو قريب منه لأنهما في كل المستندات تقريبًا. والبحث عن «train a network» وضع المستند الذي فيه الكلمتان معًا أولًا، ثم مستند الشبكة الآخر، والمستندان عن القطط أخيرًا بصفر. لاحظ أن «a» ليست في المفردات فلم تؤثر.

## أخطاء شائعة

- **بناء المفردات من بيانات الاختبار.** الكلمات الجديدة يجب أن تُعامل كمجهولة.
- **نسيان توحيد الحالة في الإنجليزية.** «The» و«the» كلمتان مختلفتان.
- **مقارنة متجهات بالمسافة الإقليدية.** المستند الطويل يبتعد لمجرد طوله.
- **ظن أن حقيبة الكلمات تفهم المعنى.** «ليس جيدًا» و«جيد» يتشاركان كلمة.
- **مفردات بملايين الكلمات.** احذف النادر جدًا أو استخدم وحدات أصغر من الكلمة.

## تمارين

**1.** ألف مستند، والكلمة في عشرة منها. ما idf؟

<details>
<summary>الحل</summary>

$\log(1000/10) = \log 100 = 4.61$.

</details>

**2.** احسب جيب التمام بين $[1, 1, 0]$ و$[1, 0, 1]$.

<details>
<summary>الحل</summary>

الضرب النقطي 1، والطولان $\sqrt{2}$، فالناتج $1/2 = 0.5$.

</details>

**3.** لماذا لا يكفي التمثيل الأحادي لفهم المعنى؟

<details>
<summary>الحل</summary>

لأن كل كلمتين فيه متعامدتان ومتساويتا البعد، فلا يعرف أن «قطة» و«هرة» متقاربتان. هذا ما تحله التضمينات.

</details>

## الخلاصة

- المفردات تعطي كل كلمة رقمًا، والتمثيل الأحادي متجه بواحد.
- حقيبة الكلمات تعد الكلمات وتتجاهل الترتيب.
- TF-IDF يرفع وزن الكلمات النادرة المميزة.
- جيب التمام يقيس التشابه دون تأثر بالطول.

## المراجع

1. Sparck Jones (1972)، [A statistical interpretation of term specificity and its application in retrieval](https://doi.org/10.1108/eb026526)
2. Manning, Raghavan & Schütze (2008)، [Introduction to Information Retrieval](https://doi.org/10.1017/CBO9780511809071)
3. Jurafsky & Martin، [Speech and Language Processing, 3rd ed. draft](https://web.stanford.edu/~jurafsky/slp3/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/01-text-as-data.md) · [السابق: Vision Transformer](../08-computer-vision/08-vision-transformers.md) · [التالي: خصوصية اللغة العربية](../09-nlp/02-arabic-nlp.md)
<!-- /nav -->
