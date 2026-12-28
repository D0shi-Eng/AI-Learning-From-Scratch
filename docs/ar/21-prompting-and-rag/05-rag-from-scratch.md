<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/05-rag-from-scratch.md) · [السابق: البحث المتجهي](../21-prompting-and-rag/04-vector-search.md) · [التالي: التقطيع وإعادة الترتيب](../21-prompting-and-rag/06-chunking-and-reranking.md)
<!-- /nav -->

# RAG من الصفر

## ماذا ستتعلم

- لماذا يخطئ النموذج في معلومات لم يرها، وكيف يحل الاسترجاع (RAG) ذلك.
- بناء نظام RAG كامل يجيب عن أسئلة من دروس هذا المرجع نفسه.
- الاستشهاد بالمصدر، وقول «لا أعرف» حين لا يوجد جواب.

## المشكلة

النموذج اللغوي يعرف ما كان في بيانات تدريبه فقط. لا يعرف سياسة شركتك، ولا وثائقك الداخلية، ولا ما تغير بعد تاريخ تدريبه. وإذا سألته، فلن يقول «لا أعرف» غالبًا، بل سيخترع جوابًا مقنعًا (الوحدة 11، الهلوسة). إعادة تدريبه على وثائقك مكلفة، وعليك تكرارها مع كل تغيير. هل من طريقة أرخص تجعله يجيب من وثائقك، ويخبرك من أين أتى بالجواب؟

## مثال من الحياة

امتحان «بكتاب مفتوح»: لا يُطلب منك حفظ الكتاب كله، بل أن تعرف أين تبحث فيه، ثم تكتب الجواب من الصفحة الصحيحة وتذكر رقمها. الطالب الذي يحسن البحث يتفوق على من يحاول التذكر. RAG يحول كل سؤال إلى امتحان بكتاب مفتوح: ابحث أولًا، ثم أجب مما وجدت.

## الفكرة بالرسم

```mermaid
flowchart TB
    D["الوثائق"] --> C["قطع + متجهات (مرة واحدة)"]
    Q["السؤال"] --> R["استرجاع أقرب القطع"]
    C --> R
    R --> P["طلب: السؤال + القطع + «أجب منها فقط»"]
    P --> M["النموذج: جواب مع المصدر"]
```

## الشرح

**الفكرة.** RAG اختصار «التوليد المعزز بالاسترجاع». قبل أن يجيب النموذج، نبحث في وثائقنا عن أقرب القطع إلى السؤال، ونضعها في الطلب مع تعليمة: «أجب من النص التالي فقط، واذكر المصدر، وإن لم تجد الجواب فقل لا أعرف». النموذج لا يحتاج أن يعرف المعلومة؛ يحتاج فقط أن يقرأها ويصيغها.

**الفهرسة (مرة واحدة).** نقطع الوثائق إلى قطع صغيرة، لأن الطلب لا يتسع لوثائق كاملة، ولأن القطعة الصغيرة المركزة أقرب إلى السؤال من فصل كامل. ثم نحول كل قطعة إلى متجه ونحفظه (الدرس السابق). في هذا الدرس نستعمل متجهات TF-IDF: تعطي كل كلمة وزنًا حسب ندرتها، وتعمل بلا أي نموذج مدرب. وفي الأنظمة الحقيقية تُستعمل نماذج تضمين أقوى تفهم المرادفات.

**الاسترجاع والتوليد.** عند كل سؤال: نحول السؤال إلى متجه، ونأخذ أقرب ثلاث قطع، ونبني الطلب بأرقام مصادر واضحة. ثم يكتب النموذج الجواب. هنا لا نستعمل نموذجًا لغويًا كي يعمل الكود في أي مكان، بل «قارئًا استخراجيًا» بسيطًا: يختار من القطع المسترجعة الجملة التي تشارك السؤال أكثر كلماته المهمة. هذا ما كانت تفعله أنظمة الأسئلة قبل النماذج اللغوية الكبيرة، ويكفي لرؤية أين يأتي الجواب ومن أي مصدر.

**«لا أعرف».** إذا كانت أعلى درجة تشابه منخفضة جدًا، فالوثائق غالبًا لا تغطي السؤال. الجواب الصادق حينئذ «لا أعرف»، لا جواب من خارج الوثائق. بدون هذه العتبة، يجيب النظام بثقة من قطعة لا علاقة لها بالسؤال. لكن، كما سنقيس، العتبة وحدها لا تكفي.

## احسبها بيدك

سؤال: «لماذا يخزن الوكيل خطواته السابقة؟». كلماته المهمة: يخزن، الوكيل، خطوات، السابقة. جملة أولى من قطعة مسترجعة تحوي «الوكيل» و«خطوات»: درجتها 2. وجملة ثانية تحوي «نحفظ آخر آلاف الخطوات في ذاكرة» ومعها «الوكيل» و«السابقة»: درجتها 3. القارئ يختار الثانية، ويذكر مصدرها: درس DQN.

## جرّبها بالكود

```python
import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from labs.rag import QUESTIONS, course_chunks, words

pieces = course_chunks(200)                                     # قطع من 200 كلمة من نثر الوحدات 00 إلى 20
vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
matrix = vectorizer.fit_transform([text for _, text in pieces])   # الفهرسة مرة واحدة
print(f"indexed {len({key for key, _ in pieces})} lessons as {len(pieces)} chunks")

def retrieve(question, k=3):
    scores = (matrix @ vectorizer.transform([question]).T).toarray()[:, 0]
    best = np.argsort(-scores)[:k]
    return [(pieces[i], float(scores[i])) for i in best]

def build_prompt(question, hits):
    sources = "\n\n".join(f"[{n}] ({key})\n{text}" for n, ((key, text), _) in enumerate(hits, 1))
    return f"Answer only from the sources below and cite the source number. If they do not contain the answer, say you don't know.\n\n{sources}\n\nQuestion: {question}"

def read(question, hits):
    wanted = {w for w in words(question) if w not in ENGLISH_STOP_WORDS}
    best = (0, None, None)
    for n, ((key, text), _) in enumerate(hits, 1):
        for sentence in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")):
            overlap = len(wanted & set(words(sentence)))          # كم كلمة مهمة يشارك السؤال؟
            if overlap > best[0]:
                best = (overlap, sentence.strip(), f"[{n}] {key}")
    return best[1], best[2]

question = "why does the agent store past steps and train on random batches"
print(build_prompt(question, retrieve(question))[:150].replace("\n", " ") + " ...")
for question in (question, "how does temperature change which word the model picks"):
    sentence, source = read(question, retrieve(question))
    print(f"\nQ: {question}\n   source {source}\n   A: {sentence[:170]}")

outside = ["how do I bake sourdough bread at home", "who won the football world cup in 2010",
           "what is the best season to plant tomatoes", "how do I renew my passport", "what is the capital city of Peru"]
inside_scores = [retrieve(q, 1)[0][1] for q, _ in QUESTIONS]
outside_scores = [retrieve(q, 1)[0][1] for q in outside]
print(f"\nbest score for {len(QUESTIONS)} course questions: {min(inside_scores):.2f} to {max(inside_scores):.2f}")
print(f"best score for {len(outside)} questions outside the course: {min(outside_scores):.2f} to {max(outside_scores):.2f}")
for threshold in (0.10, 0.15, 0.20):
    kept = sum(s >= threshold for s in inside_scores)
    refused = sum(s < threshold for s in outside_scores)
    print(f"threshold {threshold:.2f}: answers {kept}/{len(QUESTIONS)} course questions, refuses {refused}/{len(outside)} outside questions")
```

```text
indexed 162 lessons as 1046 chunks
Answer only from the sources below and cite the source number. If they do not contain the answer, say you don't know.  [1] (15-reinforcement-learning/ ...

Q: why does the agent store past steps and train on random batches
   source [1] 15-reinforcement-learning/04-deep-q-networks
   A: The fix: keep the last thousands of steps in a memory and train on random batches from it.

Q: how does temperature change which word the model picks
   source [2] 03-mathematics/10-logs-and-softmax
   A: Below 1, the differences grow and the model almost always picks the likeliest word.

best score for 20 course questions: 0.16 to 0.33
best score for 5 questions outside the course: 0.08 to 0.25
threshold 0.10: answers 20/20 course questions, refuses 1/5 outside questions
threshold 0.15: answers 20/20 course questions, refuses 2/5 outside questions
threshold 0.20: answers 13/20 course questions, refuses 4/5 outside questions
```

النظام فهرس دروس المرجع، وأجاب عن السؤالين بجملة صحيحة مع رقم المصدر. الثاني جاء من درس الرياضيات عن softmax لا من درس العينات، وكلاهما يشرح الحرارة: المصدر الصحيح ليس واحدًا دائمًا. لاحظ أن الجواب جملة منقولة، لا صياغة جديدة: النموذج اللغوي الحقيقي يصوغ أفضل، لكن مصدر المعلومة هو نفسه. ثم الجزء الأهم: درجات التشابه لأسئلة المرجع وللأسئلة الخارجة عنه **تتداخل**. سؤال عن عاصمة بيرو حصل على درجة أعلى من بعض أسئلة المرجع، لأن المرجع يذكر العواصم في أمثلته. لذلك لا توجد عتبة تفصلها تمامًا: العتبة المنخفضة تجيب عن أسئلة خارجية، والعالية ترفض أسئلة يغطيها المرجع. الدرجة وحدها إشارة ضعيفة. والأنظمة الحقيقية تضيف فحصًا ثانيًا: تطلب من النموذج أن يقرر هل في القطع جواب فعلًا، ثم تقيس ذلك على مجموعة أسئلة ثابتة (الدرس 07).

## أخطاء شائعة

- **بلا عتبة «لا أعرف».** النظام يجيب بثقة من قطعة لا علاقة لها.
- **قطع كبيرة جدًا.** تملأ الطلب بنص غير مهم، وتضعف التشابه.
- **بلا أرقام مصادر.** لا يستطيع المستخدم التحقق من الجواب.
- **عدم إعادة الفهرسة بعد تغير الوثائق.** يجيب النظام من نسخة قديمة.
- **افتراض أن RAG يمنع الهلوسة تمامًا.** النموذج قد يخلط القطع أو يضيف من عنده؛ قيم الأجوبة (الدرس 07).

## تمارين

**1.** ما الفرق بين RAG وإعادة تدريب النموذج على الوثائق؟

<details>
<summary>الحل</summary>

RAG يضع الوثائق في الطلب عند كل سؤال، فيتحدث فورًا مع تغير الوثائق ويذكر المصدر؛ وإعادة التدريب تغير الأوزان، وهي مكلفة ولا تذكر مصدرًا.

</details>

**2.** لماذا نضع أرقامًا للمصادر في الطلب؟

<details>
<summary>الحل</summary>

كي يستشهد النموذج بها، فيتحقق المستخدم من الجواب.

</details>

**3.** ماذا يحدث إذا رفعنا العتبة كثيرًا؟

<details>
<summary>الحل</summary>

يقول النظام «لا أعرف» حتى لأسئلة تغطيها الوثائق.

</details>

## الخلاصة

- RAG: ابحث أولًا، ثم أجب مما وجدت، واذكر المصدر.
- الفهرسة مرة واحدة، والاسترجاع عند كل سؤال.
- عتبة «لا أعرف» تمنع الأجوبة من قطع لا علاقة لها.
- قسنا: درجات الأسئلة داخل المرجع وخارجه تتداخل، فالعتبة وحدها لا تكفي.

## المراجع

1. Lewis et al. (2020)، [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
2. Karpukhin et al. (2020)، [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)
3. Manning, Raghavan & Schütze (2008)، [Introduction to Information Retrieval](https://doi.org/10.1017/CBO9780511809071)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/05-rag-from-scratch.md) · [السابق: البحث المتجهي](../21-prompting-and-rag/04-vector-search.md) · [التالي: التقطيع وإعادة الترتيب](../21-prompting-and-rag/06-chunking-and-reranking.md)
<!-- /nav -->
