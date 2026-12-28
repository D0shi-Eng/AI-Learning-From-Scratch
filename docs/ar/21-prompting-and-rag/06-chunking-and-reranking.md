<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/06-chunking-and-reranking.md) · [السابق: RAG من الصفر](../21-prompting-and-rag/05-rag-from-scratch.md) · [التالي: تقييم RAG](../21-prompting-and-rag/07-evaluating-rag.md)
<!-- /nav -->

# التقطيع وإعادة الترتيب

## ماذا ستتعلم

- كيف يغير حجم القطعة جودة الاسترجاع، بقياس على أسئلة حقيقية.
- BM25: البحث بالكلمات الذي ما زال قويًا، والبحث الهجين الذي يجمعه مع المتجهات.
- إعادة الترتيب: لماذا قد تفسد النتائج إن لم تُقس.

## المشكلة

بنينا RAG في الدرس السابق بقطع من 200 كلمة. لماذا 200؟ لو كانت القطعة جملة واحدة، فقد تنقطع الفكرة. ولو كانت درسًا كاملًا، فستختلط مواضيع كثيرة في متجه واحد. وهل TF-IDF أفضل طريقة للترتيب؟ أسماء مثل «LoRA» و«BPE» يلتقطها البحث بالكلمات بدقة، والمرادفات يلتقطها البحث بالمعنى. أسئلة كثيرة، وجوابها الوحيد: قس.

## مثال من الحياة

تقطيع كتاب طبخ: لو قطعته جملًا منفصلة، فقد تجد «أضف ملعقتين» دون أن تعرف ملعقتين من ماذا. ولو جعلت الكتاب كله قطعة واحدة، فكل وصفة «تشبه» كل سؤال قليلًا. الحجم المناسب هو الوصفة الواحدة: فكرة كاملة، وموضوع واحد. وهامش تداخل صغير بين القطع يضمن ألا تنقسم خطوة بين قطعتين.

## الفكرة بالرسم

```mermaid
flowchart TB
    Q["السؤال"] --> B["BM25: الكلمات"]
    Q --> T["المتجهات: المعنى"]
    B --> F["دمج الترتيبين (RRF)"]
    T --> F
    F --> R["إعادة ترتيب أفضل 20"]
    R --> K["أفضل القطع للطلب"]
```

## الشرح

**حجم القطعة والتداخل.** القطعة الصغيرة دقيقة الموضوع لكنها فقيرة السياق: كلمات السؤال قد تتوزع على قطعتين. والقطعة الكبيرة غنية السياق لكنها تخلط مواضيع، فتضعف درجة التشابه، وتملأ الطلب بنص لا يلزم. والتداخل (هنا ربع حجم القطعة) يكرر نهاية كل قطعة في بداية التالية، كي تظهر كل فكرة كاملة في قطعة واحدة على الأقل. لا يوجد حجم صحيح نظريًا؛ يُختار بالقياس على أسئلة تشبه أسئلة مستخدميك.

**BM25.** خوارزمية بحث بالكلمات من التسعينيات، وما زالت أساس محركات بحث كثيرة. فيها ثلاث أفكار: الكلمة النادرة أهم (مثل TF-IDF)، وتكرار الكلمة في النص يفيد لكن بتشبع (العاشرة لا تضيف كالأولى)، والنص الطويل لا يُكافأ لطوله. BM25 ممتاز في الأسماء والمصطلحات والأرقام، وضعيف في المرادفات.

**البحث الهجين.** نرتب بالطريقتين، ثم ندمج الترتيبين بـ«دمج الترتيب المقلوب» (RRF): كل قطعة تأخذ $\sum 1 / (60 + \text{ترتيبها})$ من كل قائمة. لا نحتاج أن تكون الدرجات بمقياس واحد؛ الترتيب وحده يكفي. قطعة جاءت ثانية في القائمتين تتفوق على قطعة جاءت أولى في واحدة وغابت عن الأخرى.

**إعادة الترتيب.** البحث الأول سريع لكنه تقريبي. فنأخذ أفضل 20 قطعة، ونعيد ترتيبها بطريقة أبطأ وأدق. في الأنظمة الحقيقية، المعيد نموذج «مشفر متقاطع» (Cross-encoder) يقرأ السؤال والقطعة معًا، ودُرب على ملايين الأزواج. هنا نجرب معيدًا يدويًا بسيطًا: يكافئ القطعة التي تحوي كلمات السؤال النادرة وأزواجها المتتالية. وسنرى هل يحسن فعلًا.

## احسبها بيدك

قطعة جاءت ثانية في BM25 وخامسة في المتجهات: $1/62 + 1/65 = 0.0161 + 0.0154 = 0.0315$. وقطعة جاءت أولى في BM25 وغابت عن المتجهات: $1/61 = 0.0164$. الأولى تفوز بفارق كبير: الاتفاق بين طريقتين إشارة أقوى من تفوق واحدة.

## جرّبها بالكود

```python
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from labs.rag import BM25, course_chunks, score_rankings, words

def index(size):
    pieces = course_chunks(size)                                # تداخل بربع الحجم
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    return pieces, BM25([p for _, p in pieces]), vectorizer, vectorizer.fit_transform([p for _, p in pieces])

def show(name, metrics):
    print(f"{name:24} hit@1 {metrics['hit@1']:.2f}   hit@5 {metrics['hit@5']:.2f}   MRR {metrics['MRR']:.2f}")

for size in (50, 200, 800, 100000):
    pieces, bm25, _, _ = index(size)
    show(f"BM25, chunks of {size if size < 100000 else 'a lesson'}", score_rankings(lambda q: [pieces[i][0] for i, _ in bm25.search(q, 50)]))

pieces, bm25, vectorizer, matrix = index(200)
keyword = lambda q: [i for i, _ in bm25.search(q, 50)]
meaning = lambda q: list(np.argsort(-(matrix @ vectorizer.transform([q]).T).toarray()[:, 0])[:50])

def hybrid(q):
    fused = {}
    for ranking in (keyword(q), meaning(q)):
        for rank, i in enumerate(ranking, 1):
            fused[i] = fused.get(i, 0) + 1 / (60 + rank)        # الترتيب وحده، لا الدرجة
    return sorted(fused, key=fused.get, reverse=True)

def rerank(q, ranking):
    terms = [w for w in words(q) if w not in ENGLISH_STOP_WORDS]
    def score(i):
        text = " ".join(words(pieces[i][1]))
        rare = sum(bm25.idf.get(t, 0) for t in set(terms) if f" {t} " in f" {text} ")
        return rare + 2 * sum(f"{a} {b}" in text for a, b in zip(terms, terms[1:]))
    return sorted(ranking[:20], key=score, reverse=True) + ranking[20:]

keys = lambda f: (lambda q: [pieces[i][0] for i in f(q)])
print()
show("BM25 (keywords)", score_rankings(keys(keyword)))
show("TF-IDF (vectors)", score_rankings(keys(meaning)))
show("hybrid (RRF)", score_rankings(keys(hybrid)))
show("hybrid + hand reranker", score_rankings(keys(lambda q: rerank(q, hybrid(q)))))
```

```text
BM25, chunks of 50       hit@1 0.40   hit@5 0.85   MRR 0.60
BM25, chunks of 200      hit@1 0.50   hit@5 0.95   MRR 0.67
BM25, chunks of 800      hit@1 0.50   hit@5 0.90   MRR 0.67
BM25, chunks of a lesson hit@1 0.55   hit@5 0.85   MRR 0.69

BM25 (keywords)          hit@1 0.50   hit@5 0.95   MRR 0.67
TF-IDF (vectors)         hit@1 0.65   hit@5 0.90   MRR 0.76
hybrid (RRF)             hit@1 0.55   hit@5 0.90   MRR 0.68
hybrid + hand reranker   hit@1 0.45   hit@5 0.85   MRR 0.60
```

النتائج على 20 سؤالًا بصياغة مختلفة عن نص الدروس. القطع الصغيرة جدًا (50 كلمة) هي الأسوأ في hit@1 وMRR، لأن الفكرة تتوزع بين قطع كثيرة. والدرس الكامل يقارب القطع المتوسطة في MRR: يصيب في المركز الأول أكثر، لكنه يفوت الجواب في أول خمسة أكثر. وثمنه العملي كبير: ثلاثة دروس كاملة تملأ الطلب بآلاف الكلمات، معظمها لا علاقة له بالسؤال. لذلك تبقى القطع المتوسطة الخيار الأفضل. وبين طرق الترتيب، كانت متجهات TF-IDF الأفضل على أسئلتنا، والدمج الهجين وقع بين الطريقتين. الدمج لا يتفوق دائمًا؛ يفيد حين تخطئ كل طريقة في أسئلة مختلفة. أما معيدنا اليدوي فقد **أفسد** النتائج: قاعدة تبدو منطقية («كافئ الكلمات النادرة») لم تصمد أمام القياس. لهذا تُدرب المعيدات الحقيقية على بيانات ضخمة، ولهذا لا يُضاف أي جزء إلى النظام دون قياسه. وتذكر: مع 20 سؤالًا، كل سؤال يساوي 0.05، ففروق سؤال أو سؤالين قد تكون حظًا (الوحدة 18).

## أخطاء شائعة

- **اختيار حجم القطعة بلا قياس.** الحجم المناسب يعتمد على الوثائق والأسئلة.
- **قطع بلا تداخل.** تنقسم الأفكار بين قطعتين.
- **الاعتماد على المتجهات وحدها.** الأسماء والأرقام الدقيقة تضيع؛ أضف BM25.
- **إضافة معيد ترتيب دون قياس.** قد يفسد النتائج، كما رأينا.
- **الحكم بمجموعة أسئلة صغيرة.** الفروق الصغيرة قد تكون حظًا.

## تمارين

**1.** قطعة جاءت أولى في القائمتين. ما درجتها في RRF؟

<details>
<summary>الحل</summary>

$2/61 = 0.0328$.

</details>

**2.** نص من 450 كلمة، وقطع من 200 بتداخل 50. كم قطعة؟

<details>
<summary>الحل</summary>

الخطوة 150، والبدايات 0 و150 و300: ثلاث قطع.

</details>

**3.** لماذا يلتقط BM25 كلمة «LoRA» أفضل من متجهات معنى عامة؟

<details>
<summary>الحل</summary>

لأنه يطابق الكلمة النادرة حرفيًا ويعطيها وزنًا كبيرًا، بينما قد لا يعرف نموذج التضمين العام هذا المصطلح.

</details>

## الخلاصة

- قسنا: القطع الصغيرة جدًا الأسوأ، والدرس الكامل يقارب المتوسطة لكنه يملأ الطلب.
- BM25 قوي في الكلمات الدقيقة، والمتجهات في المعنى، والدمج لا يتفوق دائمًا.
- RRF يدمج بالترتيب لا بالدرجة.
- معيد يدوي منطقي الظاهر أفسد النتائج؛ كل جزء يُقاس قبل إضافته.

## المراجع

1. Robertson & Zaragoza (2009)، [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
2. Cormack, Clarke & Büttcher (2009)، [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114)
3. Nogueira & Cho (2019)، [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/06-chunking-and-reranking.md) · [السابق: RAG من الصفر](../21-prompting-and-rag/05-rag-from-scratch.md) · [التالي: تقييم RAG](../21-prompting-and-rag/07-evaluating-rag.md)
<!-- /nav -->
