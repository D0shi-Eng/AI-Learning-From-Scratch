<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/07-evaluating-rag.md) · [السابق: التقطيع وإعادة الترتيب](../21-prompting-and-rag/06-chunking-and-reranking.md) · [التالي: ذاكرة المساعد](../21-prompting-and-rag/08-memory.md)
<!-- /nav -->

# تقييم RAG

## ماذا ستتعلم

- لماذا لا يُقيم نظام RAG بتجربة بضعة أسئلة وإعجاب.
- مقاييس الاسترجاع: الإصابة في أول k، ومتوسط مقلوب الترتيب (MRR).
- مقاييس الجواب: الاستناد إلى المصدر، والتطابق مع الجواب المرجعي، وتحليل الأخطاء.

## المشكلة

بنيت نظام RAG، وجربت خمسة أسئلة، وكانت الأجوبة جيدة. ثم غيرت حجم القطع لتحسين شيء ما. هل صار النظام أفضل أم أسوأ؟ لا تعرف، إلا إذا جربت الأسئلة نفسها مرة أخرى وقارنت بأرقام. والأخطر: النظام قد يسترجع القطعة الصحيحة ثم يكتب جوابًا لا يوجد فيها. أو يسترجع قطعة خاطئة ويكتب منها جوابًا مقنعًا. خطآن مختلفان، يحتاج كل منهما مقياسًا.

## مثال من الحياة

مطبخ مطعم: إذا كان الطبق سيئًا، فالسبب إما أن المكونات خاطئة (من المخزن)، وإما أن الطباخ أفسد مكونات صحيحة. المدير الجيد يفحص الاثنين منفصلين: هل وصلت المكونات الصحيحة؟ وهل طُبخت بأمانة؟ في RAG، الاسترجاع هو المخزن، والتوليد هو الطباخ.

## الفكرة بالرسم

```mermaid
flowchart LR
    G["مجموعة ثابتة: سؤال + المصدر الصحيح + جواب مرجعي"] --> R["الاسترجاع: هل جاء المصدر؟ hit@k وMRR"]
    G --> A["الجواب: هل يستند إلى القطع؟ هل يطابق المرجع؟"]
    R --> E["تحليل الأخطاء: لماذا فشل؟"]
    A --> E
```

## الشرح

**المجموعة الذهبية.** أساس كل تقييم: مجموعة ثابتة من الأسئلة، لكل سؤال المصدر الصحيح، ويفضل جواب مرجعي أيضًا. تُكتب الأسئلة كما يكتبها المستخدمون، لا بنسخ جمل من الوثائق، وإلا صار البحث سهلًا بشكل مضلل. نشغل كل نسخة من النظام على المجموعة نفسها، ونقارن الأرقام. في هذه الوحدة استعملنا 20 سؤالًا؛ في الإنتاج تحتاج مئات، لأن الفروق الصغيرة على مجموعة صغيرة قد تكون حظًا.

**مقاييس الاسترجاع.** «الإصابة في أول k» (hit@k): نسبة الأسئلة التي ظهر مصدرها الصحيح بين أول k نتائج. وMRR: متوسط $1/\text{ترتيب المصدر الصحيح}$؛ في المركز الأول 1، وفي الثاني 0.5، وغائب 0. MRR يكافئ ظهور المصدر مبكرًا. وإذا كان النظام يضع أول 3 قطع في الطلب، فـhit@3 هو المقياس الأقرب إلى ما يراه النموذج فعلًا.

**الاستناد إلى المصدر.** الجواب «مستند» إذا كانت كل معلومة فيه موجودة في القطع المسترجعة. مقياس بسيط: نسبة الكلمات المهمة في الجواب التي تظهر في القطع. جواب منقول من القطعة يأخذ 1، وجواب أضاف رقمًا من عنده ينخفض. هذا المقياس يكشف الهلوسة حتى حين يبدو الجواب صحيحًا. والأدوات الحقيقية تستعمل نموذجًا لغويًا حكمًا يقسم الجواب إلى ادعاءات ويفحص كل واحد (الوحدة 18)، لكن الفكرة نفسها.

**تحليل الأخطاء.** الأرقام تقول «كم»، وتحليل الأخطاء يقول «لماذا». اعرض الأسئلة التي فشلت، وما الذي استُرجع بدلًا من المصدر الصحيح. ستجد أنماطًا: كلمات مرادفة لا يلتقطها البحث بالكلمات، أو موضوع يُشرح في عدة دروس، أو سؤال غامض. كل نمط يقترح تحسينًا محددًا، بدل التجريب العشوائي.

## احسبها بيدك

ثلاثة أسئلة: المصدر الصحيح جاء في المراكز 1 و3، وغاب عن الثالث. hit@1 = $1/3$، وhit@5 = $2/3$، وMRR = $(1 + 1/3 + 0)/3 = 0.44$. وجواب فيه 8 كلمات مهمة، منها 6 في القطع المسترجعة: الاستناد $6/8 = 0.75$؛ كلمتان جاءتا من خارج المصدر، ويجب فحصهما.

## جرّبها بالكود

```python
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from labs.rag import QUESTIONS, course_chunks, score_rankings, words

ranks = [1, 3, None]
print(f"by hand: hit@1 {sum(r == 1 for r in ranks) / 3:.2f}, hit@5 {sum(bool(r) and r <= 5 for r in ranks) / 3:.2f}, "
      f"MRR {np.mean([1 / r if r else 0 for r in ranks]):.2f}")

pieces = course_chunks(200)
vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
matrix = vectorizer.fit_transform([text for _, text in pieces])
retrieve = lambda q: list(np.argsort(-(matrix @ vectorizer.transform([q]).T).toarray()[:, 0])[:50])
metrics = score_rankings(lambda q: [pieces[i][0] for i in retrieve(q)])
print(f"course questions: hit@1 {metrics['hit@1']:.2f}, hit@5 {metrics['hit@5']:.2f}, MRR {metrics['MRR']:.2f}")

print("\nerror analysis: questions whose source was not first")
for question, wanted in QUESTIONS:
    got = list(dict.fromkeys(pieces[i][0] for i in retrieve(question)))
    if got[0] != wanted:
        place = got.index(wanted) + 1 if wanted in got else "absent"
        print(f"- {question[:58]:58} right source at place {place}; first was {got[0]}")

def grounding(answer, context):
    important = [w for w in words(answer) if w not in ENGLISH_STOP_WORDS]
    found = set(words(context))
    return sum(w in found for w in important) / len(important), [w for w in important if w not in found]

def overlap_f1(answer, reference):
    a, r = set(words(answer)) - ENGLISH_STOP_WORDS, set(words(reference)) - ENGLISH_STOP_WORDS
    common = len(a & r)
    return 0.0 if not common else 2 * common / (len(a) + len(r))   # التوافق بين الدقة والاسترجاع للكلمات

question = "why does the agent store past steps and train on random batches"
context = " ".join(pieces[i][1] for i in retrieve(question)[:3])
reference = "Consecutive steps are correlated, so a replay memory stores past steps and training uses random batches from it."
answers = {
    "copied from the source": "Keep the last thousands of steps in a memory and train on random batches from it.",
    "adds an invented number": "DeepMind stored exactly 7 million steps on 512 GPUs and sampled batches.",
    "off topic": "Temperature below 1 makes the model pick the likeliest word.",
}
print()
for name, answer in answers.items():
    score, missing = grounding(answer, context)
    print(f"{name:24} grounding {score:.2f}  F1 vs reference {overlap_f1(answer, reference):.2f}  not in source: {missing}")
```

```text
by hand: hit@1 0.33, hit@5 0.67, MRR 0.44
course questions: hit@1 0.65, hit@5 0.90, MRR 0.76

error analysis: questions whose source was not first
- why does a model that memorised its training data fail on  right source at place 22; first was 18-evaluation/01-why-evaluate
- how do I stop information from the test set leaking into t right source at place 2; first was 18-evaluation/01-why-evaluate
- why is generating text faster when we keep the keys and va right source at place 2; first was 19-optimization/06-serving-throughput
- how many gigabytes does a 7 billion parameter model need i right source at place 2; first was 16-train-from-scratch/06-estimate-memory-and-time
- how are gradients passed backwards through the layers with right source at place 4; first was 03-mathematics/06-gradients-and-chain-rule
- is the difference between two models real or just luck     right source at place 3; first was 05-machine-learning/11-model-selection
- why do we split a big model's weights across several GPUs  right source at place absent; first was 10-transformers/01-why-attention

copied from the source   grounding 1.00  F1 vs reference 0.47  not in source: []
adds an invented number  grounding 0.20  F1 vs reference 0.19  not in source: ['deepmind', 'stored', 'exactly', '7', 'million', '512', 'gpus', 'sampled']
off topic                grounding 0.43  F1 vs reference 0.00  not in source: ['temperature', 'makes', 'likeliest', 'word']
```

الحساب اليدوي مطابق. وعلى أسئلة المرجع، جاء المصدر الصحيح أولًا في نحو ثلثي الأسئلة. وتحليل الأخطاء يكشف لماذا فشلت الأخرى، وهو نوعان. النوع الأول: جاء أولًا درس آخر يشرح الموضوع نفسه فعلًا، مثل درس الرياضيات عن قاعدة السلسلة قبل درس الانتشار العكسي، ودرس تقدير الذاكرة قبل درس حساب VRAM. هذا ليس خطأ كاملًا، بل يعني أن «المصدر الصحيح» قد يكون أكثر من واحد، وأن مجموعتنا الذهبية تحتاج أحيانًا قائمة مصادر مقبولة لا مصدرًا واحدًا. والنوع الثاني فشل حقيقي: سؤال توزيع الأوزان على عدة معالجات لم يجد درسه أصلًا، وسؤال الحفظ الزائد جاء درسه في مركز بعيد. السبب في الحالتين اختلاف الكلمات: السؤال يقول «memorised» والدرس يقول «overfitting». هذا ما تحله نماذج التضمين التي تفهم المرادفات. وفي تقييم الأجوبة: الجواب المنقول مستند تمامًا، والجواب الذي اخترع أرقامًا كشفه المقياس بالكلمات التي لا توجد في المصدر، والجواب الخارج عن الموضوع منخفض في المقياسين.

## أخطاء شائعة

- **التقييم بأسئلة قليلة جربتها بنفسك.** استعمل مجموعة ثابتة ومتنوعة.
- **أسئلة منسوخة من الوثائق.** تجعل البحث سهلًا بشكل مضلل.
- **قياس الجواب وحده.** لن تعرف هل الخطأ من الاسترجاع أم من التوليد.
- **مصدر صحيح واحد لكل سؤال حين تغطيه عدة وثائق.** تحسب إجابات صحيحة أخطاءً.
- **أرقام بلا تحليل أخطاء.** تعرف أنك فشلت، لا لماذا.

## تمارين

**1.** المصدر الصحيح جاء في المراكز 2 و2 و1 و4. ما MRR؟

<details>
<summary>الحل</summary>

$(0.5 + 0.5 + 1 + 0.25)/4 = 0.5625$.

</details>

**2.** جواب من 10 كلمات مهمة، 10 منها في القطع. هل هو صحيح بالضرورة؟

<details>
<summary>الحل</summary>

لا. مستند إلى القطع، لكن القطع نفسها قد تكون خاطئة أو لا تجيب عن السؤال؛ لذلك نقيس الاسترجاع والتطابق مع المرجع أيضًا.

</details>

**3.** النظام يضع أول قطعتين فقط في الطلب. أي مقياس استرجاع يهمك أكثر؟

<details>
<summary>الحل</summary>

hit@2: ما بعد المركز الثاني لا يراه النموذج أصلًا.

</details>

## الخلاصة

- قيم الاسترجاع والجواب منفصلين، على مجموعة ثابتة.
- hit@k وMRR للاسترجاع، والاستناد والتطابق للجواب.
- قسنا: مقياس الاستناد كشف جوابًا اخترع أرقامًا.
- تحليل الأخطاء كشف نوعين: دروس أخرى صحيحة، وفشلًا حقيقيًا سببه المرادفات.

## المراجع

1. Es et al. (2023)، [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217)
2. Rajpurkar et al. (2016)، [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250)
3. Voorhees (1999)، [The TREC-8 Question Answering Track Report](https://trec.nist.gov/pubs/trec8/papers/qa_report.pdf)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/21-prompting-and-rag/07-evaluating-rag.md) · [السابق: التقطيع وإعادة الترتيب](../21-prompting-and-rag/06-chunking-and-reranking.md) · [التالي: ذاكرة المساعد](../21-prompting-and-rag/08-memory.md)
<!-- /nav -->
