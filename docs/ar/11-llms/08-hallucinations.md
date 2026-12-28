<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/08-hallucinations.md) · [السابق: نماذج التفكير](../11-llms/07-reasoning.md) · [التالي: التوليد التخميني](../11-llms/09-speculative-decoding.md)
<!-- /nav -->

# الهلوسة

## ماذا ستتعلم

- ما هي الهلوسة، ولماذا تنتج من طريقة عمل النموذج نفسها.
- لماذا لا يستطيع النموذج أن يقول «لا أعرف» إلا إذا تعلم ذلك.
- المعايرة والامتناع: كيف نقايض بين التغطية والدقة.

## المشكلة

يسأل محامٍ نموذجًا عن قضايا سابقة، فيعطيه أسماء قضايا وأرقامًا وتواريخ بثقة تامة، ويتبين أنها غير موجودة. هذه «الهلوسة»: نص سليم الشكل ومقنع، لكنه خاطئ. ليست عطلًا عارضًا، بل نتيجة طبيعية لنموذج دُرب على إنتاج نص محتمل، لا نص صحيح.

## مثال من الحياة

طالب في امتحان شفهي لا يعرف الجواب، لكنه تعلم أن الصمت يعطي صفرًا، والتخمين الواثق قد يعطي درجة. فيتكلم بثقة بجمل تبدو كأجوبة صحيحة. النماذج تُقيّم غالبًا بالطريقة نفسها: لا نقاط لـ«لا أعرف»، فتتعلم أن تخمن.

## الفكرة بالرسم

```mermaid
flowchart TB
    Q["سؤال عن حقيقة نادرة"] --> P["توزيع على الرموز، مجموعه دائمًا 1"]
    P --> S["يُختار رمز في كل الأحوال"]
    S --> H["جواب سليم الشكل، وقد يكون مخترعًا"]
```

## الشرح

**من أين تأتي؟** النموذج يُدرب على تقليد النص، والنص الحقيقي مليء بأسماء وأرقام وتواريخ. حين يُسأل عن شيء لم يره بما يكفي، لا يوجد «فراغ» في الآلية: softmax يعطي دائمًا توزيعًا مجموعه واحد، ويُختار رمز. والرمز الأكثر احتمالًا هو ما يجعل الجملة تبدو مثل الأجوبة التي رآها، لا ما هو صحيح.

**الحقائق النادرة.** النموذج يحفظ جيدًا ما تكرر كثيرًا في التدريب: عاصمة فرنسا. ويضعف فيما ظهر مرة أو مرتين: تاريخ ميلاد عالم غير مشهور. والأخطر أنه لا يعرف دائمًا أيهما يواجه: ثقته في الحقيقة النادرة قد تكون قريبة من ثقته في الشائعة. سنقيس هذا على نموذجنا.

**المعايرة.** النموذج «معاير» إذا كانت ثقته تطابق دقته: من بين الأجوبة التي يعطيها بثقة 80%، يصيب في 80% منها. إذا كان معايرًا، يمكننا أن نمتنع عن الإجابة حين تكون الثقة منخفضة: نقلل عدد الأسئلة المجابة (التغطية)، وترتفع دقة ما نجيب عنه.

**الحلول العملية.** ربط النموذج بمصادر (RAG) والطلب منه أن يستشهد بها، وتدريبه على أن يقول «لا أعرف» حين لا يعرف، وتغيير طريقة التقييم كي لا تكافئ التخمين، والتحقق الخارجي من الأسماء والأرقام. لا يوجد حل يلغي الهلوسة تمامًا حتى الآن.

## احسبها بيدك

نموذج يجيب عن 100 سؤال بدقة 70%. نرتب الأجوبة حسب الثقة ونمتنع عن أقل 30 ثقة. إذا كانت الثقة معايرة جيدًا، فأغلب الأخطاء في الثلاثين المستبعدة: لو كان فيها 20 خطأ من الثلاثين، يبقى 70 جوابًا فيها 10 أخطاء فقط، فالدقة $60 / 70 = 86\%$ بتغطية 70%.

## جرّبها بالكود

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()
nonsense = softmax(np.array([0.1, 0.0, -0.1, 0.05]))
print("softmax of near-equal scores still sums to", nonsense.sum(), "and still picks", nonsense.argmax())

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X / 16, y, test_size=0.5, random_state=0)
model = LogisticRegression(max_iter=2000).fit(X_train[:60], y_train[:60])   # نموذج ضعيف عمدًا: 60 مثالًا
probabilities = model.predict_proba(X_test)
confidence, correct = probabilities.max(1), probabilities.argmax(1) == y_test
print(f"answers everything: accuracy {correct.mean():.2f}")

for low, high in ((0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
    band = (confidence >= low) & (confidence < high)
    if band.any():
        print(f"confidence {low:.1f}-{min(high, 1):.1f}: {band.sum():3} answers, accuracy {correct[band].mean():.2f}")

for keep in (1.0, 0.8, 0.6, 0.4):
    threshold = np.quantile(confidence, 1 - keep)
    answered = confidence >= threshold
    print(f"answer only the most confident {keep:.0%}: accuracy {correct[answered].mean():.2f}")
```

```text
softmax of near-equal scores still sums to 1.0 and still picks 0
answers everything: accuracy 0.80
confidence 0.0-0.4: 264 answers, accuracy 0.49
confidence 0.4-0.6: 209 answers, accuracy 0.80
confidence 0.6-0.8: 270 answers, accuracy 0.99
confidence 0.8-1.0: 156 answers, accuracy 1.00
answer only the most confident 100%: accuracy 0.80
answer only the most confident 80%: accuracy 0.89
answer only the most confident 60%: accuracy 0.97
answer only the most confident 40%: accuracy 0.99
```

حتى حين تتقارب الدرجات تمامًا، يعطي softmax توزيعًا كاملًا ويُختار جواب: لا مكان في الآلية لـ«لا أعرف». والنموذج الضعيف المدرب على 60 مثالًا يصيب في أقل من 90%، لكن ثقته مفيدة: الأجوبة منخفضة الثقة دقتها ضعيفة والعالية دقيقة جدًا. وحين نجيب فقط عن الأكثر ثقة، ترتفع الدقة مع انخفاض التغطية. والآن نموذجنا اللغوي: نسأله عن عاصمة دولة حقيقية وعاصمة دولة خيالية، ونقيس ثقته بالإنتروبيا:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model on the author's machine -->
```python
import torch
from pathlib import Path
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
llm, _ = load("runs/10m/best.pt", "cpu")
for prompt in ("The capital of France is", "The capital of Atlantis is"):
    with torch.no_grad():
        p = llm(torch.tensor([tokenizer.encode(prompt)]))[0, -1].softmax(-1)
    top = p.topk(4)
    entropy = -(p * p.clamp_min(1e-12).log()).sum().item()
    print(f"{prompt!r}: entropy {entropy:.2f} | {[(tokenizer.decode([i]), round(q, 3)) for q, i in zip(top.values.tolist(), top.indices.tolist())]}")
    print("   greedy:", repr(tokenizer.decode(llm.generate(torch.tensor([tokenizer.encode(prompt)]), 12, temperature=0)[0].tolist())))
```

```text
'The capital of France is': entropy 4.25 | [(' the', 0.115), (' B', 0.078), (' L', 0.072), (' M', 0.037)]
   greedy: 'The capital of France is the city of Bourbon.\nThe main river in'
'The capital of Atlantis is': entropy 4.62 | [(' the', 0.154), (' M', 0.034), (' N', 0.033), (' T', 0.031)]
   greedy: 'The capital of Atlantis is the city of Atlantis.\nThe city is on'
```

نموذجنا الصغير لا يعرف عاصمة فرنسا، ولا يعرف أنه لا يعرف: الإنتروبيا للسؤال الحقيقي والخيالي متقاربة، والإكمال الجشع في الحالتين جملة واثقة الشكل. لم يقل في أي منهما «لا توجد» أو «لا أعرف»، لأنه لم يُدرب على ذلك قط. النماذج الكبيرة تعرف الحقائق الشائعة، لكن المشكلة نفسها تظهر عندها في الحقائق النادرة.

## أخطاء شائعة

- **الثقة بالأسماء والأرقام والمراجع دون تحقق.** هي أكثر ما يُخترع.
- **ظن أن الأسلوب الواثق علامة صحة.** النموذج واثق الأسلوب دائمًا.
- **سؤال النموذج «هل أنت متأكد؟» كتحقق.** قد يغير جوابًا صحيحًا أو يؤكد خاطئًا.
- **تقييم يكافئ التخمين.** يدرب النماذج على عدم الامتناع.
- **ظن أن RAG يلغي الهلوسة.** يقللها، لكن النموذج قد يسيء قراءة المصدر.

## تمارين

**1.** 200 جواب بدقة 75%. امتنعنا عن أقل 50 ثقة، وكانت فيها 35 خطأ. ما الدقة والتغطية الجديدتان؟

<details>
<summary>الحل</summary>

الأخطاء الكلية 50، يبقى 15 في 150 جوابًا: دقة $135 / 150 = 90\%$ وتغطية 75%.

</details>

**2.** لماذا لا يكفي النظر إلى أعلى احتمال لمعرفة إن كان النموذج يعرف؟

<details>
<summary>الحل</summary>

لأن احتمالًا منخفضًا قد يعني وجود صيغ كثيرة صحيحة للجواب نفسه، واحتمالًا مرتفعًا قد يكون لنمط شائع خاطئ. المعايرة يجب أن تقاس على أسئلة معروفة الأجوبة.

</details>

**3.** اذكر طريقتين لتقليل الهلوسة في تطبيق أسئلة طبية.

<details>
<summary>الحل</summary>

ربط الأجوبة بمصادر موثوقة مع الاستشهاد بها، والامتناع وتحويل السؤال إلى مختص حين تكون الثقة منخفضة.

</details>

## الخلاصة

- الهلوسة نص مقنع خاطئ، ونتيجة طبيعية لتدريب يكافئ النص المحتمل.
- softmax يختار دائمًا، و«لا أعرف» يجب أن يُتعلم.
- إذا كانت الثقة معايرة، فالامتناع يرفع الدقة مقابل التغطية، وقسنا ذلك.
- نموذجنا كان بالثقة نفسها تقريبًا لدولة حقيقية وخيالية.

## المراجع

1. Ji et al. (2022)، [Survey of Hallucination in Natural Language Generation](https://arxiv.org/abs/2202.03629)
2. Kadavath et al. (2022)، [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)
3. Kalai et al. (2025)، [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/08-hallucinations.md) · [السابق: نماذج التفكير](../11-llms/07-reasoning.md) · [التالي: التوليد التخميني](../11-llms/09-speculative-decoding.md)
<!-- /nav -->
