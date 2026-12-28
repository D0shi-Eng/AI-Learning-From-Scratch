<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/02-sampling-and-temperature.md) · [السابق: ما هو النموذج اللغوي الكبير؟](../11-llms/01-what-is-an-llm.md) · [التالي: نافذة السياق](../11-llms/03-context-window.md)
<!-- /nav -->

# Temperature وطرق أخذ العينات

## ماذا ستتعلم

- كيف نختار الرمز التالي من التوزيع: الجشع، وأخذ العينات.
- درجة الحرارة، وTop-k، وTop-p، وماذا يفعل كل منها بالتوزيع.
- أثر الحرارة على نصوص نموذجنا، مقيسًا.

## المشكلة

النموذج يعطي احتمالات، لا كلمة. إذا اخترنا دائمًا الأعلى، يصير النص مملًا ويدخل في حلقات تكرار. وإذا أخذنا عينة من التوزيع كله، فقد نختار رمزًا نادرًا سخيفًا من آلاف الرموز ذات الاحتمال الصغير، ويتدهور النص. طريقة الاختيار تغير المخرج كثيرًا دون أي تغيير في النموذج.

## مثال من الحياة

طاهٍ يختار التوابل: لو استخدم دائمًا الملح والفلفل فقط، كل أطباقه متشابهة. ولو أخذ أي برطمان عشوائيًا من الرف، قد يضع القرفة في السمك. الطاهي الجيد يختار من أفضل بضعة خيارات مناسبة، مع قليل من المغامرة.

## الفكرة بالرسم

```mermaid
flowchart TB
    L["الدرجات logits"] --> T["÷ الحرارة T"]
    T --> K["Top-k: أبقِ أعلى k"]
    K --> P["Top-p: أبقِ أصغر مجموعة مجموعها p"]
    P --> S["softmax ثم عينة"]
```

## الشرح

**الحرارة.** نقسم الدرجات (logits) على $T$ قبل softmax. $T < 1$ يكبّر الفروق فيصير التوزيع أحدّ، وفي النهاية $T \to 0$ يصير اختيارًا جشعًا. $T > 1$ يصغّر الفروق فيقترب التوزيع من المنتظم. $T = 1$ هو التوزيع الذي تعلمه النموذج كما هو.

**Top-k.** نبقي أعلى $k$ رمزًا ونضع الباقي $-\infty$، ثم نعيد التطبيع. هذا يقطع الذيل الطويل من الرموز السخيفة. المشكلة أن $k$ ثابت: أحيانًا يكون الخيار المعقول واحدًا فقط، وأحيانًا مئة.

**Top-p (نواة العينة).** نرتب الرموز تنازليًا ونبقي أصغر مجموعة مجموع احتمالاتها $p$، مثل 0.9. إذا كان النموذج واثقًا، تكون المجموعة صغيرة، وإذا كان مترددًا تكبر. هذا يتكيف مع الموقف، ولذلك هو الأشيع. وطريقة حديثة أخرى هي min-p: نبقي كل رمز احتماله أكبر من نسبة من احتمال الرمز الأعلى.

**متى نستخدم ماذا؟** للبرمجة والرياضيات والاستخراج نريد الدقة: حرارة منخفضة أو صفر. للكتابة الإبداعية والعصف الذهني نريد التنوع: حرارة نحو 0.8 إلى 1 مع top-p. والحرارة الصفرية تعطي النتيجة نفسها في كل مرة، وهذا مفيد للاختبارات والتقييم.

## احسبها بيدك

درجتان $[2, 1]$. عند $T = 1$: $e^2 = 7.39$ و$e^1 = 2.72$، فالاحتمالان $0.73$ و$0.27$. عند $T = 0.5$ تصير الدرجتان $[4, 2]$: $54.6$ و$7.39$، فالاحتمالان $0.88$ و$0.12$. عند $T = 2$ تصيران $[1, 0.5]$: $2.72$ و$1.65$، فالاحتمالان $0.62$ و$0.38$.

## جرّبها بالكود

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)
tokens = ["coffee", "tea", "milk", "juice", "water", "soup", "ink", "sand"]
logits = np.array([3.0, 2.5, 1.5, 1.0, 0.8, -1.0, -3.0, -4.0])

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

for T in (0.5, 1.0, 2.0):
    p = softmax(logits / T)
    print(f"T={T}: {p}  top token share {p[0]:.2f}")

def top_k(p, k):
    keep = np.zeros_like(p)
    best = np.argsort(-p)[:k]
    keep[best] = p[best]
    return keep / keep.sum()

def top_p(p, threshold):
    order = np.argsort(-p)
    cumulative = np.cumsum(p[order])
    count = np.searchsorted(cumulative, threshold) + 1      # أصغر مجموعة تبلغ العتبة
    keep = np.zeros_like(p)
    keep[order[:count]] = p[order[:count]]
    return keep / keep.sum()

p = softmax(logits)
print("top-k=3 keeps:", [t for t, q in zip(tokens, top_k(p, 3)) if q > 0])
print("top-p=0.9 keeps:", [t for t, q in zip(tokens, top_p(p, 0.9)) if q > 0])
confident = softmax(np.array([8.0, 2.0, 1.0, 0.5, 0.0, -1.0, -3.0, -4.0]))
print("top-p=0.9 when the model is confident keeps:", [t for t, q in zip(tokens, top_p(confident, 0.9)) if q > 0])

rng = np.random.default_rng(0)
for T in (0.5, 1.0, 2.0):
    picks = rng.choice(tokens, size=1000, p=softmax(logits / T))
    print(f"T={T}: 1000 samples, odd choices (soup/ink/sand): {np.isin(picks, ['soup', 'ink', 'sand']).sum()}")
```

```text
T=0.5: [0.69  0.254 0.034 0.013 0.008 0.    0.    0.   ]  top token share 0.69
T=1.0: [0.477 0.289 0.106 0.065 0.053 0.009 0.001 0.   ]  top token share 0.48
T=2.0: [0.316 0.246 0.149 0.116 0.105 0.043 0.016 0.01 ]  top token share 0.32
top-k=3 keeps: ['coffee', 'tea', 'milk']
top-p=0.9 keeps: ['coffee', 'tea', 'milk', 'juice']
top-p=0.9 when the model is confident keeps: ['coffee']
T=0.5: 1000 samples, odd choices (soup/ink/sand): 0
T=1.0: 1000 samples, odd choices (soup/ink/sand): 11
T=2.0: 1000 samples, odd choices (soup/ink/sand): 58
```

الحرارة المنخفضة تعطي الرمز الأعلى أغلب الاحتمال، والعالية توزعه. Top-k أبقى ثلاثة دائمًا، أما top-p فأبقى أربعة حين كان النموذج مترددًا، وواحدًا فقط حين كان واثقًا. والعد الأخير يوضح الخطر: عند حرارة 2، اخترنا «حساء» أو «حبر» أو «رمل» كمشروب 58 مرة من ألف، ولا مرة عند 0.5. والآن على نموذجنا الحقيقي، نكمل «The city of» بثلاث درجات حرارة:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model on the author's machine -->
```python
import torch
from pathlib import Path
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
llm, _ = load("runs/10m/best.pt", "cpu")
prompt = torch.tensor([tokenizer.encode("The city of")])
for T in (0.3, 1.0, 1.5):
    out = llm.generate(prompt, 40, temperature=T, generator=torch.Generator().manual_seed(0))[0, prompt.shape[1]:].tolist()
    print(f"T={T}: distinct tokens {len(set(out)) / len(out):.0%} | {tokenizer.decode(out)[:110]!r}")
```

```text
T=0.3: distinct tokens 55% | ' Santa Cruz de Agua, is the capital of the province of Santa Cruz de Agua.\nThe city is on the border'
T=1.0: distinct tokens 80% | ' Montenegro, where the islands of Pedig officially officially became a part of the Russian Empire. It was know'
T=1.5: distinct tokens 98% | ' Montenegro language. It has rich people living in officially about 23.6 millionirrit receiving administrative'
```

عند 0.3 النص متماسك لكنه يكرر نفسه، ونصف رموزه فقط مختلفة. عند 1.0 أكثر تنوعًا وما زال مقروءًا. عند 1.5 تقريبًا كل رمز جديد، والنص ينهار إلى خليط بلا معنى يدخل فيه حروف عربية في جملة إنجليزية. النموذج نفسه في الحالات الثلاث، والفرق كله في طريقة الاختيار.

## أخطاء شائعة

- **حرارة عالية للبرمجة أو الحساب.** رمز خاطئ واحد يفسد الجواب.
- **حرارة صفرية للكتابة الإبداعية.** نص ممل وتكرار.
- **ظن أن الحرارة تجعل النموذج «أذكى» أو «أغبى».** تغير الاختيار فقط، لا المعرفة.
- **الجمع بين top-k صغير وtop-p صغير دون فهم.** قد يتحول إلى اختيار جشع.
- **مقارنة نموذجين بإعدادات عينة مختلفة.** ثبّت الإعدادات والبذرة.

## تمارين

**1.** احسب احتمالي الدرجتين $[1, 0]$ عند $T = 0.25$.

<details>
<summary>الحل</summary>

تصيران $[4, 0]$: $e^4 = 54.6$، فالاحتمالان $54.6 / 55.6 = 0.98$ و$0.02$.

</details>

**2.** احتمالات مرتبة $[0.5, 0.3, 0.1, 0.06, 0.04]$. ماذا يبقي top-p = 0.85؟

<details>
<summary>الحل</summary>

المجموع التراكمي 0.5، 0.8، 0.9: نحتاج إلى ثلاثة رموز لنتجاوز 0.85.

</details>

**3.** لماذا top-p أفضل من top-k في الغالب؟

<details>
<summary>الحل</summary>

لأنه يتكيف مع ثقة النموذج: مجموعة صغيرة حين يكون واثقًا، وكبيرة حين تتعدد الخيارات المعقولة.

</details>

## الخلاصة

- الاختيار الجشع ثابت وممل، والعينة الكاملة خطرة.
- الحرارة تحدّ التوزيع أو تسطحه.
- Top-k يقطع عددًا ثابتًا، وtop-p يتكيف مع الثقة.
- قسنا: الحرارة 1.5 تحول نص نموذجنا إلى خليط بلا معنى.

## المراجع

1. Holtzman et al. (2019)، [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)
2. Fan, Lewis & Dauphin (2018)، [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833)
3. Nguyen et al. (2024)، [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/02-sampling-and-temperature.md) · [السابق: ما هو النموذج اللغوي الكبير؟](../11-llms/01-what-is-an-llm.md) · [التالي: نافذة السياق](../11-llms/03-context-window.md)
<!-- /nav -->
