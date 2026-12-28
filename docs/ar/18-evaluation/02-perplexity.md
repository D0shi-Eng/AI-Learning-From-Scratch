<!-- nav -->
[الفهرس](README.md) · [English](../../en/18-evaluation/02-perplexity.md) · [السابق: لماذا التقييم أهم من التدريب؟](../18-evaluation/01-why-evaluate.md) · [التالي: المعايير وكيف تخدعك](../18-evaluation/03-benchmarks.md)
<!-- /nav -->

# Perplexity

## ماذا ستتعلم

- الحيرة: معنى e مرفوعة إلى الخسارة.
- لماذا لا تُقارن الحيرة بين نماذج بمفردات مختلفة.
- بتات الحرف: مقياس لا يعتمد على تقطيع النص.

## المشكلة

خسارة نموذج العشرة ملايين على العربية 3.94 وعلى الإنجليزية 3.06. هل يعني هذا أنه أفضل في الإنجليزية؟ وإذا قرأت أن نموذجًا آخر خسارته 2.5، فهل هو أفضل من نموذجنا؟ الجواب في الحالتين: ليس بالضرورة. الخسارة تُحسب لكل رمز، والرمز يختلف طوله بين اللغات وبين الـtokenizers. هذا الدرس يحول الخسارة إلى أرقام لها معنى يمكن مقارنته.

## مثال من الحياة

لاعبان يخمنان كلمة. الأول يخمن الحرف التالي، والثاني يخمن المقطع التالي. الثاني يخطئ أكثر في كل تخمين لأن الخيارات أكثر، لكنه يحتاج إلى تخمينات أقل لإكمال الكلمة. لكي تقارنهما بعدل، احسب الأخطاء لكل كلمة لا لكل تخمين.

## الفكرة بالرسم

```mermaid
flowchart TB
    L["الخسارة لكل رمز"] -->|"e^L"| P["الحيرة"]
    L -->|"÷ ln 2"| B["بتات لكل رمز"]
    B -->|"÷ أحرف لكل رمز"| C["بتات لكل حرف"]
```

## الشرح

**الحيرة.** الخسارة متوسط $-\ln p$ للرمز الصحيح. الحيرة $e^{L}$. لو كان النموذج يوزع احتماله بالتساوي على $k$ رموز ويكون الصحيح منها، فخسارته $\ln k$ وحيرته $k$ بالضبط. لذلك نقرأ الحيرة هكذا: كأن النموذج يتردد في كل موضع بين هذا العدد من الخيارات المتساوية. نموذج يخمن عشوائيًا بين 8192 رمزًا حيرته 8192.

**مشكلة المقارنة.** الحيرة لكل رمز. لو قطّع tokenizer النص إلى رموز أطول، فكل رمز أصعب تخمينًا، فالحيرة أعلى، مع أن النموذج قد يكون أفضل في النص كله. ولو قطع النص إلى حروف، فالحيرة صغيرة جدًا لأن كل حرف سهل نسبيًا. فلا تقارن الحيرة إلا بين نماذج تستخدم الـtokenizer نفسه على النص نفسه، كما قارنا 1M و10M.

**بتات الحرف.** نحول الخسارة إلى بتات بالقسمة على $\ln 2$، ثم نقسم على متوسط عدد الأحرف في الرمز. الناتج: كم بتًا يحتاجه النموذج لترميز كل حرف من النص. هذا الرقم لا يعتمد على التقطيع، فيمكن مقارنته بين نماذج مختلفة، ويرتبط بالضغط مباشرة: نموذج يحتاج إلى بتين لكل حرف يستطيع ضغط النص إلى ربع حجمه بثمانية بتات للحرف.

**بين اللغات.** حتى بتات الحرف لا تقارن اللغتين مباشرة: الحرف العربي يحمل معلومات أكثر من الحرف الإنجليزي لأن الحركات لا تُكتب، والكلمة العربية أقصر. لكنها تقارن تطور النموذج في كل لغة، وتقارن نموذجين في اللغة نفسها مهما اختلف تقطيعهما.

## احسبها بيدك

خسارة نموذجنا على العربية 3.94. الحيرة $e^{3.94} = 51$: كأنه يتردد بين 51 رمزًا في كل موضع، من أصل 8192. بالبتات: $3.94 / 0.693 = 5.68$ بت لكل رمز. والرمز العربي عندنا 3.0 أحرف في المتوسط، فالناتج $5.68 / 3.0 = 1.89$ بت لكل حرف.

## جرّبها بالكود

```python
import math
from labs.llm.evaluate import bits_per_char, perplexity

print("uniform over 8192 tokens:", round(perplexity(math.log(8192))))
probabilities = [0.5, 0.25, 0.1, 0.4]
loss = -sum(math.log(p) for p in probabilities) / len(probabilities)
print(f"loss={loss:.3f} perplexity={perplexity(loss):.2f}")

# النص نفسه بتقطيعين: كل نموذج يعطي النص كله الاحتمال نفسه 2^-40
text_bits, chars = 40, 20
for name, tokens in (("long tokens", 5), ("short tokens", 20)):
    loss = text_bits * math.log(2) / tokens
    print(f"{name:12} loss per token={loss:.2f} perplexity={perplexity(loss):6.1f} bits per char={bits_per_char(loss, chars / tokens):.2f}")
```

```text
uniform over 8192 tokens: 8192
loss=1.325 perplexity=3.76
long tokens  loss per token=5.55 perplexity= 256.0 bits per char=2.00
short tokens loss per token=1.39 perplexity=   4.0 bits per char=2.00
```

النموذجان أعطيا النص الاحتمال نفسه، لكن الحيرة تختلف 64 ضعفًا بين التقطيعين. بتات الحرف متساوية، وهذا هو الصحيح. والآن نموذجانا الحقيقيان:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained models and a graphics card -->
```python
import numpy as np
from pathlib import Path
from labs.llm.evaluate import bits_per_char, perplexity
from labs.llm.report import language_losses, load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
chars = {}
for lang in ("ar", "en"):
    ids = np.fromfile(data / f"valid_{lang}.bin", dtype=np.uint16)
    chars[lang] = len(tok.decode(ids.tolist())) / len(ids)
print("characters per token:", {k: round(v, 2) for k, v in chars.items()})
for size in ("1m", "10m"):
    model, _ = load(f"runs/{size}/best.pt", "cuda")
    for lang, loss in language_losses(model, data, "cuda").items():
        print(f"{size:3} {lang}: loss={loss:.3f} perplexity={perplexity(loss):6.1f} bits per char={bits_per_char(loss, chars[lang]):.2f}")
```

```text
characters per token: {'ar': 3.0, 'en': 3.29}
1m  ar: loss=5.104 perplexity= 164.7 bits per char=2.45
1m  en: loss=4.230 perplexity=  68.7 bits per char=1.85
10m ar: loss=3.941 perplexity=  51.5 bits per char=1.89
10m en: loss=3.064 perplexity=  21.4 bits per char=1.34
```

نموذج العشرة ملايين خفّض الحيرة إلى نحو الثلث في اللغتين. وبتات الحرف تبين أن العربية أصعب عليه حتى بعد إزالة أثر التقطيع، وهذا متوقع: نصها في التدريب أقل من ثلث الإنجليزية. للمقارنة: أفضل النماذج الكبيرة تصل إلى أقل من بت واحد لكل حرف في الإنجليزية.

## أخطاء شائعة

- **مقارنة الحيرة بين tokenizers مختلفة.** استخدم بتات الحرف.
- **الخلط بين ln وlog2.** الخسارة في PyTorch باللوغاريتم الطبيعي.
- **حساب الحيرة على كل الرموز مع الحشو.** يجب استبعاد الحشو.
- **حيرة منخفضة جدًا على نص التحقق.** غالبًا تسرب من التدريب.
- **الحكم على قدرة المهام من الحيرة وحدها.**

## تمارين

**1.** خسارة 3.06 على الإنجليزية و3.29 حرفًا لكل رمز. احسب الحيرة وبتات الحرف.

<details>
<summary>الحل</summary>

الحيرة $e^{3.06} = 21.3$. البتات $3.06 / 0.693 / 3.29 = 1.34$ بت لكل حرف.

</details>

**2.** ما حيرة نموذج يعطي الرمز الصحيح دائمًا احتمال 1؟

<details>
<summary>الحل</summary>

الخسارة صفر، والحيرة $e^0 = 1$: لا تردد إطلاقًا. هذا الحد الأدنى.

</details>

**3.** نموذج A حيرته 20 بمفردات 32 ألفًا، ونموذج B حيرته 12 بمفردات 8 آلاف. أيهما أفضل؟

<details>
<summary>الحل</summary>

لا يمكن الحكم. احسب بتات الحرف لكل منهما على النص نفسه.

</details>

## الخلاصة

- الحيرة $e^L$: عدد الخيارات المتساوية التي يتردد بينها النموذج.
- لا تقارن الحيرة إلا مع tokenizer واحد ونص واحد.
- بتات الحرف $= L / \ln 2 /$ أحرف الرمز، ولا تعتمد على التقطيع.
- نموذجنا: 1.89 بت لكل حرف عربي و1.34 للإنجليزي.

## المراجع

1. Jurafsky & Martin، [Speech and Language Processing, chapter 3: N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/)
2. Gao et al. (2020)، [The Pile: An 800GB Dataset of Diverse Text](https://arxiv.org/abs/2101.00027)
3. Delétang et al. (2023)، [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/18-evaluation/02-perplexity.md) · [السابق: لماذا التقييم أهم من التدريب؟](../18-evaluation/01-why-evaluate.md) · [التالي: المعايير وكيف تخدعك](../18-evaluation/03-benchmarks.md)
<!-- /nav -->
