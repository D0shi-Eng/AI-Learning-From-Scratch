<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/09-speculative-decoding.md) · [السابق: الهلوسة](../11-llms/08-hallucinations.md) · [التالي: كيف تختار نموذجًا؟](../11-llms/10-choosing-a-model.md)
<!-- /nav -->

# التوليد التخميني

## ماذا ستتعلم

- لماذا يبقى التوليد بطيئًا حتى على بطاقة سريعة.
- التوليد التخميني: نموذج صغير يقترح، والكبير يتحقق دفعة واحدة.
- لماذا يعطي النتيجة نفسها بالضبط، وقياس حقيقي بنموذجينا.

## المشكلة

كل رمز يحتاج مرورًا كاملًا عبر النموذج الكبير، والمرور الواحد محدود بقراءة الأوزان من الذاكرة لا بالحساب. والطريف أن التحقق من خمسة رموز دفعة واحدة يكلف تقريبًا ما يكلفه توليد رمز واحد، لأن الأوزان تُقرأ مرة واحدة في الحالتين. لو كان لدينا تخمين جيد للرموز الخمسة التالية، لتحققنا منها في مرور واحد.

## مثال من الحياة

مدير مشغول يراجع رسائل يكتبها مساعد. المساعد يكتب مسودة سريعة، والمدير يقرؤها كلها مرة واحدة: يوافق على الجمل الصحيحة حتى أول خطأ، ويصحح ذلك الموضع، ويكمل المساعد من هناك. المدير لا يكتب شيئًا من الصفر، لكن كل رسالة تخرج كما لو كتبها بنفسه.

## الفكرة بالرسم

```mermaid
flowchart TB
    D["الصغير يقترح k رموز"] --> V["الكبير يمر مرة واحدة على النص + المسودة"]
    V --> C{"أين أول اختلاف؟"}
    C --> A["اقبل ما قبله، وخذ رمز الكبير مكانه"]
    A --> D
```

## الشرح

**الفكرة.** نموذج صغير سريع (المسودة) يولد $k$ رموز بالطريقة العادية. ثم يمر النموذج الكبير مرة واحدة على النص مع الرموز المقترحة، فيعطي تنبؤه لكل موضع منها في الوقت نفسه. نقارن: نقبل الرموز المقترحة ما دامت تطابق اختيار الكبير، وعند أول اختلاف نأخذ رمز الكبير ونتوقف. في أسوأ حالة نكسب رمزًا واحدًا من الكبير كالعادة، وفي أفضلها $k + 1$.

**لماذا النتيجة نفسها؟** في التوليد الجشع، كل رمز مقبول هو بالضبط ما كان الكبير سيختاره، لأننا قارناه بتنبؤ الكبير في ذلك الموضع. فالنص النهائي مطابق حرفيًا لتوليد الكبير وحده. ومع أخذ العينات توجد قاعدة قبول احتمالية تضمن التوزيع نفسه أيضًا.

**متى ينفع؟** الربح يعتمد على نسبة القبول $\alpha$: كم مرة يطابق الصغير الكبير. النص المتوقع، كالكود المكرر، يعطي قبولًا عاليًا. ويعتمد أيضًا على أن يكون الصغير أرخص بكثير فعلًا. على البطاقة مع نموذج كبير يعمل بحدود الذاكرة، الربح مرتان إلى ثلاث عادة. وعلى المعالج مع نماذج صغيرة جدًا، الربح أقل لأن الكلفة الثابتة لكل استدعاء تهيمن.

## احسبها بيدك

إذا كان احتمال قبول كل رمز مستقلًا $\alpha$، فعدد الرموز المتوقع لكل مرور للكبير هو $(1 - \alpha^{k+1}) / (1 - \alpha)$. مع $\alpha = 0.8$ و$k = 4$: $(1 - 0.8^5) / 0.2 = (1 - 0.328) / 0.2 = 3.36$ رمز لكل مرور بدل رمز واحد. ومع $\alpha = 0.4$: $(1 - 0.4^5) / 0.6 = 1.66$.

## جرّبها بالكود

```python
import torch
from labs.llm.model import GPT, Config

@torch.no_grad()
def speculative(target, draft, tokens, steps, k):
    goal, passes, accepted, proposed = tokens.shape[1] + steps, 0, 0, 0
    while tokens.shape[1] < goal:
        guess = tokens
        for _ in range(k):                                        # الصغير يقترح k رموز
            guess = torch.cat([guess, draft(guess)[:, -1:].argmax(-1)], 1)
        choice = target(guess)[0, -(k + 1):].argmax(-1)           # مرور واحد للكبير على كل المواضع
        passes += 1
        drafted = guess[0, tokens.shape[1]:]
        n = 0
        while n < k and drafted[n] == choice[n]:
            n += 1
        accepted, proposed = accepted + n, proposed + k
        tokens = torch.cat([tokens, drafted[None, :n], choice[None, n:n + 1]], 1)
    return tokens[:, :goal], passes, accepted / proposed

torch.manual_seed(0)
target = GPT(Config(vocab=64, context=128, width=64, layers=3, heads=4)).eval()
draft = GPT(Config(vocab=64, context=128, width=16, layers=1, heads=2)).eval()
prompt = torch.randint(0, 64, (1, 8))
with torch.no_grad():
    plain = target.generate(prompt, 40, temperature=0)
out, passes, rate = speculative(target, draft, prompt, 40, 4)
print("identical to the large model alone:", torch.equal(out, plain))
print(f"untrained draft: acceptance {rate:.0%}, large-model passes {passes} for 40 tokens")
out, passes, rate = speculative(target, target, prompt, 40, 4)
print(f"perfect draft (the model itself): acceptance {rate:.0%}, passes {passes} for 40 tokens")

expected = lambda alpha, k: (1 - alpha ** (k + 1)) / (1 - alpha)
for alpha in (0.4, 0.6, 0.8, 0.9):
    print(f"acceptance {alpha}: expected tokens per pass with k=4: {expected(alpha, 4):.2f}")
```

```text
identical to the large model alone: True
untrained draft: acceptance 9%, large-model passes 30 for 40 tokens
perfect draft (the model itself): acceptance 100%, passes 8 for 40 tokens
acceptance 0.4: expected tokens per pass with k=4: 1.65
acceptance 0.6: expected tokens per pass with k=4: 2.31
acceptance 0.8: expected tokens per pass with k=4: 3.36
acceptance 0.9: expected tokens per pass with k=4: 4.10
```

النتيجة مطابقة حرفيًا للنموذج الكبير وحده حتى مع مسودة عشوائية لا تقبل منها شيئًا تقريبًا: في هذه الحالة يكلف التخمين فقط ولا يضر الصحة. ومع مسودة مثالية، يكفي مرور واحد لكل خمسة رموز. والآن الحالة الحقيقية: نموذجنا ذو المليون معامل يقترح، ونموذج العشرة ملايين يتحقق، على المعالج:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained models on the author's machine -->
```python
import time
from pathlib import Path
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
large, _ = load("runs/10m/best.pt", "cpu")
small, _ = load("runs/1m/best.pt", "cpu")
prompt = torch.tensor([tokenizer.encode("The history of the city")])
start = time.perf_counter()
with torch.no_grad():
    plain = large.generate(prompt, 64, temperature=0)
alone = time.perf_counter() - start
for k in (2, 4, 6):
    start = time.perf_counter()
    out, passes, rate = speculative(large, small, prompt, 64, k)
    took = time.perf_counter() - start
    print(f"k={k}: identical {torch.equal(out, plain)}, acceptance {rate:.0%}, large passes {passes} instead of 64, speed-up {alone / took:.2f}x")
```

```text
k=2: identical True, acceptance 43%, large passes 35 instead of 64, speed-up 1.14x
k=4: identical True, acceptance 28%, large passes 31 instead of 64, speed-up 0.83x
k=6: identical True, acceptance 23%, large passes 28 instead of 64, speed-up 0.70x
```

النص مطابق في كل الحالات. نموذج المليون يطابق نموذج العشرة ملايين في نحو 40% من الرموز المقترحة حين $k = 2$، فينخفض عدد مرورات الكبير من 64 إلى نحو النصف. لكن الزمن الفعلي تحسن قليلًا فقط عند $k = 2$، وصار أبطأ من النموذج وحده عند $k = 4$ و6، لأن نموذجينا صغيران جدًا على المعالج، فكلفة الاستدعاء الثابتة تجعل الصغير ليس أرخص بعشر مرات حقًا. ومع $k$ أكبر، تنخفض نسبة القبول لأن الخطأ يتراكم في المسودة، فتضيع الرموز المقترحة. على نماذج حقيقية بمليارات المعاملات على البطاقة، الصورة أفضل بكثير.

## أخطاء شائعة

- **مسودة بـtokenizer مختلف.** المقارنة رمزًا برمز تتطلب المفردات نفسها.
- **مسودة ليست أرخص فعلًا.** الربح يختفي، كما رأينا على المعالج.
- **$k$ كبير جدًا.** القبول ينخفض والمسودة تهدر حسابًا.
- **ظن أن التوليد التخميني يغير الجودة.** المخرج مطابق للنموذج الكبير.
- **قبول المسودة بعد أول اختلاف.** كل ما بعد الاختلاف بُني على رمز خاطئ.

## تمارين

**1.** احسب الرموز المتوقعة لكل مرور مع $\alpha = 0.5$ و$k = 3$.

<details>
<summary>الحل</summary>

$(1 - 0.5^4) / 0.5 = 0.9375 / 0.5 = 1.875$.

</details>

**2.** المسودة اقترحت 4 رموز، وتنبؤات الكبير تطابق الأول والثاني وتختلف في الثالث. كم رمزًا نضيف؟

<details>
<summary>الحل</summary>

ثلاثة: الاثنان المقبولان، ورمز الكبير في الموضع الثالث.

</details>

**3.** لماذا يكلف التحقق من 5 رموز قرابة توليد رمز واحد على البطاقة؟

<details>
<summary>الحل</summary>

لأن التوليد محدود بقراءة الأوزان، والأوزان تُقرأ مرة واحدة سواء عالجنا رمزًا أو خمسة.

</details>

## الخلاصة

- التوليد محدود بقراءة الأوزان، والتحقق من عدة رموز يكلف قرابة رمز واحد.
- المسودة تقترح، والكبير يقبل حتى أول اختلاف.
- المخرج مطابق حرفيًا، وتحققنا من ذلك.
- قسنا قبولًا نحو 40% ومرورات أقل بالنصف، وربحًا زمنيًا صغيرًا أو خسارة على المعالج.

## المراجع

1. Leviathan, Kalman & Matias (2022)، [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
2. Chen et al. (2023)، [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
3. Cai et al. (2024)، [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/09-speculative-decoding.md) · [السابق: الهلوسة](../11-llms/08-hallucinations.md) · [التالي: كيف تختار نموذجًا؟](../11-llms/10-choosing-a-model.md)
<!-- /nav -->
