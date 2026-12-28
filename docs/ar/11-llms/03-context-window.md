<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/03-context-window.md) · [السابق: Temperature وطرق أخذ العينات](../11-llms/02-sampling-and-temperature.md) · [التالي: KV Cache](../11-llms/04-kv-cache.md)
<!-- /nav -->

# نافذة السياق

## ماذا ستتعلم

- ما هي نافذة السياق، ولماذا لها حد.
- ماذا يحدث حين يطول النص أكثر من النافذة، وطرق التعامل معه.
- قياس: كيف تقل خسارة نموذجنا كلما رأى سياقًا أطول.

## المشكلة

النموذج لا يتذكر شيئًا بين استدعاء وآخر. كل ما «يعرفه» عن المحادثة هو النص الذي يُعطى له الآن: تعليمات النظام، والرسائل السابقة، والملفات، والسؤال الأخير. كل هذا يجب أن يتسع في نافذة سياق محددة بعدد من الرموز. نموذجنا 256 رمزًا، والنماذج التجارية من آلاف إلى ملايين. ما يخرج من النافذة لا وجود له بالنسبة للنموذج.

## مثال من الحياة

محادثة هاتفية مع شخص لا يملك ذاكرة طويلة، لكنه يقرأ نصًا مكتوبًا للمكالمة كلها قبل كل رد. لو كانت ورقته تتسع لصفحتين، وطالت المكالمة إلى عشر صفحات، فعليك أن تقرر: تكتب له آخر صفحتين فقط، أم ملخصًا للكل، أم أهم المقاطع.

## الفكرة بالرسم

```mermaid
flowchart RL
    D["نص طويل: 10,000 رمز"] --> W1["قص: آخر 256 رمزًا"]
    D --> W2["تلخيص الأقدم"]
    D --> W3["استرجاع المقاطع المهمة RAG"]
    W1 --> M["النموذج: نافذة 256"]
    W2 --> M
    W3 --> M
```

## الشرح

**لماذا الحد؟** ثلاثة أسباب. الأول: كلفة الانتباه تكبر بمربع الطول، كما قسنا في الوحدة 10. الثاني: ذاكرة KV cache تكبر خطيًا مع الطول، وتصير أكبر من النموذج نفسه في السياقات الطويلة. الثالث: النموذج لم يُدرب إلا على نوافذ بطول معين، والمواضع الأبعد لم يرها؛ في نموذجنا بمواضع متعلمة، الموضع 257 ليس له تضمين أصلًا.

**السياق يساعد.** كلما رأى النموذج نصًا أكثر قبل الرمز، صار تنبؤه أدق: يعرف الموضوع، والأسماء المذكورة، والأسلوب. الرمز الأول في النافذة يُتنبأ به بلا أي سياق، فخسارته عالية. سنقيس هذا مباشرة على نموذجنا.

**حين يطول النص.** الطريقة الأبسط القص: نحتفظ بالأحدث ونرمي الأقدم، وهذا ما يفعله `model.generate` في نموذجنا بـ`tokens[:, -context:]`. لكن التعليمات المهمة في البداية قد تضيع. البدائل: تلخيص الأجزاء القديمة، أو استرجاع المقاطع ذات الصلة فقط (RAG، في الوحدة 21). وحتى في النماذج ذات السياق الطويل جدًا، القدرة على استعمال المعلومات في الوسط أضعف من البداية والنهاية.

## احسبها بيدك

نافذة 8192 رمزًا. تعليمات النظام 500 رمز، ومستند 6000 رمز، والسؤال 100 رمز. يبقى $8192 - 6600 = 1592$ رمزًا للجواب. بمتوسط 1.96 رمز للكلمة العربية في tokenizer نموذجنا، هذا نحو 800 كلمة. ولو كان المستند 9000 رمز، فلا يتسع أصلًا، ويجب قصه أو تلخيصه أو استرجاع أجزائه.

## جرّبها بالكود

```python
import torch
from labs.llm.model import GPT, Config

torch.manual_seed(0)
model = GPT(Config(vocab=100, context=16, width=32, layers=2, heads=2)).eval()
print("context:", model.config.context, "positions table:", tuple(model.positions.weight.shape))
try:
    model(torch.randint(0, 100, (1, 20)))
    print("20 tokens accepted")
except IndexError:
    print("20 tokens in a 16-token model: IndexError, position 16 has no embedding")

long_prompt = torch.randint(0, 100, (1, 40))
out = model.generate(long_prompt, 5, temperature=0)
print("generate() keeps only the last 16 tokens, so 40 + 5 tokens work:", tuple(out.shape))
early_change = long_prompt.clone()
early_change[0, 0] = (early_change[0, 0] + 1) % 100
print("changing token 0 of 40 changes nothing (it fell out of the window):",
      torch.equal(model.generate(early_change, 5, temperature=0)[0, -5:], out[0, -5:]))

def budget(window, system, document, question):
    left = window - system - document - question
    return f"{left} tokens left for the answer" if left > 0 else f"does not fit, {-left} tokens over"
print("8192 window:", budget(8192, 500, 6000, 100))
print("8192 window, longer document:", budget(8192, 500, 9000, 100))
```

```text
context: 16 positions table: (16, 32)
20 tokens in a 16-token model: IndexError, position 16 has no embedding
generate() keeps only the last 16 tokens, so 40 + 5 tokens work: (1, 45)
changing token 0 of 40 changes nothing (it fell out of the window): True
8192 window: 1592 tokens left for the answer
8192 window, longer document: does not fit, 1408 tokens over
```

النموذج بسياق 16 يرفض 20 رمزًا لأن جدول المواضع ينتهي عند 15، و`generate` يتفادى ذلك بقص النص، فتغيير الرمز الأول من أربعين لم يغير شيئًا: سقط من النافذة. والآن القياس على نموذج العشرة ملايين: نأخذ 64 نافذة من بيانات التحقق بطول 256، ونحسب متوسط الخسارة حسب موضع الرمز في النافذة.

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and the token files on the author's machine -->
```python
import numpy as np
from labs.llm.report import load

llm, _ = load("runs/10m/best.pt", "cpu")
valid = np.fromfile("datasets/tokens/valid.bin", dtype=np.uint16)
windows = torch.from_numpy(np.stack([valid[s:s + 257] for s in range(0, 64_000, 1000)]).astype(np.int64))
with torch.no_grad():
    logits = llm(windows[:, :-1])
    loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), windows[:, 1:], reduction="none").mean(0)
for start, end in ((0, 1), (1, 2), (2, 4), (4, 16), (16, 64), (64, 256)):
    print(f"tokens seen before: {start:3}-{end - 1:3}  mean loss {loss[start:end].mean():.2f}")
```

```text
tokens seen before:   0-  0  mean loss 5.52
tokens seen before:   1-  1  mean loss 5.34
tokens seen before:   2-  3  mean loss 4.69
tokens seen before:   4- 15  mean loss 4.27
tokens seen before:  16- 63  mean loss 3.97
tokens seen before:  64-255  mean loss 3.86
```

الرمز الأول في النافذة، بلا أي سياق، خسارته أعلى من 5.5، أي أن النموذج يختار كأنه بين نحو 250 رمزًا. بعد 64 رمزًا من السياق تنزل الخسارة إلى أقل من 3.9، كأنه بين 50 رمزًا. والتحسن يتباطأ: أول أربعة رموز تعطي أكبر فائدة، وبعد ذلك يأتي التحسن ببطء. لهذا السبب يقيم الباحثون النماذج على نوافذ كاملة، ولهذا يساعد السياق الطويل.

## أخطاء شائعة

- **وضع تعليمات مهمة في بداية محادثة طويلة ثم قصها.** أعد وضعها أو لخصها.
- **ظن أن النموذج يتذكر المحادثات السابقة.** الذاكرة هي ما يُرسل في النافذة.
- **حساب الحد بالكلمات.** الحد بالرموز، والعربية تكلف رموزًا أكثر.
- **ملء النافذة كلها بالمدخل.** الجواب يحتاج إلى رموز أيضًا داخل النافذة نفسها.
- **ظن أن السياق الأطول دائمًا أفضل.** المعلومات في الوسط تُستعمل أضعف، والكلفة أعلى.

## تمارين

**1.** نافذة 4096، وتعليمات 300، وسؤال 50، ونريد 1000 رمز للجواب. ما أكبر مستند يتسع؟

<details>
<summary>الحل</summary>

$4096 - 300 - 50 - 1000 = 2746$ رمزًا.

</details>

**2.** خسارة 5.5 تعادل التخمين بين كم رمزًا؟

<details>
<summary>الحل</summary>

$e^{5.5} \approx 245$ رمزًا.

</details>

**3.** لماذا قص الأقدم أفضل غالبًا من قص الأحدث؟

<details>
<summary>الحل</summary>

لأن الرموز القريبة من السؤال أكثر صلة به، ولأن الجواب يكمل آخر النص.

</details>

## الخلاصة

- النافذة هي كل ما يراه النموذج، ولها حد بالرموز.
- الحد سببه كلفة الانتباه وذاكرة KV والتدريب على طول معين.
- حين يطول النص: القص، أو التلخيص، أو الاسترجاع.
- قسنا: الخسارة تنزل من 5.5 بلا سياق إلى أقل من 3.9 بعد 64 رمزًا.

## المراجع

1. Liu et al. (2023)، [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)
2. Peng et al. (2023)، [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)
3. Lewis et al. (2020)، [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/11-llms/03-context-window.md) · [السابق: Temperature وطرق أخذ العينات](../11-llms/02-sampling-and-temperature.md) · [التالي: KV Cache](../11-llms/04-kv-cache.md)
<!-- /nav -->
