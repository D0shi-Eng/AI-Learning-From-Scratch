<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/04-lora.md) · [السابق: SFT: الضبط بالتعليمات](../17-fine-tuning/03-sft.md) · [التالي: QLoRA](../17-fine-tuning/05-qlora.md)
<!-- /nav -->

# LoRA من الصفر

## ماذا ستتعلم

- فكرة LoRA: تعديل منخفض الرتبة يضاف إلى طبقة مجمدة.
- كتابة طبقة LoRA من الصفر، ودمجها بعد التدريب.
- مقارنة LoRA بالضبط الكامل بعدة بذور.

## المشكلة

الضبط الكامل يدرب كل الأوزان. في نموذجنا هذا سهل، لكن في نموذج بسبعة مليارات معامل يحتاج إلى أكثر من 100 جيجابايت للأوزان والتدرجات والمحسّن، ويحفظ نسخة كاملة من النموذج لكل مهمة. LoRA يدرب أقل من 1% من المعاملات، ويحفظ لكل مهمة ملفًا صغيرًا يضاف إلى النموذج الأصلي.

## مثال من الحياة

كتاب مطبوع لا تريد أن تعيد طباعته. تلصق عليه ملاحظات صغيرة تصحح فقرات معينة. الكتاب كما هو، والملاحظات خفيفة، ويمكن أن تصنع مجموعة ملاحظات لكل قارئ. وإذا أردت نسخة نهائية، تطبع الكتاب مرة واحدة مع الملاحظات مدمجة فيه.

## الفكرة بالرسم

```mermaid
flowchart TB
    X["x"] --> W["W مجمدة"]
    X --> A["A: من d إلى r"]
    A --> B["B: من r إلى d، يبدأ صفرًا"]
    W --> P["+"]
    B -->|"× α/r"| P
    P --> Y["y"]
```

## الشرح

**الفكرة.** بدل أن نغير مصفوفة الأوزان $W$ بحجم $d_{out} \times d_{in}$، نضيف إليها حاصل ضرب مصفوفتين صغيرتين: $W + BA$، حيث $A$ بحجم $r \times d_{in}$ و$B$ بحجم $d_{out} \times r$، و$r$ صغير مثل 8. فرضية LoRA أن التغيير الذي يحتاجه الضبط له رتبة منخفضة، أي أن اتجاهات قليلة تكفي لوصفه.

**البداية.** نبدأ $A$ بأرقام عشوائية صغيرة و$B$ بأصفار. فيكون $BA = 0$ في البداية، والنموذج يعطي النتائج نفسها تمامًا كما قبل الضبط. لو بدأنا الاثنين عشوائيًا لأفسدنا النموذج قبل أول خطوة.

**المقياس.** نضرب التعديل في $\alpha / r$. الغرض أن تغيير الرتبة لا يتطلب تغيير معدل التعلم: إذا ضاعفت $r$ تنقسم الإضافة على ضعفه. استخدمنا $r = 8$ و$\alpha = 16$.

**أين نضعه؟** وضعناه على طبقتي الانتباه في كل كتلة: `qkv` و`out`. هذا الاختيار الشائع في ورقة LoRA الأصلية. وتضعه نماذج كثيرة اليوم على كل الطبقات الخطية، بما فيها الشبكة الأمامية، فتتحسن النتائج قليلًا بمعاملات أكثر.

**معدل التعلم.** LoRA يحتاج إلى معدل أكبر من الضبط الكامل، لأن $B$ يبدأ من الصفر ويجب أن يكبر. استخدمنا 0.001، أي عشرة أضعاف معدل الضبط الكامل.

**الدمج.** بعد التدريب نحسب $W' = W + BA \cdot \alpha / r$ مرة واحدة، ونستبدل بالطبقة طبقة عادية. يصبح النموذج بالحجم والسرعة الأصليين تمامًا، بلا أي تكلفة إضافية عند الاستخدام.

## احسبها بيدك

طبقة `qkv` في نموذجنا: $d_{in} = 320$ و$d_{out} = 960$، فيها $307{,}200$ وزن. LoRA برتبة 8: $8 \times 320 + 960 \times 8 = 10{,}240$ معاملًا، أي 3.3%. وطبقة `out`: $8 \times 320 + 320 \times 8 = 5{,}120$. في ست كتل: $6 \times 15{,}360 = 92{,}160$ معاملًا، أي 0.9% من النموذج.

## جرّبها بالكود

```python
import torch
from torch import nn
from labs.llm.finetune import LoRALinear, add_lora
from labs.llm.model import GPT, SIZES

torch.manual_seed(0)
base = nn.Linear(320, 960)
lora = LoRALinear(base, rank=8, alpha=16)
x = torch.randn(4, 320)
print("same output at start:", torch.equal(lora(x), base(x)))
print("trainable:", sum(p.numel() for p in lora.parameters() if p.requires_grad), "of", sum(p.numel() for p in lora.parameters()))

# هدف بتغيير رتبته 2: هل تجده LoRA برتبة 8؟
change = torch.randn(960, 2) @ torch.randn(2, 320) * 0.05
optimizer = torch.optim.Adam([lora.A, lora.B], lr=1e-2)
for step in range(300):
    x = torch.randn(64, 320)
    loss = ((lora(x) - (base(x) + x @ change.T)) ** 2).mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step()
print(f"error after training: {loss.item():.6f}")
print("merged equals unmerged:", torch.allclose(lora.merged()(x), lora(x), atol=1e-5))

model = GPT(SIZES["10m"])
params = add_lora(model)
print(f"10M model: trainable={sum(p.numel() for p in params):,} share={sum(p.numel() for p in params) / model.count():.2%}")
```

```text
same output at start: True
trainable: 10240 of 318400
error after training: 0.000001
merged equals unmerged: True
10M model: trainable=92,160 share=0.90%
```

LoRA وجدت التغيير تقريبًا بالكامل لأن رتبته 2 فقط، أقل من 8. والطبقة المدموجة تعطي النتيجة نفسها. وفي النموذج الحقيقي: 92 ألف معامل قابلة للتدريب. لاحظ أن `count` تحسب الآن معاملات LoRA أيضًا، فالنسبة أقل من 1%. والآن المقارنة الحقيقية بثلاث بذور:

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, statistics, torch
from pathlib import Path
from labs.llm.finetune import accuracy, add_lora, task_data, tune
from labs.llm.report import load, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
base, _ = load("runs/10m/best.pt", "cuda")
results = {"full": [], "lora": []}
for seed in (0, 1, 2):
    for method in results:
        torch.manual_seed(seed)
        model = copy.deepcopy(base)
        params = list(model.parameters()) if method == "full" else add_lora(model)
        tune(model, params, train, tok, lr=1e-4 if method == "full" else 1e-3, device="cuda", seed=seed)
        results[method].append(accuracy(model, tok, test, "cuda"))
for method, values in results.items():
    print(f"{method}: {[round(v, 3) for v in values]} mean={statistics.mean(values):.3f} sd={statistics.stdev(values):.3f}")
```

```text
full: [0.837, 0.793, 0.82] mean=0.817 sd=0.022
lora: [0.837, 0.827, 0.8] mean=0.821 sd=0.019
```

الفرق بين الطريقتين أصغر من التذبذب بين البذور: لا نستطيع أن نقول إن إحداهما أفضل في هذه المهمة. لكن LoRA فعلت ذلك بأقل من 1% من المعاملات القابلة للتدريب. لو كتبنا متوسطي تشغيل واحد فقط لظننا أن إحداهما تتفوق، وهذا سبب تكرار البذور.

## أخطاء شائعة

- **بدء $B$ عشوائيًا.** النموذج يفسد قبل التدريب.
- **معدل تعلم الضبط الكامل مع LoRA.** يتعلم ببطء شديد.
- **نسيان تجميد الأوزان الأصلية.** يصبح ضبطًا كاملًا بمعاملات إضافية.
- **الحكم من تشغيل واحد.**
- **نشر LoRA دون ذكر النموذج الأساسي ونسخته.** الملف لا يعمل إلا مع الأساس نفسه.

## تمارين

**1.** كم معاملًا تضيف LoRA برتبة 16 على طبقة $4096 \times 4096$؟ وما نسبتها؟

<details>
<summary>الحل</summary>

$16 \times 4096 \times 2 = 131{,}072$، أي 0.78% من $16.8$ مليون.

</details>

**2.** لماذا تبقى سرعة النموذج كما هي بعد الدمج؟

<details>
<summary>الحل</summary>

لأن $W + BA\alpha/r$ مصفوفة واحدة بحجم $W$ نفسه، فالحساب هو نفسه.

</details>

**3.** عندك عشر مهام لنموذج واحد. ما فائدة LoRA في الحفظ؟

<details>
<summary>الحل</summary>

نسخة واحدة من النموذج الأساسي وعشرة ملفات صغيرة، بدل عشر نسخ كاملة. ويمكن تبديل المهمة بتبديل الملف الصغير فقط.

</details>

## الخلاصة

- LoRA تضيف $BA\alpha/r$ إلى طبقة مجمدة، و$B$ يبدأ صفرًا.
- تدرب أقل من 1% من المعاملات بمعدل أكبر.
- الدمج يعيد النموذج إلى حجمه وسرعته الأصليين.
- في مهمتنا: دقة LoRA والضبط الكامل متساويتان ضمن التذبذب بين البذور.

## المراجع

1. Hu et al. (2021)، [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
2. Aghajanyan et al. (2020)، [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255)
3. Hugging Face، [PEFT](https://huggingface.co/docs/peft/index)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/04-lora.md) · [السابق: SFT: الضبط بالتعليمات](../17-fine-tuning/03-sft.md) · [التالي: QLoRA](../17-fine-tuning/05-qlora.md)
<!-- /nav -->
