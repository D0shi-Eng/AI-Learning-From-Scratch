<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/05-qlora.md) · [السابق: LoRA من الصفر](../17-fine-tuning/04-lora.md) · [التالي: DPO: الضبط بالتفضيلات](../17-fine-tuning/06-dpo.md)
<!-- /nav -->

# QLoRA

## ماذا ستتعلم

- تكميم الأوزان إلى 4 بتات بنوع NF4.
- لماذا تناسب مستويات NF4 الأوزان أكثر من المستويات المتساوية.
- QLoRA: أساس مكمّم مجمد مع LoRA بدقة كاملة.

## المشكلة

LoRA توفر ذاكرة التدرجات والمحسّن، لكن الأوزان الأصلية تبقى بـ16 بت. نموذج بسبعين مليار معامل يحتاج إلى 140 جيجابايت لأوزانه وحدها. QLoRA تحفظ الأوزان المجمدة بـ4 بتات، أي ربع الحجم، وتدرب LoRA فوقها. بهذا ضبطت ورقة QLoRA نموذجًا بخمسة وستين مليار معامل على بطاقة واحدة بـ48 جيجابايت.

## مثال من الحياة

صورة كبيرة تحفظها بعدد ألوان قليل: 16 لونًا فقط. لو اخترت الألوان الستة عشر متباعدة بالتساوي على الطيف، لضاعت تفاصيل الوجوه لأن أغلب البكسلات في درجات البشرة. الأذكى أن تختار ألوانًا أكثر حيث توجد أغلب البكسلات. NF4 تفعل هذا مع الأوزان.

## الفكرة بالرسم

```mermaid
flowchart TB
    W["كتلة من 64 وزنًا"] --> S["اقسم على أكبرها: المقياس"]
    S --> N["أقرب مستوى من 16 مستوى NF4"]
    N --> C["4 بت لكل وزن + مقياس للكتلة"]
    C -->|"عند الاستخدام"| D["فك: المستوى × المقياس"]
```

## الشرح

**التكميم بالكتل.** نقسم الأوزان إلى كتل من 64، ونقسم كل كتلة على أكبر قيمة مطلقة فيها، فتصبح كل الأرقام بين $-1$ و$1$. ثم نستبدل بكل رقم أقرب مستوى من 16 مستوى، ونحفظ رقم المستوى بـ4 بتات، ونحفظ المقياس مرة واحدة لكل كتلة. الكتل الصغيرة تمنع وزنًا كبيرًا واحدًا من إفساد دقة الملايين.

**لماذا NF4؟** أوزان الشبكات موزعة تقريبًا توزيعًا طبيعيًا: أغلبها قريب من الصفر وقليل منها كبير. المستويات المتساوية تضيع كثيرًا منها على الأطراف حيث الأوزان قليلة. NF4 يضع المستويات بحيث يقع في كل مجال بينها العدد نفسه تقريبًا من الأوزان، أي أنها كثيفة قرب الصفر ومتباعدة عند الأطراف. والصفر نفسه مستوى، لأن أوزانًا كثيرة صغيرة جدًا.

**QLoRA.** نحول الطبقات المستهدفة إلى طبقات 4 بت مجمدة، ونضع فوقها LoRA بدقة كاملة. في المرور الأمامي نفك الأوزان إلى 16 بت، ونضرب، ثم نتخلص من النسخة المفكوكة. التدرجات تمر عبر الأساس إلى LoRA، لكن الأساس لا يتغير. والدمج بعد ذلك يحتاج إلى فك الأساس أولًا، فالنموذج المدموج يعود إلى الدقة الكاملة.

**في نموذجنا.** كممنا طبقات الانتباه فقط، كي نرى الفكرة بوضوح. في التطبيقات الحقيقية تُكمّم كل الطبقات الخطية، وتُستخدم مكتبة مثل bitsandbytes تنفذ الفك داخل نواة سريعة على البطاقة. نسختنا تفك المصفوفة كاملة في كل مرور، فهي أبطأ، لكنها تبين كل خطوة.

## احسبها بيدك

كتلة فيها الأوزان $[0.02, -0.10, 0.05, 0.40]$. المقياس 0.40، والأرقام بعد القسمة $[0.05, -0.25, 0.125, 1.0]$. أقرب مستويات NF4: $0.0796$، و$-0.2844$، و$0.1609$، و$1.0$. بعد الفك: $[0.032, -0.114, 0.064, 0.40]$. الخطأ الأكبر 0.014. والحجم: 4 أوزان × 4 بت = 16 بت، زائد مقياس واحد. وفي كتلة من 64 وزنًا يكلف المقياس بـ32 بت نصف بت إضافيًا لكل وزن.

## جرّبها بالكود

```python
import torch
from labs.llm.finetune import NF4, dequantize, quantize

block = torch.tensor([0.02, -0.10, 0.05, 0.40])
codes, scale = quantize(block, block=4)
print("codes:", codes.tolist(), "decoded:", dequantize(codes, scale, block.shape).round(decimals=3).tolist())

torch.manual_seed(0)
weights = torch.randn(320, 960) * 0.02
uniform = torch.linspace(-1, 1, 16)
for name, levels in (("NF4", NF4), ("uniform", uniform)):
    codes, scale = quantize(weights, levels, block=64)
    error = (dequantize(codes, scale, weights.shape, levels) - weights).pow(2).mean().sqrt() / weights.std()
    print(f"{name:8} relative error={error:.3f}")
bits = 32 * weights.numel()
print(f"float32={bits / 8e6:.2f} MB  4-bit with scales={(4 * weights.numel() + 32 * weights.numel() / 64) / 8e6:.2f} MB")
```

```text
codes: [[8, 4, 9, 15]] decoded: [0.03200000151991844, -0.11400000005960464, 0.06400000303983688, 0.4000000059604645]
NF4      relative error=0.092
uniform  relative error=0.101
float32=1.23 MB  4-bit with scales=0.17 MB
```

خطأ NF4 أقل بوضوح من المستويات المتساوية بالبتات نفسها، والحجم أقل من سُبع حجم `float32`. والآن على نموذجنا الحقيقي: نقيس خطأ التكميم في أوزانه الفعلية، ثم ندرب QLoRA ونقارن.

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and a graphics card -->
```python
import copy, torch
from pathlib import Path
from labs.llm.finetune import Linear4bit, accuracy, add_lora, task_data, to_4bit, tune
from labs.llm.report import load, language_losses, tokenizer_of

data = Path("datasets/tokens")
tok = tokenizer_of(data)
train, test = task_data(tok, data)
base, _ = load("runs/10m/best.pt", "cuda")
model = to_4bit(copy.deepcopy(base))
layers = [m for m in model.modules() if isinstance(m, Linear4bit)]
before = sum(m.shape.numel() * 4 for m in layers)
after = sum(m.codes.numel() * 0.5 + m.scale.numel() * 4 for m in layers)
print(f"attention weights: float32={before / 1e6:.2f} MB 4-bit={after / 1e6:.2f} MB")
print("pre-training loss  original:", language_losses(base, data, "cuda"), " 4-bit:", language_losses(model, data, "cuda"))
torch.manual_seed(0)
tune(model, add_lora(model), train, tok, lr=1e-3, device="cuda")
print(f"QLoRA accuracy: {accuracy(model, tok, test, 'cuda'):.3f}")
```

```text
attention weights: float32=9.83 MB 4-bit=1.38 MB
pre-training loss  original: {'ar': 3.941, 'en': 3.064}  4-bit: {'ar': 3.949, 'en': 3.072}
QLoRA accuracy: 0.853
```

الأوزان المكممة نحو ثُمن حجمها الأصلي. لاحظ أن `codes` عندنا محفوظة بايتًا لكل رمز للتبسيط، فحسبنا نصف بايت كما في التخزين الحقيقي. والتكميم وحده رفع خسارة النموذج قليلًا فقط، ثم وصلت QLoRA إلى دقة قريبة من LoRA بدقة كاملة.

## أخطاء شائعة

- **كتلة واحدة للمصفوفة كلها.** وزن كبير واحد يجعل أغلب الأوزان صفرًا بعد التكميم.
- **تدريب الأساس المكمم.** لا يمكن تحديث أرقام 4 بت بتدرجات صغيرة. الأساس يبقى مجمدًا.
- **دمج LoRA في الأساس المكمم ثم تكميمه من جديد.** يضيع جزء من التعديل. ادمج في نسخة بدقة كاملة.
- **مقارنة السرعة.** نسختنا التعليمية أبطأ، والمكتبات الحقيقية تفك داخل نواة سريعة.
- **نسيان حجم المقاييس.** نصف بت لكل وزن مع كتل من 64.

## تمارين

**1.** نموذج بسبعة مليارات معامل. كم ذاكرة لأوزانه بـ16 بت وبـNF4 مع مقاييس كتل 64؟

<details>
<summary>الحل</summary>

14 جيجابايت بـ16 بت. وبـNF4: $7 \times 10^9 \times 4.5 / 8 = 3.9$ جيجابايت.

</details>

**2.** كمّم يدويًا الرقم $-0.6$ بعد القسمة على المقياس. ما أقرب مستوى NF4؟

<details>
<summary>الحل</summary>

المستويات القريبة $-0.6962$ و$-0.5251$. المسافتان 0.096 و0.075، فالأقرب $-0.5251$.

</details>

**3.** لماذا ترفع الكتل الأصغر الدقة؟ وما ثمنها؟

<details>
<summary>الحل</summary>

كل كتلة لها مقياس يناسب أوزانها، فلا تتأثر بوزن كبير في مكان آخر. الثمن مقاييس أكثر: كتل من 32 تكلف بتًا إضافيًا لكل وزن بدل نصف بت.

</details>

## الخلاصة

- التكميم بالكتل: مقياس لكل 64 وزنًا، ورقم مستوى بـ4 بتات لكل وزن.
- مستويات NF4 كثيفة قرب الصفر، فخطؤها أقل مع الأوزان الطبيعية التوزيع.
- QLoRA: أساس 4 بت مجمد، وLoRA بدقة كاملة فوقه.
- في نموذجنا: ثُمن الحجم وزيادة صغيرة في الخسارة ودقة قريبة من LoRA.

## المراجع

1. Dettmers et al. (2023)، [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
2. Dettmers et al. (2022)، [LLM.int8()](https://arxiv.org/abs/2208.07339)
3. Hugging Face، [bitsandbytes](https://huggingface.co/docs/bitsandbytes/index)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/17-fine-tuning/05-qlora.md) · [السابق: LoRA من الصفر](../17-fine-tuning/04-lora.md) · [التالي: DPO: الضبط بالتفضيلات](../17-fine-tuning/06-dpo.md)
<!-- /nav -->
