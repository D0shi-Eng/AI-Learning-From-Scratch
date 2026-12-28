<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/05-transformer-block.md) · [السابق: ترميز الموضع وRoPE](../10-transformers/04-positional-encoding.md) · [التالي: القناع السببي](../10-transformers/06-causal-masking.md)
<!-- /nav -->

# كتلة المحول كاملة

## ماذا ستتعلم

- مكونات كتلة المحول: الانتباه، وشبكة التغذية الأمامية، والاتصال المتبقي، والتطبيع.
- لماذا نضع التطبيع قبل كل جزء لا بعده.
- أين تذهب معاملات نموذج حقيقي، بالعد على نموذجنا.

## المشكلة

الانتباه وحده يمزج المعلومات بين المواضع، لكنه لا يعالج ما جمعه: هو متوسط موزون، أي عملية خطية تقريبًا. ونحتاج إلى تكديس عشرات الطبقات دون أن يتلاشى التدرج أو تنفجر القيم. كتلة المحول تجمع أربع أفكار رأيناها متفرقة في الوحدات السابقة في وحدة واحدة تتكرر.

## مثال من الحياة

اجتماع عمل: في الجزء الأول يتبادل الحاضرون المعلومات (الانتباه)، وفي الثاني يعود كل واحد إلى مكتبه ويفكر فيما سمع وحده (التغذية الأمامية). وكل واحد يحتفظ بملاحظاته الأصلية ويضيف إليها ما تعلمه، لا يمسحها (الاتصال المتبقي). وقبل كل جزء يرتب أوراقه (التطبيع).

## الفكرة بالرسم

```mermaid
flowchart TB
    X["x"] --> N1["LayerNorm"] --> A["انتباه متعدد الرؤوس"]
    A --> P1(("+"))
    X --> P1
    P1 --> N2["LayerNorm"] --> M["شبكة أمامية: 320 → 1280 → 320"]
    M --> P2(("+"))
    P1 --> P2
    P2 --> Y["إلى الكتلة التالية"]
```

## الشرح

**الانتباه ثم التفكير.** النصف الأول من الكتلة انتباه يجمع لكل موضع معلومات من مواضع أخرى. النصف الثاني شبكة تغذية أمامية تعمل على كل موضع منفردًا: طبقة خطية توسع العرض أربع مرات، ثم دالة تفعيل GELU، ثم طبقة تعيده. هنا تحدث المعالجة غير الخطية، وهنا يُعتقد أن كثيرًا من «المعرفة» تُخزن.

**الاتصال المتبقي.** كل جزء يضيف إلى مدخله لا يستبدله: $x \leftarrow x + f(x)$. هذا ما رأيناه في ResNet بالوحدة 08: التدرج يجد طريقًا مباشرًا عبر الجمع إلى أول طبقة، فيمكن تكديس عشرات الكتل. والنتيجة صورة جميلة: «تيار متبقٍ» يمر عبر النموذج، وكل كتلة تقرأ منه وتكتب فيه.

**التطبيع.** LayerNorm يجعل متجه كل موضع بمتوسط صفر وانحراف واحد، ثم يضربه في وزن ويضيف انحيازًا متعلمين. المحول الأصلي وضعه بعد الجمع، لكن النماذج الحديثة تضعه قبل كل جزء (Pre-LN)، فيبقى التيار المتبقي نفسه بلا تطبيع، ويصير التدريب أكثر استقرارًا دون الحاجة إلى إحماء طويل. ونموذجنا يفعل ذلك، ويضيف تطبيعًا أخيرًا قبل طبقة الإخراج. وبعض النماذج مثل Llama تستخدم RMSNorm الأبسط.

**التكرار.** النموذج كله: تضمين الرموز والمواضع، ثم الكتلة نفسها مكررة $L$ مرة بأوزان مختلفة، ثم تطبيع وطبقة إخراج بحجم المفردات. نموذجنا 6 كتل، وGPT-3 بـ96 كتلة. والشكل لا يتغير عبر الكتل: (دفعة، طول، عرض) يدخل ويخرج.

## احسبها بيدك

كتلة بعرض 320. الانتباه $410{,}880$ معاملًا كما حسبنا في الدرس 3. الشبكة الأمامية: $320 \times 1280 + 1280 = 410{,}880$، ثم $1280 \times 320 + 320 = 409{,}920$، والمجموع $820{,}800$. التطبيعان: $2 \times 2 \times 320 = 1{,}280$. الكتلة كلها $1{,}232{,}960$، وثلثاها في الشبكة الأمامية.

## جرّبها بالكود

```python
import torch
from labs.llm.model import GPT, SIZES, Block

torch.manual_seed(0)
config = SIZES["10m"]
block = Block(config).eval()
count = lambda module: sum(p.numel() for p in module.parameters())
print(f"block: attention {count(block.attention):,}, feed-forward {count(block.mlp):,}, norms {count(block.norm1) + count(block.norm2):,}, total {count(block):,}")

x = torch.randn(2, 16, config.width)
with torch.no_grad():
    y = block(x)
    normed = block.norm1(x)
print("shape in", tuple(x.shape), "shape out", tuple(y.shape))
print(f"after LayerNorm: mean {normed.mean(-1).abs().max():.3f}, std {normed.std(-1, unbiased=False).mean():.3f}")
print("residual: output stays close to input:", torch.nn.functional.cosine_similarity(x, y, dim=-1).mean().item() > 0.5)

model = GPT(config)
parts = {"token embedding": model.tokens, "position embedding": model.positions, "6 blocks": model.blocks}
total = count(model)
for name, part in parts.items():
    print(f"{name:18} {count(part):>10,}  {count(part) / total:5.1%}")
print(f"{'whole model':18} {total:>10,}  (output layer shares the token embedding: {model.head.weight is model.tokens.weight})")
```

```text
block: attention 410,880, feed-forward 820,800, norms 1,280, total 1,232,960
shape in (2, 16, 320) shape out (2, 16, 320)
after LayerNorm: mean 0.000, std 1.000
residual: output stays close to input: True
token embedding     2,621,440  26.0%
position embedding     81,920   0.8%
6 blocks            7,397,760  73.2%
whole model        10,101,760  (output layer shares the token embedding: True)
```

الكتلة تحفظ الشكل، والتطبيع يعطي متوسطًا صفرًا وانحرافًا واحدًا، والمخرج قريب من المدخل لأن الكتلة تضيف تعديلًا إلى التيار ولا تستبدله. وفي النموذج كله، الكتل الست تحمل أغلب المعاملات، وتضمين الرموز وحده نحو ربعها، وطبقة الإخراج تستعمل جدول التضمين نفسه فلا تضيف شيئًا.

## أخطاء شائعة

- **استبدال المدخل بدل الإضافة إليه.** يختفي الاتصال المتبقي ويصعب تدريب العمق.
- **التطبيع بعد الجمع في نموذج عميق دون إحماء.** يجعل التدريب غير مستقر.
- **نسيان التطبيع الأخير قبل الإخراج في Pre-LN.** التيار المتبقي يكبر عبر الطبقات.
- **ظن أن الانتباه يحمل أغلب المعاملات.** الشبكة الأمامية ضعفه.
- **دالة تفعيل بين طبقتي الانتباه.** لا يوجد؛ اللاخطية في الشبكة الأمامية وsoftmax.

## تمارين

**1.** كم معاملًا في كتلة بعرض 768 مع توسيع 4 مرات، بتجاهل الانحيازات والتطبيع؟

<details>
<summary>الحل</summary>

الانتباه $4 \times 768^2 = 2{,}359{,}296$، والشبكة الأمامية $2 \times 4 \times 768^2 = 4{,}718{,}592$، والمجموع نحو 7.1 مليون.

</details>

**2.** لماذا لا يتغير شكل المصفوفة عبر الكتل؟

<details>
<summary>الحل</summary>

لأن الاتصال المتبقي يجمع المخرج مع المدخل، والجمع يتطلب الشكل نفسه.

</details>

**3.** ما الفرق بين LayerNorm وRMSNorm؟

<details>
<summary>الحل</summary>

RMSNorm يقسم على جذر متوسط المربعات فقط، دون طرح المتوسط ودون انحياز، فهو أسرع قليلًا ويعمل بالجودة نفسها تقريبًا.

</details>

## الخلاصة

- الكتلة: انتباه يجمع، ثم شبكة أمامية تعالج، لكل منهما اتصال متبقٍ.
- التطبيع قبل كل جزء يجعل التدريب العميق مستقرًا.
- الشبكة الأمامية تحمل ثلثي معاملات الكتلة.
- النموذج كله تكرار للكتلة نفسها بين التضمين والإخراج.

## المراجع

1. Vaswani et al. (2017)، [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Xiong et al. (2020)، [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
3. Geva et al. (2020)، [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/05-transformer-block.md) · [السابق: ترميز الموضع وRoPE](../10-transformers/04-positional-encoding.md) · [التالي: القناع السببي](../10-transformers/06-causal-masking.md)
<!-- /nav -->
