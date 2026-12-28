<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/03-multi-head-attention.md) · [السابق: Self-Attention بالحساب اليدوي](../10-transformers/02-self-attention.md) · [التالي: ترميز الموضع وRoPE](../10-transformers/04-positional-encoding.md)
<!-- /nav -->

# الانتباه متعدد الرؤوس

## ماذا ستتعلم

- لماذا نستخدم عدة رؤوس انتباه بدل رأس واحد.
- كيف نقسم العرض على الرؤوس دون زيادة المعاملات.
- ماذا تعلمت رؤوس نموذجنا المدرب فعلًا.

## المشكلة

رأس انتباه واحد يعطي كل كلمة صفًا واحدًا من الأوزان: متوسطًا واحدًا. لكن الكلمة تحتاج أشياء مختلفة في الوقت نفسه. الفعل يحتاج فاعله ليعرف التذكير والتأنيث، ويحتاج الكلمة السابقة ليكمل التعبير، ويحتاج موضوع الفقرة. متوسط واحد يخلط هذه كلها. الحل: عدة رؤوس، كل منها بأوزانه.

## مثال من الحياة

لجنة تقييم مشروع: مهندس ينظر إلى التصميم، ومحاسب إلى التكلفة، ومحامٍ إلى العقود. كل واحد يقرأ الملف نفسه لكنه يركز على شيء مختلف، ثم تجمع اللجنة آراءهم في قرار واحد. لو قرأه شخص واحد يحاول الانتباه لكل شيء، لضاعت التفاصيل.

## الفكرة بالرسم

```mermaid
flowchart TB
    X["X: عرض 320"] --> H1["رأس 1: 64"]
    X --> H2["رأس 2: 64"]
    X --> H3["..."]
    X --> H5["رأس 5: 64"]
    H1 --> C["دمج: 320"]
    H2 --> C
    H3 --> C
    H5 --> C
    C --> O["إسقاط المخرج W_O"]
```

## الشرح

**التقسيم.** في نموذجنا العرض 320 والرؤوس 5. نحسب $Q$ و$K$ و$V$ بعرض 320 كما في رأس واحد، ثم نقسم كل متجه إلى 5 قطع بطول 64. كل رأس يحسب الانتباه على قطعه وحده، بمصفوفة أوزان خاصة به. ثم نلصق مخرجات الرؤوس الخمسة فنعود إلى 320، ونضربها في مصفوفة إخراج $W_O$ تمزجها.

**الكلفة.** عدد المعاملات لا يتغير مع عدد الرؤوس: $W_Q$ و$W_K$ و$W_V$ و$W_O$ كل منها $320 \times 320$ مهما قسمناها. الذي يتغير أن لدينا 5 مصفوفات أوزان انتباه بدل واحدة. رؤوس أكثر تعني أنماطًا أكثر، لكن كل رأس يعمل في فضاء أضيق.

**في الكود.** نغير الشكل من (دفعة، طول، عرض) إلى (دفعة، رؤوس، طول، عرض الرأس)، فيحسب ضرب مصفوفات واحد كل الرؤوس معًا. هذا ما يفعله `labs/llm/model.py` في سطرين، ثم يستدعي `F.scaled_dot_product_attention` الذي يجمع الضرب وsoftmax والقناع في عملية سريعة واحدة.

**التخصص.** لا نخبر أي رأس بما يفعل. التخصص يظهر من التدريب. أشهر الأنماط المرصودة في النماذج الحقيقية: رأس ينتبه للكلمة السابقة، ورؤوس «استقراء» تبحث عن ظهور سابق للرمز الحالي وتنسخ ما تلاه. سنرى أولها في نموذجنا.

## احسبها بيدك

نموذج بعرض 320 و5 رؤوس: عرض الرأس $320 / 5 = 64$. معاملات $W_Q, W_K, W_V$ معًا: $3 \times 320 \times 320 = 307{,}200$، ومع الانحيازات $+ 960$. و$W_O$: $320 \times 320 + 320 = 102{,}720$. المجموع $410{,}880$ لكل طبقة انتباه، سواء كانت الرؤوس 1 أو 5 أو 10.

## جرّبها بالكود

```python
import math
import torch
from torch.nn import functional as F
from labs.llm.model import Attention, Config

torch.manual_seed(0)
config = Config(width=320, heads=5)
attention = Attention(config).eval()
x = torch.randn(2, 10, 320)

def by_hand(x, heads):
    batch, length, width = x.shape
    q, k, v = attention.qkv(x).split(width, dim=2)
    q, k, v = (t.view(batch, length, heads, -1).transpose(1, 2) for t in (q, k, v))   # (دفعة، رؤوس، طول، 64)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    future = torch.ones(length, length, dtype=torch.bool).triu(1)
    weights = scores.masked_fill(future, float("-inf")).softmax(-1)
    return attention.out((weights @ v).transpose(1, 2).reshape(batch, length, width)), weights

with torch.no_grad():
    mine, weights = by_hand(x, 5)
    print("weights shape (batch, heads, length, length):", tuple(weights.shape))
    print("hand-written equals labs Attention:", torch.allclose(mine, attention(x), atol=1e-5))
    print("heads disagree with each other:", not torch.allclose(weights[:, 0], weights[:, 1]))
print("parameters:", sum(p.numel() for p in attention.parameters()))
for heads in (1, 5, 10):
    print(f"{heads:2} heads -> head width {320 // heads:3}, parameters {sum(p.numel() for p in Attention(Config(width=320, heads=heads)).parameters())}")
```

```text
weights shape (batch, heads, length, length): (2, 5, 10, 10)
hand-written equals labs Attention: True
heads disagree with each other: True
parameters: 410880
 1 heads -> head width 320, parameters 410880
 5 heads -> head width  64, parameters 410880
10 heads -> head width  32, parameters 410880
```

الكود اليدوي يطابق وحدة المختبر حتى الخانة الخامسة، وعدد المعاملات ثابت مهما تغيرت الرؤوس. والآن نسأل نموذج العشرة ملايين المدرب: على 256 رمزًا من ويكيبيديا، كم يضع كل رأس من انتباهه على الرمز السابق مباشرة، وما متوسط المسافة التي ينظر إليها؟

> تحتاج هذه الكتلة إلى نموذج 10M على جهازك. درّبه أولًا بأوامر درس [درّب نموذج 10M](../16-train-from-scratch/10-train-10m.md).

<!-- skip: needs the trained model and the Wikipedia files on the author's machine -->
```python
from pathlib import Path
from labs.llm.corpus import clean, read_parquet
from labs.llm.report import load
from labs.llm.tokenizer import Tokenizer

tokenizer = Tokenizer.load(Path("datasets/tokens/tokenizer.json"))
model, _ = load("runs/10m/best.pt", "cpu")
text = " ".join(clean(t) for _, t in read_parquet(Path("datasets/wikipedia/20231101.simple-train-00000-of-00001.parquet"), 20000))
tokens = torch.tensor([tokenizer.encode(text)[:256]])
def head_weights(module, x):
    batch, length, width = x.shape
    q, k, _ = module.qkv(x).split(width, dim=2)
    q, k = (t.view(batch, length, module.heads, -1).transpose(1, 2) for t in (q, k))
    future = torch.ones(length, length, dtype=torch.bool).triu(1)
    return (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).masked_fill(future, float("-inf")).softmax(-1)[0]

maps = []
for block in model.blocks:
    block.attention.register_forward_hook(lambda module, inputs, output: maps.append(head_weights(module, inputs[0])))
with torch.no_grad():
    model(tokens)
position = torch.arange(256)
distance = (position[:, None] - position[None, :]).float()
for layer in (0, 2, 5):
    row = []
    for head in range(5):
        w = maps[layer][head]
        previous = w[position[1:], position[1:] - 1].mean().item()
        row.append(f"{previous:.2f}/{(w * distance).sum(1).mean().item():3.0f}")
    print(f"layer {layer}: previous-token share / mean distance per head: {row}")
```

```text
layer 0: previous-token share / mean distance per head: ['0.06/ 23', '0.02/ 67', '0.59/ 10', '0.02/ 66', '0.02/ 49']
layer 2: previous-token share / mean distance per head: ['0.13/  6', '0.03/ 28', '0.83/  1', '0.21/  3', '0.06/ 12']
layer 5: previous-token share / mean distance per head: ['0.21/ 11', '0.06/ 26', '0.12/ 19', '0.13/ 10', '0.04/ 30']
```

كل رأس اتخذ دورًا مختلفًا دون أن نطلب. الرأس الثالث في الطبقة الثالثة يضع أغلب انتباهه على الرمز السابق مباشرة، بمتوسط مسافة رمز واحد: رأس «الكلمة السابقة» المعروف في النماذج الكبيرة. ورؤوس أخرى في الطبقة نفسها تنظر عشرات الرموز إلى الخلف، فتجمع سياق الفقرة. هذا ما لا يستطيعه رأس واحد.

## أخطاء شائعة

- **عرض لا يقبل القسمة على عدد الرؤوس.** 320 على 6 لا يعطي عددًا صحيحًا.
- **نسيان `transpose` قبل `reshape` عند دمج الرؤوس.** يخلط قطع الرؤوس ببعضها دون خطأ ظاهر.
- **ظن أن رؤوسًا أكثر تعني معاملات أكثر.** العدد ثابت.
- **رؤوس كثيرة جدًا بعرض صغير.** رأس بعرض 8 لا يستطيع تمثيل علاقات غنية.
- **الحكم على دور رأس من جملة واحدة.** قس على نص كثير.

## تمارين

**1.** عرض 768 و12 رأسًا. ما عرض الرأس؟

<details>
<summary>الحل</summary>

$768 / 12 = 64$.

</details>

**2.** كم مصفوفة أوزان انتباه ينتج نموذج بـ6 طبقات و5 رؤوس لكل جملة؟

<details>
<summary>الحل</summary>

$6 \times 5 = 30$ مصفوفة، حجم كل منها (طول × طول).

</details>

**3.** لماذا نحتاج إلى $W_O$ بعد الدمج؟

<details>
<summary>الحل</summary>

لأن الدمج يضع مخرجات الرؤوس متجاورة دون تفاعل؛ $W_O$ يمزجها كي تؤثر معلومة كل رأس في كل أبعاد المخرج.

</details>

## الخلاصة

- عدة رؤوس تعني عدة أنماط انتباه في الطبقة نفسها.
- نقسم العرض على الرؤوس، فلا تزيد المعاملات.
- كودنا اليدوي يطابق `labs/llm/model.py`.
- قسنا في نموذجنا رأسًا للكلمة السابقة ورؤوسًا للسياق البعيد.

## المراجع

1. Vaswani et al. (2017)، [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Voita et al. (2019)، [Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned](https://arxiv.org/abs/1905.09418)
3. Olsson et al. (2022)، [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/03-multi-head-attention.md) · [السابق: Self-Attention بالحساب اليدوي](../10-transformers/02-self-attention.md) · [التالي: ترميز الموضع وRoPE](../10-transformers/04-positional-encoding.md)
<!-- /nav -->
