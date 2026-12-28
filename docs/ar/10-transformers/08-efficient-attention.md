<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/08-efficient-attention.md) · [السابق: BERT وGPT وT5](../10-transformers/07-encoder-decoder.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# الانتباه الفعال

## ماذا ستتعلم

- لماذا تكبر كلفة الانتباه بمربع الطول، وأين تقع الذاكرة.
- فكرة FlashAttention: الحساب على قطع دون تخزين مصفوفة الانتباه كاملة.
- قياس حقيقي على البطاقة: الانتباه اليدوي مقابل المدمج.

## المشكلة

مصفوفة الانتباه حجمها (طول × طول) لكل رأس. بطول 1000 هي مليون رقم، وبطول 100 ألف هي عشرة مليارات. النماذج الحديثة تقرأ كتبًا كاملة بسياق مئات الآلاف من الرموز. لو خزنّا المصفوفة كاملة، لما اتسعت لها أي بطاقة. الحلول لا تغير الرياضيات غالبًا، بل تغير طريقة الحساب.

## مثال من الحياة

جمع درجات كل طلاب مدرسة: الطريقة الساذجة تكتب كل الدرجات على سبورة ضخمة ثم تحسب المتوسط. الطريقة الذكية تمر على الفصول واحدًا بعد واحد، وتحتفظ بالمجموع والعدد فقط. النتيجة نفسها، والسبورة لم تعد ضرورية.

## الفكرة بالرسم

```mermaid
flowchart LR
    subgraph N["الساذج"]
        N1["Q·Kᵀ كاملة في الذاكرة"] --> N2["softmax"] --> N3["·V"]
    end
    subgraph F["المدمج"]
        F1["قطعة من K وV"] --> F2["تحديث الأقصى والمجموع والمخرج"]
        F2 -->|"القطعة التالية"| F1
    end
```

## الشرح

**أين الكلفة؟** الحساب نفسه يكبر بمربع الطول، لكن المشكلة الأكبر غالبًا الذاكرة وحركتها. الطريقة الساذجة تكتب مصفوفة الدرجات في ذاكرة البطاقة، ثم تقرؤها لـsoftmax، ثم تكتب الأوزان، ثم تقرؤها للضرب في $V$. رأينا في الوحدة 20 أن البطاقة تحسب أسرع بكثير مما تنقل، فهذا النقل هو ما يبطئ.

**softmax على دفعات.** الفكرة الرياضية التي تجعل التقطيع ممكنًا: نستطيع حساب softmax والمتوسط الموزون على أجزاء متتالية، إذا احتفظنا لكل صف بثلاثة أشياء: أكبر درجة رأيناها حتى الآن، ومجموع الأسس، والمخرج الجزئي. عند وصول قطعة جديدة بدرجة أكبر، نعيد قياس ما جمعناه بضربه في $e^{\text{القديم} - \text{الجديد}}$.

**FlashAttention (2022).** يطبق هذه الفكرة داخل نواة واحدة على البطاقة: يحمّل قطعة من $Q$ وقطعًا من $K$ و$V$ إلى الذاكرة السريعة الصغيرة داخل المعالج، ويحسب ويحدّث، ولا يكتب مصفوفة الانتباه أبدًا. النتيجة مطابقة رياضيًا، والذاكرة تكبر خطيًا مع الطول لا بمربعه. هذا ما يستدعيه `F.scaled_dot_product_attention` في نموذجنا تلقائيًا حين يستطيع.

**حلول تغير الرياضيات.** الانتباه بنافذة منزلقة: كل رمز يرى آخر $w$ رمزًا فقط، والطبقات المتراكمة توسع المدى. والانتباه بمجموعات الاستعلام (GQA): عدة رؤوس استعلام تتشارك مفتاحًا وقيمة واحدة، فتصغر ذاكرة KV cache أثناء التوليد كثيرًا، كما سنرى في الوحدة 11. وهناك بدائل خطية بالكامل مثل نماذج الحالة (Mamba) تعود إلى فكرة الحالة المتكررة بطريقة قابلة للتوازي.

## احسبها بيدك

بطول 16384 و8 رؤوس، مصفوفة الدرجات $8 \times 16384^2 = 2.15 \times 10^9$ رقمًا. بدقة bf16 (بايتان) تساوي $4.3 \times 10^9$ بايت أي 4 GiB، وsoftmax يكتب نسخة ثانية بالحجم نفسه، والقناع مصفوفة ثالثة. أما $Q$ و$K$ و$V$ فكل منها $8 \times 16384 \times 64 \times 2$ بايت $= 16$ MiB فقط. الفرق بين المربع والخطي هنا نحو 250 مرة.

## جرّبها بالكود

```python
import math
import torch
from torch.nn import functional as F

torch.manual_seed(0)
length, dim, tile = 512, 64, 64
q, k, v = torch.randn(3, length, dim, dtype=torch.float64)

def naive(q, k, v):
    scores = q @ k.T / math.sqrt(dim)                       # مصفوفة طول × طول كاملة
    return scores.softmax(-1) @ v, scores.numel()

def tiled(q, k, v):
    best = torch.full((length, 1), -math.inf, dtype=q.dtype)    # أكبر درجة لكل صف حتى الآن
    total = torch.zeros(length, 1, dtype=q.dtype)               # مجموع الأسس
    out = torch.zeros_like(q)
    for start in range(0, length, tile):
        scores = q @ k[start:start + tile].T / math.sqrt(dim)    # قطعة طول × 64 فقط
        new_best = torch.maximum(best, scores.max(-1, keepdim=True).values)
        scale = torch.exp(best - new_best)                       # إعادة قياس ما جمعناه
        weights = torch.exp(scores - new_best)
        total = total * scale + weights.sum(-1, keepdim=True)
        out = out * scale + weights @ v[start:start + tile]
        best = new_best
    return out / total, length * tile

full, full_size = naive(q, k, v)
pieces, tile_size = tiled(q, k, v)
print("tiled result equals full attention:", torch.allclose(full, pieces))
print(f"largest score block held: full {full_size:,} numbers, tiled {tile_size:,} numbers ({full_size // tile_size}x less)")
print("matches PyTorch's fused attention:", torch.allclose(full, F.scaled_dot_product_attention(q[None], k[None], v[None])[0]))

for n in (1_024, 16_384, 131_072):
    print(f"length {n:>7,}: score matrix for 8 heads in bf16 = {8 * n * n * 2 / 2 ** 30:8.2f} GiB, Q+K+V = {3 * 8 * n * 64 * 2 / 2 ** 20:6.0f} MiB")
```

```text
tiled result equals full attention: True
largest score block held: full 262,144 numbers, tiled 32,768 numbers (8x less)
matches PyTorch's fused attention: True
length   1,024: score matrix for 8 heads in bf16 =     0.02 GiB, Q+K+V =      3 MiB
length  16,384: score matrix for 8 heads in bf16 =     4.00 GiB, Q+K+V =     48 MiB
length 131,072: score matrix for 8 heads in bf16 =   256.00 GiB, Q+K+V =    384 MiB
```

الحساب على قطع يعطي النتيجة نفسها بالضبط، ويحتاج في كل لحظة إلى جزء من ثمانية من مصفوفة الدرجات. والجدول يوضح لماذا هذا ضروري: بسياق 131 ألف رمز، المصفوفة وحدها 256 GiB لطبقة واحدة، أكثر من ذاكرة أي بطاقة. والآن القياس الحقيقي على بطاقتنا RTX 5060 Ti، بثمانية رؤوس بعرض 64 وقناع سببي:

<!-- skip: needs a CUDA GPU -->
```python
import time

def manual(q, k, v):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
    return scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v

fused = lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True)
for n in (1024, 4096, 8192, 16384):
    q, k, v = (torch.randn(1, 8, n, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    row = f"length {n:5}:"
    for name, f in (("manual", manual), ("fused", fused)):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        f(q, k, v)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(5):
            f(q, k, v)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) / 5 * 1000
        row += f"  {name} {ms:6.2f} ms {(torch.cuda.max_memory_allocated() - base) / 2 ** 20:6.0f} MiB"
    print(row)
```

```text
length  1024:  manual   0.29 ms     57 MiB  fused   0.10 ms      1 MiB
length  4096:  manual   8.80 ms    784 MiB  fused   0.91 ms      4 MiB
length  8192:  manual  33.60 ms   3136 MiB  fused   3.23 ms      8 MiB
length 16384:  manual 199.20 ms  12544 MiB  fused  12.08 ms     16 MiB
```

عند طول 16384، الطريقة اليدوية احتاجت 12.5 GiB من 16 GiB في البطاقة، و199 ملّي ثانية. النواة المدمجة احتاجت 16 MiB فقط، أي أقل بنحو 800 مرة، وكانت أسرع بنحو 16 مرة. والذاكرة اليدوية تتضاعف أربع مرات كلما ضاعفنا الطول، والمدمجة مرتين فقط. الرياضيات نفسها، والفرق كله في عدم كتابة المصفوفة إلى الذاكرة.

## أخطاء شائعة

- **كتابة الانتباه يدويًا في نموذج حقيقي.** استخدم `F.scaled_dot_product_attention` أو مكتبة مدمجة.
- **تمرير قناع مصفوفة بدل `is_causal=True`.** قد يمنع استخدام أسرع نواة.
- **ظن أن FlashAttention تقريب.** النتيجة مطابقة رياضيًا.
- **قياس زمن البطاقة دون `synchronize`.** العمليات غير متزامنة، فيقيس الوقت قبل انتهائها.
- **ظن أن السياق الطويل مجاني بعد FlashAttention.** الحساب ما زال يكبر بمربع الطول.

## تمارين

**1.** كم حجم مصفوفة الدرجات لطول 32768 ورأس واحد بدقة fp32؟

<details>
<summary>الحل</summary>

$32768^2 \times 4 = 4.3 \times 10^9$ بايت، أي 4 GiB لرأس واحد.

</details>

**2.** في التقطيع، لماذا نضرب المجموع القديم في $e^{\text{القديم} - \text{الجديد}}$؟

<details>
<summary>الحل</summary>

لأن الأسس السابقة حُسبت بطرح الأقصى القديم، وعند ظهور أقصى جديد يجب أن تُطرح منه كلها كي تتسق مع الجديدة.

</details>

**3.** نافذة منزلقة بعرض 4096 و32 طبقة. ما أبعد مسافة يمكن أن تصل منها معلومة نظريًا؟

<details>
<summary>الحل</summary>

نحو $32 \times 4096 = 131{,}072$ رمزًا، لأن كل طبقة تمد المدى نافذة أخرى.

</details>

## الخلاصة

- مصفوفة الانتباه تكبر بمربع الطول، والذاكرة ونقلها هما العائق.
- softmax يُحسب على قطع بحفظ الأقصى والمجموع، فلا حاجة إلى المصفوفة كاملة.
- قسنا: المدمج أسرع بـ16 مرة وأقل ذاكرة بنحو 800 مرة عند 16384 رمزًا.
- النوافذ وGQA وتعديلات أخرى تغير الرياضيات لتقليل الكلفة أكثر.

## المراجع

1. Dao et al. (2022)، [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
2. Milakov & Gimelshein (2018)، [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
3. Ainslie et al. (2023)، [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/08-efficient-attention.md) · [السابق: BERT وGPT وT5](../10-transformers/07-encoder-decoder.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
