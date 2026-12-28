<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/04-positional-encoding.md) · [السابق: الانتباه متعدد الرؤوس](../10-transformers/03-multi-head-attention.md) · [التالي: كتلة المحول كاملة](../10-transformers/05-transformer-block.md)
<!-- /nav -->

# ترميز الموضع وRoPE

## ماذا ستتعلم

- لماذا لا يعرف الانتباه الترتيب وحده.
- ثلاث طرق لإضافة الموضع: المتعلم، والجيبي، والدوار RoPE.
- إثبات بالكود أن RoPE يجعل الانتباه يعتمد على المسافة النسبية فقط.

## المشكلة

الانتباه يقارن كل استعلام بكل مفتاح، ولا شيء في المعادلة يقول من جاء أولًا. لو بدلنا ترتيب الكلمات، تتبدل المخرجات بالترتيب نفسه فقط: «القطة تأكل السمك» و«السمك يأكل القطة» تصبحان المجموعة نفسها من الكلمات. يجب أن نحقن الموضع في التمثيل بطريقة ما، والطريقة تحدد أيضًا أقصى طول يستطيع النموذج قراءته.

## مثال من الحياة

مقاعد مسرح مرقمة: لو وزعت التذاكر بلا أرقام، يعرف الحارس من حضر لكن لا يعرف من يجلس أين. رقم المقعد المطلق (الصف 5 المقعد 12) طريقة، وطريقة أخرى أن تعرف كل شخص بجاره: «أجلس بعد أحمد بثلاثة مقاعد». الطريقة الثانية تعمل في أي مسرح مهما كان حجمه.

## الفكرة بالرسم

```mermaid
flowchart TB
    T["تضمين الرمز"] --> A["مطلق: نضيف متجه الموضع"]
    T --> R["نسبي RoPE: ندوّر q وk بزاوية حسب الموضع"]
    A --> A1["متعلم: جدول بحد أقصى"]
    A --> A2["جيبي: دوال sin وcos"]
    R --> R1["q_m·k_n يعتمد على m−n فقط"]
```

## الشرح

**المتعلم.** جدول بصف لكل موضع، يُضاف إلى تضمين الرمز، ويتعلمه النموذج كبقية الأوزان. هذا ما يستخدمه نموذجنا في الوحدة 16 وGPT-2. بسيط وفعال، لكن له حد صلب: نموذجنا لا يعرف إلا 256 موضعًا، والموضع 257 ليس له صف أصلًا.

**الجيبي.** المحول الأصلي استخدم دوال ثابتة: البعد $2i$ للموضع $p$ يساوي $\sin(p / 10000^{2i/d})$، والبعد $2i+1$ يساوي $\cos$ للزاوية نفسها. كل زوج أبعاد ساعة تدور بسرعة مختلفة: الأبعاد الأولى تدور بسرعة فتميز المواضع المتجاورة، والأخيرة ببطء فتميز المواضع البعيدة. لا يحتاج تعلمًا، ويعطي قيمة لأي موضع.

**الدوار RoPE.** بدل الإضافة إلى التمثيل، نأخذ كل زوج أبعاد في الاستعلام والمفتاح وندوره بزاوية تساوي الموضع مضروبًا في سرعة ذلك الزوج. خاصية الدوران: حاصل الضرب النقطي بين متجهين مدورين يعتمد على فرق زاويتيهما فقط. إذن درجة الانتباه بين الموضع $m$ والموضع $n$ تعتمد على $m - n$، لا على $m$ و$n$ منفردين. لهذا تستخدمه أغلب النماذج الحديثة مثل Llama وQwen، ولهذا يمكن مد سياقها بتعديل السرعات.

## احسبها بيدك

زوج أبعاد واحد، $q = [1, 0]$ و$k = [1, 0]$، والسرعة زاوية 0.5 لكل موضع. في الموضعين $m = 3$ و$n = 1$: ندور $q$ بزاوية 1.5 و$k$ بزاوية 0.5، والضرب النقطي $\cos(1.5 - 0.5) = \cos 1 = 0.54$. في الموضعين 10 و8: الزاويتان 5 و4، والضرب $\cos(5 - 4) = 0.54$ أيضًا. نفس المسافة، نفس الدرجة.

## جرّبها بالكود

```python
import torch
from torch import nn

torch.manual_seed(0)
attention = nn.MultiheadAttention(8, 2, batch_first=True).eval()
x = torch.randn(1, 5, 8)
shuffle = torch.tensor([3, 0, 4, 1, 2])
with torch.no_grad():
    out, _ = attention(x, x, x)
    out_shuffled, _ = attention(x[:, shuffle], x[:, shuffle], x[:, shuffle])
print("no positions: shuffling the input only shuffles the output:", torch.allclose(out[:, shuffle], out_shuffled, atol=1e-6))

def sinusoidal(length, width):
    position = torch.arange(length).float()[:, None]
    speed = 10000 ** (-torch.arange(0, width, 2).float() / width)
    table = torch.zeros(length, width)
    table[:, 0::2], table[:, 1::2] = torch.sin(position * speed), torch.cos(position * speed)
    return table

table = sinusoidal(1000, 16)
print("sinusoidal positions 0..2, first 4 dims:\n", table[:3, :4].round(decimals=2))
print("every position up to 1000 is distinct:", len({tuple(row.round(decimals=4).tolist()) for row in table}) == 1000)

def rope(v, position, base=10000.0):
    width = v.shape[-1]
    angle = position * base ** (-torch.arange(0, width, 2).float() / width)
    even, odd = v[..., 0::2], v[..., 1::2]
    out = torch.empty_like(v)
    out[..., 0::2] = even * torch.cos(angle) - odd * torch.sin(angle)     # تدوير كل زوج أبعاد
    out[..., 1::2] = even * torch.sin(angle) + odd * torch.cos(angle)
    return out

q, k = torch.randn(2, 64)
score = lambda m, n: (rope(q, m) @ rope(k, n)).item()
same = lambda a, b: abs(a - b) < 1e-3
print(f"RoPE score at (3, 1): {score(3, 1):.2f}, same at (10, 8): {same(score(3, 1), score(10, 8))}, same at (500, 498): {same(score(3, 1), score(500, 498))}")
print(f"different distance (3, 0) gives a different score: {not same(score(3, 1), score(3, 0))}")
print(f"at distance 0 the score equals plain q.k: {same(score(7, 7), (q @ k).item())}")
print("rotation keeps length:", torch.allclose(rope(q, 123).norm(), q.norm()))
```

```text
no positions: shuffling the input only shuffles the output: True
sinusoidal positions 0..2, first 4 dims:
 tensor([[ 0.0000,  1.0000,  0.0000,  1.0000],
        [ 0.8400,  0.5400,  0.3100,  0.9500],
        [ 0.9100, -0.4200,  0.5900,  0.8100]])
every position up to 1000 is distinct: True
RoPE score at (3, 1): -3.61, same at (10, 8): True, same at (500, 498): True
different distance (3, 0) gives a different score: True
at distance 0 the score equals plain q.k: True
rotation keeps length: True
```

بلا موضع، خلط المدخلات خلط المخرجات فقط: النموذج لا يرى الترتيب. والجدول الجيبي يعطي كل موضع حتى ألف بصمة مختلفة. ومع RoPE، الدرجة نفسها في المواضع (3، 1) و(10، 8) و(500، 498) لأن المسافة 2 في الثلاث، وعند مسافة صفر يعود الضرب النقطي الأصلي، والدوران لا يغير طول المتجه.

## أخطاء شائعة

- **تجاوز طول السياق في نموذج بمواضع متعلمة.** يحدث خطأ فهرسة أو سلوك عشوائي.
- **تطبيق RoPE على القيم.** يطبق على الاستعلامات والمفاتيح فقط.
- **تدوير الاستعلامات بموضع والمفاتيح بموضع آخر في التوليد.** مع KV cache، كل مفتاح يدور بموضعه الحقيقي مرة واحدة.
- **ظن أن الجيبي يعمم بلا حدود.** النموذج لم يرَ في التدريب مواضع أبعد، فقد يسوء.
- **نسيان الموضع تمامًا.** النموذج يعمل لكنه يعامل النص كحقيبة كلمات.

## تمارين

**1.** كم معاملًا يضيف جدول المواضع المتعلم في نموذجنا بسياق 256 وعرض 320؟

<details>
<summary>الحل</summary>

$256 \times 320 = 81{,}920$.

</details>

**2.** في RoPE، هل درجة الموضعين (100، 90) تساوي درجة (20، 10)؟

<details>
<summary>الحل</summary>

نعم، المسافة 10 في الحالتين، ومع الاستعلام والمفتاح نفسيهما تتساوى الدرجتان.

</details>

**3.** لماذا تدور الأبعاد الأولى في الترميز الجيبي أسرع؟

<details>
<summary>الحل</summary>

لأن $10000^{2i/d}$ صغير عندما يكون $i$ صغيرًا، فالزاوية تكبر بسرعة مع الموضع، فتميز المواضع المتجاورة.

</details>

## الخلاصة

- الانتباه بلا موضع يرى الكلمات كمجموعة، وأثبتنا ذلك بالخلط.
- المواضع المتعلمة بسيطة ولها حد صلب.
- الجيبي ثابت ويعطي أي موضع.
- RoPE يدور q وk فتعتمد الدرجة على المسافة النسبية فقط.

## المراجع

1. Vaswani et al. (2017)، [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Su et al. (2021)، [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
3. Press, Smith & Lewis (2021)، [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/04-positional-encoding.md) · [السابق: الانتباه متعدد الرؤوس](../10-transformers/03-multi-head-attention.md) · [التالي: كتلة المحول كاملة](../10-transformers/05-transformer-block.md)
<!-- /nav -->
