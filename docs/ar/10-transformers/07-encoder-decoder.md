<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/07-encoder-decoder.md) · [السابق: القناع السببي](../10-transformers/06-causal-masking.md) · [التالي: الانتباه الفعال](../10-transformers/08-efficient-attention.md)
<!-- /nav -->

# BERT وGPT وT5

## ماذا ستتعلم

- ثلاث عائلات من المحولات: المشفر (BERT)، والمفكك (GPT)، والمشفر-المفكك (T5).
- الفرق الجوهري: من يرى من، وما هدف التدريب.
- تجربة: ملء كلمة في الوسط، حيث يتفوق الانتباه ثنائي الاتجاه.

## المشكلة

الكتلة نفسها تبني نماذج بأغراض مختلفة جدًا. نموذج يصنف الرسائل كمزعجة أو لا يحتاج إلى فهم النص كله دفعة واحدة. ونموذج يكتب يجب أن يولد كلمة بعد كلمة. ونموذج يترجم يقرأ جملة كاملة ثم يكتب أخرى. الفرق بينها ليس في الكتلة، بل في القناع وفي هدف التدريب.

## مثال من الحياة

ثلاثة طلاب: الأول يقرأ نصًا كاملًا ثم يجيب عن أسئلة الفهم، ويعود إلى أي جزء متى شاء (المشفر). الثاني يكتب قصة بلا مسودة، كلمة بعد كلمة دون أن يرى ما سيكتب (المفكك). والثالث مترجم: يقرأ الأصل كاملًا، ثم يكتب الترجمة كلمة بكلمة وهو ينظر إلى الأصل (المشفر-المفكك).

## الفكرة بالرسم

```mermaid
flowchart RL
    subgraph E["المشفر BERT"]
        E1["كل موضع يرى الكل"]
    end
    subgraph D["المفكك GPT"]
        D1["كل موضع يرى ما قبله"]
    end
    subgraph ED["مشفر-مفكك T5"]
        ED1["مشفر للمدخل"] -->|"انتباه متقاطع"| ED2["مفكك للمخرج"]
    end
```

## الشرح

**المشفر (BERT، 2018).** انتباه ثنائي الاتجاه بلا قناع: كل كلمة ترى الجملة كلها. يُدرب بإخفاء نحو 15% من الكلمات والتنبؤ بها من السياق على الجانبين (Masked Language Modeling). ممتاز للفهم: التصنيف، واستخراج الكيانات، والبحث الدلالي. لا يولد نصًا بطبيعته، لأنه اعتاد رؤية الكلمات اللاحقة.

**المفكك (GPT).** قناع سببي، وهدف واحد: الرمز التالي. كل نص في العالم بيانات تدريب بلا تصنيف. ومع التوسع اتضح أن هذا الهدف البسيط يكفي ليتعلم النموذج الفهم أيضًا، فصارت أغلب النماذج الكبيرة اليوم مفككات فقط، ومنها نموذجنا في الوحدة 16.

**المشفر-المفكك (المحول الأصلي وT5).** مشفر ثنائي الاتجاه يقرأ المدخل، ومفكك سببي يولد المخرج. في كل كتلة من المفكك طبقة انتباه ثالثة «متقاطعة»: الاستعلامات من المفكك، والمفاتيح والقيم من مخرج المشفر. T5 عامل كل مهمة كتحويل نص إلى نص: «ترجم إلى الألمانية: ...» أو «لخص: ...». ما زال قويًا في الترجمة والتلخيص، ونماذج الكلام مثل Whisper تستخدمه.

## احسبها بيدك

جملة من 4 كلمات. المشفر: مصفوفة الانتباه كلها مسموحة، 16 خانة. المفكك: المثلث السفلي فقط، $4 \times 5 / 2 = 10$ خانات. مشفر-مفكك بمدخل 4 ومخرج 3: انتباه ذاتي في المشفر 16، وفي المفكك $3 \times 4 / 2 = 6$، والمتقاطع $3 \times 4 = 12$ لأن كل كلمة مخرج ترى كل كلمات المدخل.

## جرّبها بالكود

```python
import torch
from torch import nn

full = torch.ones(4, 4, dtype=torch.int)
print("encoder (BERT) may look:\n", full)
print("decoder (GPT) may look:\n", full.tril())
print("cross-attention, 3 output words x 4 input words:\n", torch.ones(3, 4, dtype=torch.int))

def batch(n, generator):
    x = torch.randint(1, 10, (n, 9), generator=generator)
    target = (x[:, 3] + x[:, 5]) % 10            # الكلمة المخفية تعتمد على جارتيها
    x[:, 4] = 0                                  # 0 رمز الإخفاء [MASK]
    return x, target

def fill_middle(causal):
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(32, 2, 64, dropout=0.0, batch_first=True)
    embed, position, out = nn.Embedding(10, 32), nn.Embedding(9, 32), nn.Linear(32, 10)
    parts = nn.ModuleList([embed, position, layer, out])
    optimizer = torch.optim.Adam(parts.parameters(), 3e-3)
    future = nn.Transformer.generate_square_subsequent_mask(9) if causal else None
    run = lambda x: out(layer(embed(x) + position(torch.arange(9)), src_mask=future, is_causal=causal))[:, 4]
    generator = torch.Generator().manual_seed(0)
    for step in range(2000):
        x, y = batch(64, generator)
        loss = nn.functional.cross_entropy(run(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x, y = batch(1000, torch.Generator().manual_seed(1))
    with torch.no_grad():
        return (run(x).argmax(1) == y).float().mean().item()

both_sides, left_only = fill_middle(False), fill_middle(True)
print("bidirectional fills the middle word:", both_sides > 0.95)
print("causal can only guess (chance is 10%):", left_only < 0.2)
```

```text
encoder (BERT) may look:
 tensor([[1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1]], dtype=torch.int32)
decoder (GPT) may look:
 tensor([[1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]], dtype=torch.int32)
cross-attention, 3 output words x 4 input words:
 tensor([[1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1]], dtype=torch.int32)
bidirectional fills the middle word: True
causal can only guess (chance is 10%): True
```

نفس الكتلة ونفس التدريب، والفرق القناع وحده. الكلمة المخفية تساوي مجموع جارتيها، والجارة اليمنى بعدها. النموذج ثنائي الاتجاه يراها فحل المهمة بدقة كاملة على جهازنا، والسببي لم يرها فبقي قرب التخمين (9%). لهذا يتفوق BERT في مهام الفهم التي يكون فيها السياق اللاحق مهمًا، ولهذا لا يصلح للتوليد.

## أخطاء شائعة

- **استخدام BERT لتوليد النص.** لم يُدرب على التنبؤ من اليسار فقط.
- **استخدام نموذج سببي للتضمين بأخذ أول رمز.** أول رمز لم يرَ شيئًا؛ خذ الأخير أو المتوسط.
- **نسيان الانتباه المتقاطع في المفكك.** يصير نموذجًا لغويًا يتجاهل المدخل.
- **ظن أن المفككات لا تفهم.** النماذج الكبيرة الحالية مفككات وتفهم جيدًا.
- **إخفاء الكلمات نفسها في كل حقبة لـBERT.** الإخفاء العشوائي في كل مرة يعطي أمثلة أكثر.

## تمارين

**1.** أي عائلة تختار لتصنيف آراء العملاء بسرعة على المعالج؟

<details>
<summary>الحل</summary>

مشفر صغير مثل BERT أو أحد مشتقاته: يقرأ النص كاملًا مرة واحدة، دون توليد.

</details>

**2.** كم خانة انتباه متقاطع لمدخل 100 رمز ومخرج 20؟

<details>
<summary>الحل</summary>

$20 \times 100 = 2000$ لكل رأس في كل طبقة.

</details>

**3.** لماذا كانت دقة النموذج السببي قريبة من 10%؟

<details>
<summary>الحل</summary>

لأنه لا يرى الجارة اليمنى، ومجموعها مع اليسرى باقي القسمة على 10 منتظم، فلا يستطيع إلا التخمين بين 10 قيم.

</details>

## الخلاصة

- المشفر يرى الكل ويُدرب بإخفاء الكلمات: للفهم.
- المفكك يرى الماضي ويُدرب على الرمز التالي: للتوليد، وأغلب النماذج الكبيرة اليوم.
- المشفر-المفكك يقرأ ثم يكتب عبر الانتباه المتقاطع: للترجمة والكلام.
- قسنا: ملء الوسط ينجح ثنائي الاتجاه ويفشل سببيًا.

## المراجع

1. Devlin et al. (2018)، [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
2. Raffel et al. (2019)، [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)
3. Radford et al. (2022)، [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/07-encoder-decoder.md) · [السابق: القناع السببي](../10-transformers/06-causal-masking.md) · [التالي: الانتباه الفعال](../10-transformers/08-efficient-attention.md)
<!-- /nav -->
