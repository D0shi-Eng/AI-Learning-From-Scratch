<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/06-causal-masking.md) · [السابق: كتلة المحول كاملة](../10-transformers/05-transformer-block.md) · [التالي: BERT وGPT وT5](../10-transformers/07-encoder-decoder.md)
<!-- /nav -->

# القناع السببي

## ماذا ستتعلم

- لماذا يجب ألا يرى النموذج المستقبل أثناء التدريب.
- كيف يعمل القناع السببي بمصفوفة مثلثية.
- تجربة: نموذج بلا قناع يغش ويصل إلى خسارة شبه صفرية، ولا يتعلم شيئًا مفيدًا.

## المشكلة

ندرب النموذج اللغوي على التنبؤ بالرمز التالي لكل المواضع معًا: جملة من 256 رمزًا تعطي 256 مثالًا في مرور واحد. لكن الانتباه يربط كل موضع بكل المواضع، بما فيها التي بعده. لو رأى الموضع 10 الرمز 11، فالتنبؤ به نسخ لا تعلم. وعند التوليد الحقيقي، الرمز 11 لم يُكتب بعد.

## مثال من الحياة

امتحان يُعطى فيه الطالب ورقة الأسئلة والإجابات معًا. سيحصل على الدرجة الكاملة، لكنه لن يتعلم شيئًا، وفي الامتحان الحقيقي بلا إجابات سيفشل. القناع السببي يغطي الإجابات: كل سؤال يرى ما قبله فقط.

## الفكرة بالرسم

```mermaid
flowchart LR
    subgraph M["مصفوفة الانتباه مع القناع"]
        R1["الموضع 1 يرى: 1"]
        R2["الموضع 2 يرى: 1، 2"]
        R3["الموضع 3 يرى: 1، 2، 3"]
    end
    R1 --> T1["يتنبأ بالرمز 2"]
    R2 --> T2["يتنبأ بالرمز 3"]
    R3 --> T3["يتنبأ بالرمز 4"]
```

## الشرح

**القناع.** قبل softmax نضع $-\infty$ في كل خانة فوق القطر في مصفوفة الدرجات: الخانة $(i, j)$ حيث $j > i$. بعد softmax يصير $e^{-\infty} = 0$، فلا يأخذ الموضع $i$ أي شيء من المواضع اللاحقة، وتبقى أوزان كل صف مجموعها واحد على ما قبله.

**لماذا قبل softmax؟** لو صفرنا الأوزان بعد softmax، لن يبقى مجموع الصف واحدًا، ولو صفرنا الدرجات فقط فالصفر درجة عادية تعطي وزنًا موجبًا. السالب اللانهائي وحده يعطي وزنًا صفرًا بالضبط.

**التسرب في الطبقات.** القناع في كل طبقة ضروري. حتى لو كانت طبقة واحدة بلا قناع، تتسرب معلومة المستقبل إلى تمثيل الموضع الحالي، والطبقات التالية تستعملها. لذلك نختبر الخاصية مباشرة: نغير رمزًا لاحقًا ونتحقق أن مخرجات المواضع السابقة لم تتغير.

**في الكود.** في `labs/llm/model.py` نمرر `is_causal=True` إلى `F.scaled_dot_product_attention`، فيطبق القناع داخل العملية المدمجة دون بناء مصفوفة القناع في الذاكرة. نماذج مثل BERT لا تستخدم القناع السببي لأنها لا تولد نصًا، كما سنرى في الدرس التالي.

## احسبها بيدك

درجات الصف الثالث في جملة من 4 مواضع: $[1, 2, 0, 3]$. القناع يجعلها $[1, 2, 0, -\infty]$. softmax: $e^1 = 2.72$، و$e^2 = 7.39$، و$e^0 = 1$، والمجموع $11.11$. الأوزان $[0.24, 0.67, 0.09, 0]$. الموضع الرابع بدرجته الكبيرة 3 لم يأخذ شيئًا.

## جرّبها بالكود

```python
import torch
from torch import nn
from labs.llm.model import GPT, Config

length = 5
mask = torch.ones(length, length, dtype=torch.bool).tril()
print("causal mask (1 = may look):\n", mask.int())

torch.manual_seed(0)
model = GPT(Config(vocab=50, context=16, width=32, layers=2, heads=2)).eval()
tokens = torch.randint(0, 50, (1, 10))
changed = tokens.clone()
changed[0, 7] = (changed[0, 7] + 1) % 50                        # نغير الرمز الثامن فقط
with torch.no_grad():
    before, after = model(tokens)[0], model(changed)[0]
print("positions 0-6 unchanged after editing token 7:", torch.allclose(before[:7], after[:7]))
print("position 7 itself changed:", not torch.allclose(before[7], after[7]))

def train(causal, steps=300):
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(32, 2, 64, dropout=0.0, batch_first=True)
    embed, position, out = nn.Embedding(10, 32), nn.Embedding(16, 32), nn.Linear(32, 10)
    parts = nn.ModuleList([embed, position, layer, out])
    optimizer = torch.optim.Adam(parts.parameters(), 3e-3)
    generator = torch.Generator().manual_seed(0)
    for step in range(steps):
        x = torch.randint(0, 10, (64, 16), generator=generator)     # رموز عشوائية: لا شيء يمكن تعلمه
        inputs = x[:, :-1]
        future = nn.Transformer.generate_square_subsequent_mask(15) if causal else None
        logits = out(layer(embed(inputs) + position(torch.arange(15)), src_mask=future, is_causal=causal))
        loss = nn.functional.cross_entropy(logits.reshape(-1, 10), x[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()

cheat, honest = train(False), train(True)
print(f"random tokens, best possible honest loss ln(10) = {torch.log(torch.tensor(10.0)):.2f}")
print("without mask: loss far below ln(10), the model copies the answer:", cheat < 1.0)
print("with mask: loss stays near ln(10):", abs(honest - 2.30) < 0.1)
```

```text
causal mask (1 = may look):
 tensor([[1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1]], dtype=torch.int32)
positions 0-6 unchanged after editing token 7: True
position 7 itself changed: True
random tokens, best possible honest loss ln(10) = 2.30
without mask: loss far below ln(10), the model copies the answer: True
with mask: loss stays near ln(10): True
```

القناع مثلث سفلي. وفي نموذج المختبر، تغيير الرمز الثامن لم يغير مخرجات المواضع السابقة إطلاقًا. والتجربة الأخيرة تعلم على رموز عشوائية لا يمكن التنبؤ بها: أفضل خسارة صادقة هي $\ln 10 = 2.30$. النموذج بلا قناع نزل إلى 0.16 على جهازنا لأنه ينسخ الرمز التالي من مدخله، والنموذج بالقناع بقي عند 2.31. خسارة منخفضة جدًا في التدريب علامة إنذار، لا نجاح.

## أخطاء شائعة

- **قناع في طبقة واحدة ونسيانه في أخرى.** يكفي تسرب واحد لإفساد كل شيء.
- **تصفير الأوزان بعد softmax.** الصف لا يعود مجموعه واحدًا.
- **قناع مقلوب (مثلث علوي).** يرى كل موضع المستقبل فقط.
- **الاحتفال بخسارة تدريب قريبة من الصفر.** افحص التسرب أولًا.
- **إزاحة الأهداف بشكل خاطئ.** المدخل الرموز 0 إلى $n-1$، والهدف 1 إلى $n$.

## تمارين

**1.** كم خانة يحجبها القناع في جملة من 4 مواضع؟

<details>
<summary>الحل</summary>

الخانات فوق القطر: $4 \times 3 / 2 = 6$ من 16.

</details>

**2.** درجات صف $[2, 2, 5]$ والقناع يحجب الثالث. ما الأوزان؟

<details>
<summary>الحل</summary>

$[0.5, 0.5, 0]$: الدرجتان الباقيتان متساويتان.

</details>

**3.** لماذا كانت أفضل خسارة صادقة $\ln 10$؟

<details>
<summary>الحل</summary>

لأن الرموز عشوائية منتظمة على 10 قيم، فأفضل تنبؤ احتمال $1/10$ لكل رمز، وسالب لوغاريتمه $\ln 10$.

</details>

## الخلاصة

- القناع السببي يمنع كل موضع من رؤية ما بعده.
- نضع $-\infty$ قبل softmax فيصير الوزن صفرًا بالضبط.
- اختبرنا أن تغيير رمز لاحق لا يغير المخرجات السابقة.
- بلا قناع، قسنا خسارة 0.16 على رموز عشوائية: غش لا تعلم.

## المراجع

1. Vaswani et al. (2017)، [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Radford et al. (2018)، [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
3. Karpathy، [nanoGPT](https://github.com/karpathy/nanoGPT)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/06-causal-masking.md) · [السابق: كتلة المحول كاملة](../10-transformers/05-transformer-block.md) · [التالي: BERT وGPT وT5](../10-transformers/07-encoder-decoder.md)
<!-- /nav -->
