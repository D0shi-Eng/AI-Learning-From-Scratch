<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/01-why-attention.md) · [السابق: RNN وLSTM](../09-nlp/07-rnn-and-lstm.md) · [التالي: Self-Attention بالحساب اليدوي](../10-transformers/02-self-attention.md)
<!-- /nav -->

# لماذا احتجنا إلى الانتباه؟

## ماذا ستتعلم

- لماذا تعجز الشبكات المتكررة عن الاعتماديات البعيدة، وكيف يحلها الانتباه.
- الفكرة الأساسية: كل موضع ينظر مباشرة إلى كل المواضع ويختار ما يحتاجه.
- إعادة تجربة الذاكرة من الوحدة السابقة بطبقة انتباه واحدة.

## المشكلة

في الدرس الأخير من الوحدة 09 قسنا أن LSTM تتذكر الرمز الأول عبر 20 خطوة وتفشل عبر 50. السبب أن المعلومة تمر خطوة بخطوة عبر حالة واحدة ثابتة الحجم، وكل خطوة تضيف ضجيجًا وتأخذ من التدرج. ومشكلة ثانية: القراءة متسلسلة، فلا تستطيع البطاقة الرسومية معالجة الكلمة العاشرة قبل التاسعة. في 2017 اقترح باحثون في Google بنية تتخلى عن التكرار تمامًا وتعتمد على الانتباه وحده، وسموها المحول (Transformer). كل النماذج اللغوية الكبيرة اليوم مبنية عليها.

## مثال من الحياة

طالب يراجع للامتحان. الطريقة المتكررة: يقرأ الكتاب مرة واحدة من أوله، ويحاول أن يحمل كل شيء في ذاكرته حتى يصل إلى السؤال. الطريقة بالانتباه: الكتاب مفتوح أمامه، وعند كل سؤال يقلب مباشرة إلى الصفحة التي تهمه. المسافة بين السؤال والصفحة لم تعد مهمة، المهم أن يعرف أين يبحث.

## الفكرة بالرسم

```mermaid
flowchart RL
    subgraph RNN["المتكررة: سلسلة"]
        A1["x₁"] --> A2["x₂"] --> A3["..."] --> A4["x₅₀"]
    end
    subgraph ATT["الانتباه: اتصال مباشر"]
        B4["x₅₀"] -.-> B1["x₁"]
        B4 -.-> B2["x₂"]
        B4 -.-> B3["..."]
    end
```

## الشرح

**طول المسار.** في الشبكة المتكررة، لتصل معلومة من الموضع 1 إلى الموضع 50، تمر عبر 49 عملية متتالية. في الانتباه، الموضع 50 يحسب علاقته بالموضع 1 مباشرة في عملية واحدة. طول المسار بين أي موضعين صار 1 بدل المسافة بينهما، والتدرج يعود عبر هذا المسار القصير دون أن يتلاشى.

**كيف يختار؟** كل موضع يصنع «سؤالًا» (query)، وكل موضع يعرض «عنوانًا» (key). نقارن السؤال بكل العناوين بحاصل الضرب النقطي، ونحول النتائج إلى أوزان مجموعها واحد بـsoftmax. ثم نأخذ متوسطًا موزونًا من «قيم» (values) المواضع. إذا تعلم النموذج أن الموضع الأول مهم، يعطيه وزنًا كبيرًا مهما بعد. سنحسب هذا يدويًا في الدرس التالي.

**التوازي.** حساب الانتباه لكل المواضع ضرب مصفوفات واحد كبير، لا حلقة خطوة بخطوة. هذا ما جعل تدريب نماذج بمليارات المعاملات على تريليونات الرموز ممكنًا على البطاقات الرسومية. الثمن: كل موضع يقارن نفسه بكل المواضع، فالكلفة تكبر بمربع طول السلسلة. سنعود إلى هذا في درس الانتباه الفعال.

**الموضع.** الانتباه وحده لا يعرف الترتيب: يرى المواضع كمجموعة. لذلك نضيف إلى كل رمز تمثيلًا لموضعه. في تجربتنا نستخدم تضمين موضع متعلمًا، كما في نموذج الوحدة 16، وسنشرح البدائل في درس ترميز الموضع.

## احسبها بيدك

افترض أن الموضع الأخير يعطي الموضع الأول درجة 5، وكل موضع آخر من 49 درجة 0. بعد softmax: وزن الأول $e^5 / (e^5 + 49) = 148.4 / 197.4 = 0.75$. لو كانت السلسلة 200 موضع: $148.4 / (148.4 + 199) = 0.43$. الوزن يقل مع الطول لأن الضجيج كثير، لكن النموذج يستطيع رفع الدرجة إلى 8 مثلًا: $e^8 = 2981$، فيصير الوزن $2981 / 3180 = 0.94$.

## جرّبها بالكود

```python
import torch
from torch import nn

def task(n, length, generator):
    x = torch.randint(2, 10, (n, length), generator=generator)
    first = torch.randint(0, 2, (n,), generator=generator)
    x[:, 0] = first
    return x, first

class Looker(nn.Module):
    def __init__(self, length, width=32):
        super().__init__()
        self.embed = nn.Embedding(10, width)
        self.position = nn.Embedding(length, width)            # تضمين موضع متعلم
        self.attention = nn.MultiheadAttention(width, 1, batch_first=True)
        self.out = nn.Linear(width, 2)
    def forward(self, x):
        h = self.embed(x) + self.position(torch.arange(x.shape[1]))
        y, weights = self.attention(h[:, -1:], h, h)            # الموضع الأخير يسأل كل المواضع
        return self.out(y[:, 0]), weights[:, 0]

for length in (5, 20, 50, 200):
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    model = Looker(length)
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    for step in range(600):
        x, y = task(64, length, generator)
        loss = nn.functional.cross_entropy(model(x)[0], y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x, y = task(1000, length, torch.Generator().manual_seed(1))
    with torch.no_grad():
        logits, weights = model(x)
    accuracy = (logits.argmax(1) == y).float().mean().item()
    share = weights[:, 0].mean().item()
    print(f"distance {length:3}: {'remembers' if accuracy > 0.95 else 'fails'}, "
          f"most weight on the first token: {share > 1 / 3}, more than uniform 1/{length}: {share > 1 / length}")
```

```text
distance   5: remembers, most weight on the first token: True, more than uniform 1/5: True
distance  20: remembers, most weight on the first token: True, more than uniform 1/20: True
distance  50: remembers, most weight on the first token: True, more than uniform 1/50: True
distance 200: remembers, most weight on the first token: True, more than uniform 1/200: True
```

بالحجم الصغير نفسه وعدد خطوات التدريب نفسه الذي فشلت فيه LSTM على مسافة 50، تتذكر طبقة انتباه واحدة على كل المسافات، حتى 200. على جهازنا كان وزن الموضع الأول نحو 1.0 على المسافتين القصيرتين، و0.85 على 50، و0.5 على 200: النموذج يضع نصف انتباهه على موضع واحد من مئتين، أي مئة ضعف حصته المنتظمة. والدقة كاملة لأن هذا يكفي لتغلب المعلومة على الضجيج.

## أخطاء شائعة

- **نسيان ترميز الموضع.** بدونه لا يعرف النموذج أي رمز هو الأول.
- **ظن أن الانتباه مجاني.** الكلفة تكبر بمربع الطول.
- **مقارنة نموذجين بأحجام أو خطوات تدريب مختلفة.** ثبّت كل شيء عدا البنية.
- **تفسير أوزان الانتباه كتفسير كامل لقرار النموذج.** هي جزء من الحساب فقط.
- **ظن أن المحول بلا أي تسلسل.** التوليد ما زال رمزًا بعد رمز؛ التدريب وحده متوازٍ.

## تمارين

**1.** كم عملية متتالية يمر بها التدرج بين الموضع 1 والموضع 1000 في RNN، وكم في الانتباه؟

<details>
<summary>الحل</summary>

999 في RNN، وعملية واحدة في طبقة الانتباه.

</details>

**2.** درجة الموضع المهم 6 وبقية 99 موضعًا صفر. ما وزنه بعد softmax؟

<details>
<summary>الحل</summary>

$e^6 = 403.4$، والوزن $403.4 / 502.4 = 0.80$.

</details>

**3.** إذا ضاعفنا طول السلسلة، كم تتضاعف كلفة مقارنات الانتباه؟

<details>
<summary>الحل</summary>

أربع مرات، لأن عدد الأزواج يساوي مربع الطول.

</details>

## الخلاصة

- المتكررة تمرر المعلومة خطوة بخطوة فتنساها، وتقرأ بالتسلسل.
- الانتباه يربط كل موضعين مباشرة، ويُحسب كله بضرب مصفوفات.
- قسنا: طبقة انتباه واحدة تتذكر على مسافة 200 حيث فشلت LSTM عند 50.
- الثمن كلفة تكبر بمربع الطول، والحاجة إلى ترميز الموضع.

## المراجع

1. Bahdanau, Cho & Bengio (2014)، [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
2. Vaswani et al. (2017)، [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
3. Alammar (2018)، [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/10-transformers/01-why-attention.md) · [السابق: RNN وLSTM](../09-nlp/07-rnn-and-lstm.md) · [التالي: Self-Attention بالحساب اليدوي](../10-transformers/02-self-attention.md)
<!-- /nav -->
