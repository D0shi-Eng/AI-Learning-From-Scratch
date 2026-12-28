<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/07-rnn-and-lstm.md) · [السابق: نماذج N-gram](../09-nlp/06-ngram-models.md) · [التالي: لماذا احتجنا إلى الانتباه؟](../10-transformers/01-why-attention.md)
<!-- /nav -->

# RNN وLSTM

## ماذا ستتعلم

- الشبكة المتكررة (RNN): ذاكرة تمر من خطوة إلى خطوة.
- لماذا تنسى RNN، وكيف تحل LSTM ذلك بالبوابات.
- تجربة ذاكرة حقيقية: متى تتذكر كل منهما ومتى تفشل.

## المشكلة

نموذج N-gram يتذكر كلمتين أو ثلاثًا. لكن معنى الجملة قد يعتمد على كلمة بعيدة: «الطالبة التي درست في المكتبة طوال الليل قبل الامتحان ... نجحت». لنعرف أن الفعل مؤنث، نحتاج إلى تذكر «الطالبة» عبر عشر كلمات. نحتاج إلى نموذج يقرأ الكلمات واحدة بعد أخرى، ويحمل ذاكرة معه.

## مثال من الحياة

قراءة رواية: لا تعيد قراءة الكتاب من أوله مع كل صفحة، بل تحمل في ذهنك ملخصًا يتحدث مع كل جملة. لكن الملخص محدود: تفاصيل الفصل الأول تضيع إذا لم تكن مهمة. والقارئ الماهر يقرر ما يستحق التذكر وما يمكن نسيانه.

## الفكرة بالرسم

```mermaid
flowchart TB
    X1["x₁"] --> H1["h₁"]
    H1 --> H2["h₂"]
    X2["x₂"] --> H2
    H2 --> H3["h₃"]
    X3["x₃"] --> H3
    H3 --> O["التنبؤ"]
```

## الشرح

**RNN.** في كل خطوة، تأخذ الشبكة الكلمة الحالية $x_t$ والحالة السابقة $h_{t-1}$، وتحسب حالة جديدة: $h_t = \tanh(W x_t + U h_{t-1} + b)$. الأوزان نفسها في كل خطوة. الحالة $h_t$ هي ذاكرة كل ما قُرئ حتى الآن، مضغوطة في متجه ثابت الطول.

**النسيان.** للتعلم، يعود التدرج عبر الخطوات كلها، ويُضرب في $U$ ومشتقة $\tanh$ في كل خطوة. هذا تلاشي التدرج الذي رأيناه في الشبكات العميقة، لكن العمق هنا هو طول الجملة. بعد عشرين خطوة، لا يصل من الكلمة الأولى شيء يذكر، فلا تتعلم الشبكة أنها مهمة.

**LSTM.** تضيف «خلية ذاكرة» $c_t$ تمر من خطوة إلى أخرى بالجمع لا بالضرب، مع ثلاث بوابات بين 0 و1: بوابة النسيان تقرر كم نحتفظ من الذاكرة القديمة، وبوابة الإدخال كم نضيف من الجديد، وبوابة الإخراج كم نكشف منها. إذا أبقت بوابة النسيان قيمتها قريبة من 1، تمر المعلومة والتدرج عبر خطوات كثيرة دون أن يتلاشيا، كما في الاتصال المتبقي.

**التجربة.** مهمة بسيطة تقيس الذاكرة وحدها: الرمز الأول في السلسلة 0 أو 1، ثم يأتي ضجيج عشوائي بطول $L$، وفي النهاية يجب أن تقول الشبكة ما كان الرمز الأول. التخمين يعطي 50%. نجرب $L$ يساوي 5 و20 و50، بالحجم والتدريب نفسيهما.

## احسبها بيدك

إذا كانت مشتقة كل خطوة في RNN نحو 0.7، فبعد 20 خطوة يصل $0.7^{20} = 0.0008$ من التدرج، وبعد 50 خطوة $0.7^{50} = 1.8 \times 10^{-8}$. في LSTM، إذا كانت بوابة النسيان 0.98، فبعد 20 خطوة يبقى $0.98^{20} = 0.67$ من الذاكرة، وبعد 50 خطوة $0.98^{50} = 0.36$. لكن على الشبكة أن تتعلم إبقاء البوابة قريبة من واحد، وهذا يصعب كلما طالت المسافة.

## جرّبها بالكود

```python
import torch
from torch import nn

def task(n, length, generator):
    x = torch.randint(2, 10, (n, length), generator=generator)    # ضجيج من الرموز 2 إلى 9
    first = torch.randint(0, 2, (n,), generator=generator)
    x[:, 0] = first
    return x, first

class Reader(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.embed = nn.Embedding(10, 16)
        self.rnn = (nn.LSTM if kind == "lstm" else nn.RNN)(16, 32, batch_first=True)
        self.out = nn.Linear(32, 2)
    def forward(self, x):
        states, _ = self.rnn(self.embed(x))
        return self.out(states[:, -1])            # نحكم من الحالة الأخيرة فقط

results = {}
for length in (5, 20, 50):
    for kind in ("rnn", "lstm"):
        torch.manual_seed(0)
        generator = torch.Generator().manual_seed(0)
        model = Reader(kind)
        optimizer = torch.optim.Adam(model.parameters(), 3e-3)
        for step in range(600):
            x, y = task(64, length, generator)
            loss = nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        x, y = task(1000, length, torch.Generator().manual_seed(1))
        with torch.no_grad():
            results[kind, length] = (model(x).argmax(1) == y).float().mean().item()

for length in (5, 20, 50):
    verdict = lambda a: "remembers" if a > 0.95 else "guesses" if a < 0.6 else "partly"
    print(f"distance {length:2}: rnn {verdict(results['rnn', length])}, lstm {verdict(results['lstm', length])}")
```

```text
distance  5: rnn remembers, lstm remembers
distance 20: rnn guesses, lstm remembers
distance 50: rnn guesses, lstm guesses
```

على مسافة 5 تتذكر الشبكتان. على مسافة 20 فشلت RNN وعادت إلى التخمين (48.7% على جهازنا)، وتذكرت LSTM تمامًا (100%). وعلى مسافة 50 فشلت الاثنتان في 600 خطوة تدريب. LSTM أطالت الذاكرة كثيرًا لكنها لم تجعلها بلا حد. والقراءة كلمة بعد كلمة بطيئة ولا تتوازى، لأن كل خطوة تنتظر السابقة. هاتان المشكلتان قادتا إلى فكرة الانتباه في الوحدة التالية: أن تنظر كل كلمة إلى كل الكلمات السابقة مباشرة.

## أخطاء شائعة

- **استخدام كل الحالات بدل الأخيرة دون قصد.** `states` فيها حالة لكل خطوة.
- **نسيان `batch_first=True`.** PyTorch يتوقع الطول أولًا افتراضيًا.
- **سلاسل طويلة جدًا دون قص التدرج.** التدرج قد ينفجر بدل أن يتلاشى.
- **الحكم على الذاكرة من مهمة يمكن حلها بالإحصاء المحلي.** صمم مهمة تحتاج إلى الذاكرة فعلًا.
- **ظن أن LSTM تتذكر أي مسافة.** قسنا فشلها عند 50.

## تمارين

**1.** كم معاملًا في `nn.RNN(16, 32)`؟

<details>
<summary>الحل</summary>

$W$: $32 \times 16$، و$U$: $32 \times 32$، وانحيازان بـ32: $512 + 1024 + 64 = 1600$.

</details>

**2.** ولماذا LSTM بالحجم نفسه أكبر بأربع مرات؟

<details>
<summary>الحل</summary>

لأنها تحسب أربعة أشياء بالأوزان نفسها الشكل: ثلاث بوابات والقيمة المرشحة، فـ$4 \times 1600 = 6400$.

</details>

**3.** بوابة نسيان قيمتها 0.9 ثابتة. كم يبقى من الذاكرة بعد 30 خطوة؟

<details>
<summary>الحل</summary>

$0.9^{30} = 0.042$، أي نحو 4%.

</details>

## الخلاصة

- RNN تقرأ خطوة بخطوة وتحمل حالة.
- التدرج يتلاشى عبر الخطوات فتنسى RNN.
- LSTM تحمي الذاكرة ببوابات وجمع بدل الضرب.
- قسنا: على مسافة 20، RNN تخمن وLSTM تتذكر. وعلى 50 تفشل الاثنتان.

## المراجع

1. Elman (1990)، [Finding Structure in Time](https://doi.org/10.1207/s15516709cog1402_1)
2. Hochreiter & Schmidhuber (1997)، [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735)
3. Bengio, Simard & Frasconi (1994)، [Learning long-term dependencies with gradient descent is difficult](https://doi.org/10.1109/72.279181)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/09-nlp/07-rnn-and-lstm.md) · [السابق: نماذج N-gram](../09-nlp/06-ngram-models.md) · [التالي: لماذا احتجنا إلى الانتباه؟](../10-transformers/01-why-attention.md)
<!-- /nav -->
