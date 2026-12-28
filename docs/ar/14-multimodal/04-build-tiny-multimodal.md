<!-- nav -->
[الفهرس](README.md) · [English](../../en/14-multimodal/04-build-tiny-multimodal.md) · [السابق: نماذج اللغة والرؤية](../14-multimodal/03-vision-language-models.md) · [التالي: الوكيل والبيئة والمكافأة](../15-reinforcement-learning/01-agent-and-reward.md)
<!-- /nav -->

# ابنِ نموذجًا صغيرًا متعدد الوسائط

## ماذا ستتعلم

- بناء نموذج صغير يجيب عن أسئلة حول الصور (VQA) من الصفر.
- دمج الصورة والسؤال بضرب المتجهات، ولماذا يعمل.
- اختبار «النموذج الأعمى»: هل يستعمل نموذجنا الصورة فعلًا؟

## المشكلة

نريد نموذجًا تعطيه صورة وسؤالًا، فيعطي جوابًا: «ما هذا الرقم؟»، «هل هو فردي؟»، «هل هو كبير؟». الجواب يعتمد على الاثنين معًا: الصورة نفسها تعطي أجوبة مختلفة لأسئلة مختلفة. وهناك فخ معروف في أبحاث VQA: نماذج تحصل على دقة عالية دون أن تنظر إلى الصورة، لأنها تتعلم أنماطًا في الأسئلة وحدها، مثل «هل يوجد...؟ ← نعم» غالبًا.

## مثال من الحياة

طالب في امتحان اختيار من متعدد اكتشف أن الجواب «ج» صحيح في نصف الأسئلة. يحصل على 50% دون أن يقرأ سؤالًا واحدًا. لتعرف هل فهم المادة فعلًا، قارن درجته بدرجة من يجيب «ج» دائمًا. النموذج الأعمى هو هذا المعيار.

## الفكرة بالرسم

```mermaid
flowchart LR
    I["صورة الرقم"] --> E["مشفر صورة: 64"]
    Q["السؤال: «هل هو فردي؟»"] --> W["تضمين السؤال: 64"]
    E --> M["ضرب عنصر بعنصر"]
    W --> M
    M --> H["رأس: 12 جوابًا ممكنًا"]
```

## الشرح

**المهمة.** ثلاثة أسئلة على صور الأرقام: «ما هذا الرقم؟» وجوابه من 0 إلى 9، و«هل هو فردي؟» و«هل هو كبير؟» وجوابهما «نعم» أو «لا». المجموع 12 جوابًا ممكنًا، ونعامل المهمة كتصنيف إلى هذه الأجوبة، كما تفعل كثير من أنظمة VQA بقائمة أجوبة شائعة.

**الدمج بالضرب.** مشفر الصورة يعطي متجهًا من 64 رقمًا، وكل سؤال له تضمين من 64 رقمًا. نضربهما عنصرًا بعنصر. لماذا الضرب لا اللصق؟ لأن الضرب يجعل السؤال «يختار» أي خصائص الصورة تهم: تضمين «هل هو فردي؟» يمكن أن يضخم الخصائص المتعلقة بالفردية ويصفر الباقي. هذا شكل بسيط من «الانتباه»، والنماذج الكبيرة تفعل الشيء نفسه بالانتباه المتقاطع بين رموز السؤال ورموز الصورة.

**النموذج الأعمى.** ندرب النموذج نفسه مرتين: مرة بالصورة، ومرة نستبدل متجه الصورة بثابت لا يحمل أي معلومة. النموذج الأعمى يتعلم أفضل ما يمكن من السؤال وحده: الجواب الأكثر شيوعًا لكل سؤال. الفرق بين النموذجين هو ما تضيفه الصورة فعلًا. أي نموذج VQA يجب أن يُقارن بهذا الحد الأدنى.

**من هنا إلى النماذج الكبيرة.** نموذجنا يعرف ثلاثة أسئلة واثني عشر جوابًا. النماذج الحقيقية تقرأ السؤال بنموذج لغوي، فتفهم أي صياغة، وتولد الجواب نصًا حرًا، وترى الصورة كمئات الرموز كما في الدرس السابق. لكن الأجزاء هي نفسها: مشفر للصورة، وتمثيل للسؤال، ودمج يجعل السؤال يوجه النظر إلى الصورة، ورأس يخرج الجواب.

## احسبها بيدك

متجه الصورة (مبسط إلى 4 أرقام): $[0.9, 0.1, 0.8, 0.0]$، حيث الرقم الأول يتعلق بالفردية والثالث بالحجم. تضمين «هل هو فردي؟»: $[1, 0, 0, 0]$، والضرب $[0.9, 0, 0, 0]$: يبقى ما يخص الفردية فقط. تضمين «هل هو كبير؟»: $[0, 0, 1, 0]$، والضرب $[0, 0, 0.8, 0]$. الصورة نفسها، والسؤال اختار ما يهم.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

QUESTIONS = ("what digit is this", "is it odd", "is it large")
ANSWERS = tuple(str(d) for d in range(10)) + ("yes", "no")
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split((X / 16).astype(np.float32), y, test_size=0.3, random_state=0)

def answer(question, digit):
    if question == 0:
        return digit
    true = digit % 2 == 1 if question == 1 else digit >= 5
    return 10 if true else 11

class TinyVQA(nn.Module):
    def __init__(self, blind=False):
        super().__init__()
        self.blind = blind
        self.image = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
        self.question = nn.Embedding(len(QUESTIONS), 64)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, len(ANSWERS)))
    def forward(self, images, questions):
        seen = torch.ones(len(questions), 64) if self.blind else self.image(images)   # الأعمى لا يرى إلا ثابتًا
        return self.head(seen * self.question(questions))                            # السؤال يختار خصائص الصورة

def train(blind):
    torch.manual_seed(0)
    model, rng = TinyVQA(blind), np.random.default_rng(0)
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    images = torch.tensor(X_train)
    for epoch in range(60):
        questions = torch.tensor(rng.integers(0, 3, len(y_train)))                  # سؤال عشوائي لكل صورة في كل جولة
        targets = torch.tensor([answer(int(q), d) for q, d in zip(questions, y_train)])
        for batch in torch.randperm(len(y_train)).split(64):
            loss = nn.functional.cross_entropy(model(images[batch], questions[batch]), targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model

results = {}
for blind in (True, False):
    model = train(blind)
    with torch.no_grad():
        for q, text in enumerate(QUESTIONS):
            questions = torch.full((len(y_test),), q)
            truth = torch.tensor([answer(q, d) for d in y_test])
            results[blind, q] = (model(torch.tensor(X_test), questions).argmax(1) == truth).float().mean().item()

for q, text in enumerate(QUESTIONS):
    print(f"{text!r:22} blind model {results[True, q]:.2f} | with the image over 95%: {results[False, q] > 0.95}")
print("the blind model is no better than the most common answer (at most 0.12 for digits, 0.55 for yes/no):",
      results[True, 0] <= 0.12 and results[True, 1] <= 0.55 and results[True, 2] <= 0.55)
```

```text
'what digit is this'   blind model 0.11 | with the image over 95%: True
'is it odd'            blind model 0.51 | with the image over 95%: True
'is it large'          blind model 0.53 | with the image over 95%: True
the blind model is no better than the most common answer (at most 0.12 for digits, 0.55 for yes/no): True
```

النموذج الأعمى يحصل على نحو 11% في سؤال الرقم، أي ما يعطيه اختيار الرقم الأكثر شيوعًا، ونحو 50% في سؤالي نعم/لا، أي الصدفة. والنموذج الذي يرى الصورة يتجاوز 95% في الأسئلة الثلاثة بشبكة صغيرة جدًا. الفرق الكبير يثبت أنه يستعمل الصورة فعلًا، وأن السؤال يوجهه: الصورة نفسها تعطي «7» لسؤال و«نعم» لآخر. وهذا الاختبار البسيط، مقارنة النموذج بنسخة عمياء، يكشف في الأبحاث الحقيقية نماذج «ذكية» لا تنظر إلى الصور.

## أخطاء شائعة

- **عدم مقارنة النموذج بنسخة عمياء.** دقة عالية قد تأتي من أنماط الأسئلة وحدها.
- **أسئلة غير متوازنة الأجوبة.** «نعم» في 80% من الأمثلة تعطي 80% بلا فهم.
- **دمج باللصق فقط في مهام تعتمد على السؤال.** الضرب أو الانتباه يجعل السؤال يوجه النظر.
- **قائمة أجوبة ثابتة لأسئلة مفتوحة.** النماذج الحقيقية تولد الجواب نصًا.
- **اختبار على صور رآها النموذج في التدريب.** افصل الصور، لا الأسئلة فقط.

## تمارين

**1.** أضف سؤالًا رابعًا «هل هو صفر؟». كم جوابًا ممكنًا يصبح؟ وما دقة النموذج الأعمى المتوقعة فيه؟

<details>
<summary>الحل</summary>

يبقى 12 جوابًا («نعم» و«لا» موجودان). والأعمى يجيب «لا» دائمًا فيصيب نحو 90%، لأن الصفر عُشر الصور تقريبًا.

</details>

**2.** ماذا يعني أن النموذج الكامل والأعمى متقاربان في الدقة؟

<details>
<summary>الحل</summary>

أن النموذج لا يستفيد من الصورة، والدقة تأتي من أنماط الأسئلة.

</details>

**3.** لماذا يُعد الضرب عنصرًا بعنصر شكلًا من الانتباه؟

<details>
<summary>الحل</summary>

لأن تضمين السؤال يعطي وزنًا لكل خاصية من خصائص الصورة، فيضخم ما يهم ويخفي الباقي.

</details>

## الخلاصة

- VQA: صورة وسؤال يعطيان جوابًا.
- الدمج بالضرب يجعل السؤال يختار خصائص الصورة.
- النموذج الأعمى هو الحد الأدنى الذي يجب تجاوزه.
- قسنا: الأعمى عند مستوى الصدفة، والنموذج المرئي فوق 95% في الأسئلة الثلاثة.

## المراجع

1. Antol et al. (2015)، [VQA: Visual Question Answering](https://arxiv.org/abs/1505.00468)
2. Goyal et al. (2016)، [Making the V in VQA Matter](https://arxiv.org/abs/1612.00837)
3. Agrawal et al. (2016)، [Analyzing the Behavior of Visual Question Answering Models](https://arxiv.org/abs/1606.07356)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/14-multimodal/04-build-tiny-multimodal.md) · [السابق: نماذج اللغة والرؤية](../14-multimodal/03-vision-language-models.md) · [التالي: الوكيل والبيئة والمكافأة](../15-reinforcement-learning/01-agent-and-reward.md)
<!-- /nav -->
