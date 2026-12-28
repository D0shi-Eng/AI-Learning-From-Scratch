<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/04-deep-q-networks.md) · [السابق: Q-Learning من الصفر](../15-reinforcement-learning/03-q-learning.md) · [التالي: تدرج السياسة](../15-reinforcement-learning/05-policy-gradients.md)
<!-- /nav -->

# DQN

## ماذا ستتعلم

- لماذا لا يكفي جدول Q للحالات المستمرة، وكيف تحل محله شبكة عصبية.
- حيلتا DQN اللتان جعلتاه يعمل: ذاكرة إعادة التجربة والشبكة الهدف.
- تدريب DQN على عربة تحمل عمودًا، وملاحظة عدم استقراره بأرقام حقيقية.

## المشكلة

جدول Q في الدرس السابق كان فيه 48 حالة. لكن عربة تحمل عمودًا لها أربعة أرقام مستمرة: الموضع والسرعة والزاوية والسرعة الزاوية. عدد الحالات لا نهائي، ولن نزور الحالة نفسها مرتين أبدًا. وفي ألعاب الفيديو، الحالة صورة الشاشة. نحتاج دالة تعمم: حالتان متشابهتان يجب أن تكون قيمتاهما متشابهتين. هذا ما تفعله الشبكات العصبية.

## مثال من الحياة

لاعب شطرنج خبير لا يحفظ كل وضع ممكن للرقع، فعددها أكبر من ذرات الكون. بل تعلم «الإحساس» بالأوضاع: هذا الوضع يشبه أوضاعًا رأيتها وكانت جيدة. الشبكة العصبية تعطي الوكيل هذا الإحساس: ترى حالة جديدة فتقدر قيمتها من حالات تشبهها.

## الفكرة بالرسم

```mermaid
flowchart LR
    E["البيئة"] -->|"(s, a, r, s′)"| B["ذاكرة إعادة التجربة: 20 ألف خطوة"]
    B -->|"دفعة عشوائية"| Q["شبكة Q: تتدرب كل خطوة"]
    T["الشبكة الهدف: نسخة مجمدة"] -->|"r + γ·max Q_target(s′)"| Q
    Q -.->|"نسخ كل 500 خطوة"| T
```

## الشرح

**الشبكة بدل الجدول.** الشبكة تأخذ الحالة وتخرج قيمة Q لكل فعل دفعة واحدة. نتعلمها بالانحدار: الهدف $r + \gamma \max_{a'} Q(s', a')$ كما في Q-learning، والخسارة الفرق بين التنبؤ والهدف. فكرة بسيطة، لكنها فشلت لسنوات لأن التدريب كان ينفجر.

**ذاكرة إعادة التجربة.** الخطوات المتتالية مترابطة جدًا: حالة كل خطوة تشبه سابقتها. التدريب عليها بالترتيب يشبه أن تدرس فصلًا واحدًا من الكتاب أسبوعًا كاملًا، فتنسى الباقي. الحل: نحفظ آخر آلاف الخطوات في ذاكرة، ونتدرب على دفعات عشوائية منها. هكذا تختلط التجارب القديمة والحديثة، وكل تجربة تُستعمل مرات كثيرة.

**الشبكة الهدف.** الهدف $r + \gamma \max Q(s')$ يُحسب بالشبكة نفسها التي نتدربها. كل تحديث يحرك الهدف، كأنك تطارد ظلك. الحل: نسخة ثانية من الشبكة تُجمد وتُستعمل لحساب الأهداف، وتُحدث بنسخ الشبكة الأصلية كل بضع مئات من الخطوات. الهدف ثابت لفترة، فيستقر التعلم.

**DQN.** بهاتين الحيلتين، تعلم DQN من DeepMind عام 2015 أن يلعب 49 لعبة أتاري من صور الشاشة وحدها، وتفوق على الإنسان في أكثر من نصفها، بالشبكة نفسها والإعدادات نفسها لكل الألعاب. ورغم ذلك، يبقى DQN حساسًا وغير مستقر، كما سنرى بأرقامنا.

## احسبها بيدك

دفعة فيها خطوة: $r = 1$، و$\gamma = 0.99$، والشبكة الهدف تعطي للحالة التالية $[20, 25]$، فالهدف $1 + 0.99 \times 25 = 25.75$. الشبكة تتنبأ $Q(s, a) = 22$، والخطأ $3.75$. ولو كانت الحالة التالية سقوطًا، فالهدف $1$ فقط، لأن السقوط لا مستقبل له. أما بلوغ الحد الأقصى للزمن فليس سقوطًا: العمود كان سيبقى قائمًا، فلا نصفر المستقبل.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn
from labs.cartpole import CartPole, evaluate

torch.set_num_threads(1)                                      # التعلم المعزز حساس لأصغر فرق حسابي؛ خيط واحد يثبت النتيجة على الجهاز نفسه

rng = np.random.default_rng(0)
print(f"random policy keeps the pole up about {evaluate(lambda o: int(rng.integers(2))):.0f} steps (the maximum is 500)")

def network():
    return nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

torch.manual_seed(0)
q, target = network(), network()
target.load_state_dict(q.state_dict())
optimizer = torch.optim.Adam(q.parameters(), 1e-3)
memory, env = [], CartPole(0)
observation, history = env.reset(), []
greedy = lambda o: int(q(torch.tensor(o)).argmax())
for step in range(1, 25001):
    epsilon = max(0.05, 1 - step / 10000)                     # استكشاف يتناقص من 100% إلى 5%
    action = int(rng.integers(2)) if rng.random() < epsilon else greedy(observation)
    nxt, reward, done = env.step(action)
    memory.append((observation, action, reward, nxt, done and env.fell()))   # السقوط وحده نهاية بلا مستقبل
    memory = memory[-20000:]
    observation = env.reset() if done else nxt
    if step > 1000:
        batch = [memory[i] for i in rng.integers(0, len(memory), 64)]        # دفعة عشوائية من الذاكرة
        states, actions, rewards, nexts, ends = (torch.tensor(np.array(column), dtype=torch.float32) for column in zip(*batch))
        with torch.no_grad():
            goal = rewards + 0.99 * (1 - ends) * target(nexts).max(1).values    # الهدف من الشبكة المجمدة
        predicted = q(states).gather(1, actions.long()[:, None])[:, 0]
        loss = nn.functional.smooth_l1_loss(predicted, goal)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if step % 500 == 0:
        target.load_state_dict(q.state_dict())
    if step % 2500 == 0:
        history.append(evaluate(greedy))
print(f"evaluated {len(history)} times during training")
print("the best evaluation reached 195+ steps (the classic 'solved' level):", max(history) >= 195)
print("a one-line hand rule (push toward the lean) scores:", evaluate(lambda o: int(o[2] + 0.5 * o[3] > 0)))
```

```text
random policy keeps the pole up about 27 steps (the maximum is 500)
evaluated 10 times during training
the best evaluation reached 195+ steps (the classic 'solved' level): True
a one-line hand rule (push toward the lean) scores: 500.0
```

السياسة العشوائية تُبقي العمود نحو 27 خطوة. وDQN تجاوز مستوى 195 خطوة الذي يُعد حلًا للمسألة في بعض تقييماته. لكن المهم هو المنحنى كله. هذه تقييمات DQN كل 2,500 خطوة على جهازنا:

<!-- skip: reinforcement learning curves change with tiny floating-point differences between machines -->
```python
print("evaluations every 2500 steps:", [round(h) for h in history])
```

```text
evaluations every 2500 steps: [9, 176, 245, 194, 114, 100, 99, 222, 115, 278]
```

المنحنى يصعد ويهبط: سياسة جيدة في تقييم ثم أسوأ في التالي، رغم استمرار التدريب. هذا عدم استقرار DQN الشهير: تحسين تقدير Q في منطقة يفسده في أخرى، والسياسة تتبع أكبر قيمة فتقفز. لهذا يحتفظ الممارسون بأفضل نسخة أثناء التدريب، وطُورت تحسينات مثل Double DQN. ولاحظ أيضًا: قاعدة يدوية من سطر واحد تبلغ الحد الأقصى 500. قيمة التعلم المعزز ليست في هذه المسألة البسيطة، بل في المسائل التي لا نعرف قاعدتها، مثل لعب أتاري من البكسلات.

## أخطاء شائعة

- **التدريب على الخطوات بترتيبها.** الترابط يفسد التعلم؛ استعمل ذاكرة إعادة التجربة.
- **حساب الهدف بالشبكة نفسها.** هدف متحرك؛ استعمل شبكة هدف مجمدة.
- **اعتبار انتهاء الوقت سقوطًا.** يعلم النموذج أن الحالات الجيدة بلا مستقبل.
- **الحكم على DQN بآخر تقييم وحده.** المنحنى يتأرجح؛ احفظ أفضل نسخة.
- **استعمال التعلم المعزز حيث تكفي قاعدة معروفة.** أبسط وأكثر موثوقية.

## تمارين

**1.** الهدف لخطوة بـ$r = 1$ و$\gamma = 0.9$ وقيم الهدف للحالة التالية $[4, 6]$؟

<details>
<summary>الحل</summary>

$1 + 0.9 \times 6 = 6.4$.

</details>

**2.** كم مرة في المتوسط تُستعمل كل خطوة في التدريب إذا كانت الذاكرة 20,000 والدفعة 64 خطوة ونتدرب مرة كل خطوة؟

<details>
<summary>الحل</summary>

كل خطوة تبقى 20,000 خطوة في الذاكرة، وفي كل خطوة نسحب 64 من 20,000: $20000 \times 64 / 20000 = 64$ مرة تقريبًا.

</details>

**3.** لماذا تحتاج DQN إلى استكشاف رغم أنها تتعلم من الذاكرة؟

<details>
<summary>الحل</summary>

لأن الذاكرة لا تحوي إلا ما جربه الوكيل؛ بلا استكشاف لا تدخلها تجارب جديدة.

</details>

## الخلاصة

- DQN: شبكة عصبية تقدر Q للحالات المستمرة.
- ذاكرة إعادة التجربة تكسر الترابط، والشبكة الهدف تثبت الهدف.
- قسنا: DQN بلغ مستوى الحل، لكن منحناه تأرجح بوضوح.
- قاعدة يدوية تحل هذه المسألة؛ قيمة DQN في المسائل المجهولة القاعدة.

## المراجع

1. Mnih et al. (2015)، [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236)
2. van Hasselt, Guez & Silver (2015)، [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461)
3. Barto, Sutton & Anderson (1983)، [Neuronlike adaptive elements that can solve difficult learning control problems](https://doi.org/10.1109/TSMC.1983.6313077)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/04-deep-q-networks.md) · [السابق: Q-Learning من الصفر](../15-reinforcement-learning/03-q-learning.md) · [التالي: تدرج السياسة](../15-reinforcement-learning/05-policy-gradients.md)
<!-- /nav -->
