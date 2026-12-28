<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/05-policy-gradients.md) · [السابق: DQN](../15-reinforcement-learning/04-deep-q-networks.md) · [التالي: PPO](../15-reinforcement-learning/06-ppo.md)
<!-- /nav -->

# تدرج السياسة

## ماذا ستتعلم

- تعلم السياسة مباشرة بدل تعلم القيم.
- مبرهنة تدرج السياسة وخوارزمية REINFORCE.
- تدريب REINFORCE على عربة العمود، ورؤية تعلمه السريع وانهياره.

## المشكلة

DQN يتعلم القيم ثم يختار الفعل ذا القيمة الأعلى. لكن ماذا لو كانت الأفعال مستمرة، كزاوية مفصل روبوت؟ لا يمكن تجربة كل زاوية لإيجاد الأعلى. وأحيانًا أفضل سياسة عشوائية: في حجر-ورقة-مقص، أي سياسة ثابتة تُستغل. نريد طريقة تتعلم السياسة نفسها، احتمال كل فعل، وتحسنها مباشرة نحو عائد أكبر.

## مثال من الحياة

لاعب سلة يتدرب على الرميات: لا يحسب «قيمة» كل حركة، بل يجرب، وإذا دخلت الكرة يكرر ما فعله بثقة أكبر، وإذا أخطأ يقلل منه. كل رمية ناجحة تدفع أسلوبه قليلًا نحو الحركات التي سبقتها.

## الفكرة بالرسم

```mermaid
flowchart LR
    P["السياسة π: احتمال كل فعل"] --> E["العب محاولة كاملة"]
    E --> G["العائد من كل خطوة G_t"]
    G --> U["ارفع log π(a|s) بقدر G_t"]
    U --> P
```

## الشرح

**السياسة كشبكة.** شبكة تأخذ الحالة وتخرج احتمالًا لكل فعل (softmax). نختار الفعل بالسحب من هذه الاحتمالات، فالاستكشاف مبني فيها. والهدف: تعديل أوزان الشبكة لتعظيم العائد المتوقع.

**تدرج السياسة.** المشكلة: العائد يأتي من البيئة، ولا نستطيع اشتقاقه. مبرهنة تدرج السياسة تقول إن التدرج يساوي متوسط $\nabla \log \pi(a_t \mid s_t) \cdot G_t$. أي: لكل فعل اخترناه، ارفع لوغاريتم احتماله بقدر العائد الذي جاء بعده. فعل تلاه عائد كبير يصير أكثر احتمالًا، وفعل تلاه عائد صغير أقل.

**REINFORCE.** أبسط تطبيق: العب محاولة كاملة، واحسب $G_t$ لكل خطوة، وحدث الشبكة. والمشكلة الكبرى: التباين. عائد المحاولة الواحدة عشوائي جدًا، فالتدرج صاخب. نخفف ذلك بطرح «خط أساس»: نطبع العوائد بطرح متوسطها، فالأفعال الأفضل من المعتاد ترتفع والأسوأ تنخفض.

**عدم الاستقرار.** خطوة تحديث كبيرة قد تغير السياسة كثيرًا. إذا صارت السياسة سيئة فجأة، فكل البيانات التالية تأتي منها، وقد لا تتعافى أبدًا. هذا ما سنراه بأرقامنا، وهو الدافع المباشر لـPPO في الدرس التالي.

## احسبها بيدك

محاولة من 3 خطوات بمكافأة 1 لكل خطوة و$\gamma = 1$: $G = [3, 2, 1]$. المتوسط 2 والانحراف 0.816، فالعوائد المطبعة $[1.22, 0, -1.22]$. الفعل الأول يُرفع احتماله، والثالث يُخفض: هو الأقرب إلى السقوط. والثاني لا يتغير.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn
from labs.cartpole import CartPole, evaluate

torch.set_num_threads(1)                                      # التعلم المعزز حساس لأصغر فرق حسابي؛ خيط واحد يثبت النتيجة على الجهاز نفسه

def returns(rewards, gamma=0.99):
    out, running = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running                 # العائد من كل خطوة إلى النهاية
        out[t] = running
    return out

g = returns([1, 1, 1], gamma=1.0)
print("returns of a 3-step episode:", g, "normalised:", np.round((g - g.mean()) / g.std(), 2))

def play(env, policy):
    observation, states, actions, rewards, done = env.reset(), [], [], [], False
    while not done:
        with torch.no_grad():
            action = int(torch.multinomial(policy(torch.tensor(observation)).softmax(-1), 1))   # اسحب الفعل من الاحتمالات
        states.append(observation)
        actions.append(action)
        observation, reward, done = env.step(action)
        rewards.append(reward)
    return np.array(states), np.array(actions), np.array(rewards)

torch.manual_seed(0)
env = CartPole(0)
policy = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
optimizer = torch.optim.Adam(policy.parameters(), 1e-2)
history = []
for episode in range(1, 401):
    states, actions, rewards = play(env, policy)
    G = torch.tensor(returns(rewards), dtype=torch.float32)
    G = (G - G.mean()) / (G.std() + 1e-8)                        # خط أساس: طرح المتوسط
    log_probs = policy(torch.tensor(states)).log_softmax(-1)[torch.arange(len(actions)), torch.tensor(actions)]
    loss = -(log_probs * G).sum()                                # ارفع احتمال ما تلاه عائد أعلى
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if episode % 50 == 0:
        history.append(evaluate(lambda o: int(policy(torch.tensor(o)).argmax())))
print("REINFORCE reached 195+ steps at some evaluation:", max(history) >= 195)
```

```text
returns of a 3-step episode: [3. 2. 1.] normalised: [ 1.22  0.   -1.22]
REINFORCE reached 195+ steps at some evaluation: True
```

الحساب اليدوي مطابق: العوائد $[3, 2, 1]$ تُطبع إلى $[1.22, 0, -1.22]$. وREINFORCE تجاوز مستوى الحل (195 خطوة) في بعض تقييماته، بعشرة أسطر من الحساب. لكن انظر إلى المنحنى، تقييمًا كل 50 محاولة على جهازنا:

<!-- skip: reinforcement learning curves change with tiny floating-point differences between machines -->
```python
print("evaluations every 50 episodes:", [round(h) for h in history])
```

```text
evaluations every 50 episodes: [227, 231, 114, 102, 84, 360, 132, 109]
```

تجاوز 200 خطوة بعد مئة محاولة فقط، ثم هبط إلى أقل من نصف ذلك، وصعد مرة أخرى، ثم هبط. معدل التعلم 0.01 كبير: تحديث واحد سيئ بعد أن صارت السياسة جيدة يدفعها إلى منطقة أسوأ، وكل المحاولات التالية تأتي من السياسة السيئة، فتصعب العودة. خفض معدل التعلم يبطئ التعلم ويقلل الانهيار لكنه لا يمنعه. المطلوب حد لمقدار تغير السياسة في كل تحديث، وهذا بالضبط فكرة PPO.

## أخطاء شائعة

- **بلا خط أساس.** التباين هائل والتعلم بطيء جدًا.
- **معدل تعلم كبير.** انهيار مفاجئ، كما رأينا.
- **سياسة حتمية.** لا استكشاف؛ تدرج السياسة يحتاج سحبًا عشوائيًا.
- **إعادة استعمال بيانات سياسة قديمة في REINFORCE.** التدرج يفترض أن البيانات من السياسة الحالية.
- **الحكم بمحاولة واحدة.** عائد المحاولة عشوائي جدًا؛ قيم على عدة محاولات.

## تمارين

**1.** محاولة بمكافآت $[0, 0, 1]$ و$\gamma = 0.5$. ما العوائد من كل خطوة؟

<details>
<summary>الحل</summary>

$[0.25, 0.5, 1]$.

</details>

**2.** لماذا يُسمى REINFORCE «داخل السياسة» (on-policy)؟

<details>
<summary>الحل</summary>

لأنه يتعلم من محاولات السياسة الحالية فقط، ويرمي البيانات بعد كل تحديث.

</details>

**3.** ما ميزة تدرج السياسة على DQN في الأفعال المستمرة؟

<details>
<summary>الحل</summary>

السياسة تخرج توزيعًا على الفعل المستمر مباشرة، كمتوسط وانحراف، دون البحث عن الفعل ذي القيمة العظمى.

</details>

## الخلاصة

- تدرج السياسة يحسن احتمالات الأفعال مباشرة.
- REINFORCE: ارفع $\log \pi$ بقدر العائد المطبع.
- خط الأساس يقلل التباين.
- قسنا: REINFORCE تجاوز مستوى الحل ثم تأرجح وانهار مع معدل تعلم كبير.

## المراجع

1. Williams (1992)، [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696)
2. Sutton et al. (1999)، [Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://papers.nips.cc/paper/1713-policy-gradient-methods-for-reinforcement-learning-with-function-approximation)
3. Achiam (2018)، [Spinning Up in Deep RL: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/05-policy-gradients.md) · [السابق: DQN](../15-reinforcement-learning/04-deep-q-networks.md) · [التالي: PPO](../15-reinforcement-learning/06-ppo.md)
<!-- /nav -->
