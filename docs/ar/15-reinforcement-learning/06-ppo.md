<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/06-ppo.md) · [السابق: تدرج السياسة](../15-reinforcement-learning/05-policy-gradients.md) · [التالي: RLHF: التعلم من تفضيل البشر](../15-reinforcement-learning/07-rlhf.md)
<!-- /nav -->

# PPO

## ماذا ستتعلم

- لماذا تنهار طرق تدرج السياسة البسيطة، وكيف يمنع PPO ذلك.
- نسبة الاحتمالات والقص: حد لمقدار تغير السياسة في كل تحديث.
- دالة القيمة كخط أساس، وإعادة استعمال البيانات لعدة جولات.

## المشكلة

رأينا REINFORCE يصعد ثم ينهار: تحديث كبير واحد يفسد سياسة جيدة. ولو خفضنا معدل التعلم، صار التعلم بطيئًا جدًا، ونرمي البيانات بعد تحديث واحد فقط. نريد طريقة تأخذ أكبر خطوة آمنة: تحسن السياسة بقدر ما تسمح البيانات، دون أن تبتعد عن السياسة التي جمعتها حتى تصير البيانات مضللة. وهذه الطريقة نفسها هي ما يضبط به ChatGPT وأمثاله في RLHF.

## مثال من الحياة

سائق يتعلم على طريق جبلي: يستطيع أن يحسن قيادته في كل منعطف، لكن إذا غير أسلوبه فجأة وبشدة بناء على منعطف واحد، قد يسقط. الحكمة أن يعدل قليلًا في كل مرة، ثم يرى النتيجة ويعدل مرة أخرى. PPO يضع «حاجز حماية» يمنع التعديل الكبير.

## الفكرة بالرسم

```mermaid
flowchart LR
    C["اجمع 2000 خطوة بالسياسة الحالية"] --> A["الأفضلية = العائد − قيمة الحالة"]
    A --> U["10 جولات تحديث على البيانات نفسها"]
    U --> K["قص النسبة بين 0.8 و1.2"]
    K --> C
```

## الشرح

**نسبة الاحتمالات.** بعد جمع البيانات بسياسة قديمة $\pi_{\text{old}}$، نقارن السياسة الجديدة بها لكل فعل: $\rho = \pi_{\text{new}}(a \mid s) / \pi_{\text{old}}(a \mid s)$. إذا كانت $\rho = 1.5$، فالسياسة الجديدة تختار هذا الفعل أكثر بنسبة 50%. الهدف الأساسي: عظّم $\rho \cdot A$، حيث $A$ «الأفضلية»: كم كان هذا الفعل أفضل من المعتاد.

**القص.** المشكلة أن تعظيم $\rho \cdot A$ بلا حد يدفع $\rho$ إلى قيم ضخمة. PPO يقص النسبة: الهدف $\min(\rho A, \text{clip}(\rho, 1 - \epsilon, 1 + \epsilon) A)$ مع $\epsilon = 0.2$. حين يصير الفعل الجيد أكثر احتمالًا بـ20%، يتوقف الربح من زيادته أكثر، فيتوقف التدرج. وأخذ الأصغر يعني أننا لا نكافئ أبدًا الابتعاد، لكننا نعاقب عليه إذا كان ضارًا. النتيجة: خطوات محدودة آمنة.

**دالة القيمة.** بدل طرح متوسط العوائد كما في REINFORCE، ندرب شبكة ثانية $V(s)$ تتنبأ بالعائد من كل حالة، والأفضلية $A = G - V(s)$: هل كان العائد أفضل مما نتوقعه من هذه الحالة تحديدًا؟ هذا خط أساس أذكى بكثير. وبما أن القص يحمينا، نستطيع إعادة استعمال البيانات نفسها لعشر جولات تحديث بدل جولة واحدة.

**لماذا انتشر PPO؟** قدمته OpenAI عام 2017 بديلًا أبسط لطريقة TRPO المعقدة رياضيًا. يعمل جيدًا على مسائل كثيرة بإعدادات متقاربة، وسهل التطبيق. لذلك صار الخيار الافتراضي في الروبوتات والألعاب، ثم في RLHF لنماذج اللغة: InstructGPT وChatGPT ضُبطا به.

## احسبها بيدك

فعل أفضليته $A = 2$. إذا كانت $\rho = 1.5$: $\rho A = 3$، والمقصوص $1.2 \times 2 = 2.4$، والأصغر $2.4$: ثابت مهما زادت $\rho$، فلا تدرج يدفع أبعد. وفعل أفضليته $A = -2$ و$\rho = 0.5$: $\rho A = -1$، والمقصوص $0.8 \times (-2) = -1.6$، والأصغر $-1.6$: ثابت أيضًا، فلا ندفع احتماله نحو الصفر في تحديث واحد.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn
from labs.cartpole import CartPole, evaluate

torch.set_num_threads(1)                                      # التعلم المعزز حساس لأصغر فرق حسابي؛ خيط واحد يثبت النتيجة على الجهاز نفسه

def clipped(ratio, advantage, epsilon=0.2):
    return torch.min(ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)

ratios = torch.tensor([0.5, 1.0, 1.5, 3.0])
print("objective for advantage +2 at ratios 0.5, 1, 1.5, 3:", [round(v, 2) for v in clipped(ratios, torch.tensor(2.0)).tolist()])
print("objective for advantage -2 at the same ratios:      ", [round(v, 2) for v in clipped(ratios, torch.tensor(-2.0)).tolist()])

def returns(rewards, gamma=0.99):
    out, running = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        out[t] = running
    return out

def play(env, policy):
    observation, states, actions, rewards, done = env.reset(), [], [], [], False
    while not done:
        with torch.no_grad():
            action = int(torch.multinomial(policy(torch.tensor(observation)).softmax(-1), 1))
        states.append(observation)
        actions.append(action)
        observation, reward, done = env.step(action)
        rewards.append(reward)
    return states, actions, returns(rewards)

torch.manual_seed(0)
env = CartPole(1)
policy = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
value = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 1))
optimizer = torch.optim.Adam([*policy.parameters(), *value.parameters()], 3e-3)
history = []
for iteration in range(1, 41):
    S, A, G = [], [], []
    while len(A) < 2000:                                       # اجمع 2000 خطوة على الأقل
        s, a, g = play(env, policy)
        S += s
        A += a
        G += list(g)
    S, A, G = torch.tensor(np.array(S)), torch.tensor(A), torch.tensor(G, dtype=torch.float32)
    with torch.no_grad():
        old = policy(S).log_softmax(-1)[torch.arange(len(A)), A]
        advantage = G - value(S)[:, 0]                         # أفضل مما نتوقعه من هذه الحالة؟
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    for epoch in range(10):                                    # عشر جولات على البيانات نفسها
        for batch in torch.randperm(len(A)).split(256):
            new = policy(S[batch]).log_softmax(-1)[torch.arange(len(batch)), A[batch]]
            ratio = (new - old[batch]).exp()
            policy_loss = -clipped(ratio, advantage[batch]).mean()
            value_loss = ((value(S[batch])[:, 0] - G[batch]) ** 2).mean() / 100
            optimizer.zero_grad()
            (policy_loss + value_loss).backward()
            optimizer.step()
    if iteration % 5 == 0:
        history.append(evaluate(lambda o: int(policy(torch.tensor(o)).argmax())))
print("PPO reached 475+ steps at some evaluation:", max(history) >= 475)
print("PPO's last two evaluations both at 400+ steps:", min(history[-2:]) >= 400)
```

```text
objective for advantage +2 at ratios 0.5, 1, 1.5, 3: [1.0, 2.0, 2.4, 2.4]
objective for advantage -2 at the same ratios:       [-1.6, -2.0, -3.0, -6.0]
PPO reached 475+ steps at some evaluation: True
PPO's last two evaluations both at 400+ steps: True
```

الحساب يطابق ما حسبناه يدويًا: مع أفضلية موجبة، يتوقف الهدف عن الزيادة بعد $\rho = 1.2$، ومع أفضلية سالبة يتوقف عن النقص تحت $\rho = 0.8$. وPPO على عربة العمود بلغ قرب الحد الأقصى وبقي هناك حتى آخر التقييمات. هذا منحناه كل خمس جولات على جهازنا، وقارنه بتأرجح REINFORCE في الدرس السابق:

<!-- skip: reinforcement learning curves change with tiny floating-point differences between machines -->
```python
print("evaluations every 5 iterations:", [round(h) for h in history])
```

```text
evaluations every 5 iterations: [203, 416, 492, 500, 500, 500, 500, 500]
```

المنحنى يصعد ويبقى مرتفعًا. السياسة لم تتغير أكثر من 20% لأي فعل في أي تحديث، فلم يحدث «قفز» إلى منطقة سيئة. وكل دفعة بيانات استُعملت عشر مرات، فالتعلم كفء رغم الحذر. هذا التوازن بين الأمان والكفاءة هو سبب انتشار PPO.

## أخطاء شائعة

- **$\epsilon$ كبير جدًا.** يزول الحاجز، ويعود عدم الاستقرار.
- **جولات تحديث كثيرة جدًا على البيانات نفسها.** السياسة تبتعد رغم القص؛ راقب انحراف KL.
- **نسيان تطبيع الأفضلية.** مقياس التدرج يتغير كثيرًا بين الدفعات.
- **حساب الاحتمالات القديمة بعد التحديث.** يجب حفظها قبل أول تحديث.
- **خسارة القيمة تطغى على خسارة السياسة.** وازن بينهما بمعامل.

## تمارين

**1.** $A = 1$ و$\rho = 1.1$ و$\epsilon = 0.2$. ما الهدف المقصوص؟

<details>
<summary>الحل</summary>

$\min(1.1, 1.1) = 1.1$: داخل الحدود، فلا قص.

</details>

**2.** لماذا يمكن لـPPO إعادة استعمال البيانات وREINFORCE لا يستطيع؟

<details>
<summary>الحل</summary>

لأن النسبة تصحح الفرق بين السياسة الجديدة والقديمة، والقص يمنع الابتعاد الكبير الذي يجعل التصحيح غير موثوق.

</details>

**3.** ما معنى أفضلية سالبة لفعل ما؟

<details>
<summary>الحل</summary>

أن العائد بعده كان أقل مما تتوقعه دالة القيمة من تلك الحالة، فيُخفض احتماله.

</details>

## الخلاصة

- PPO يقص نسبة الاحتمالات فيحد تغير السياسة في كل تحديث.
- دالة القيمة تعطي أفضلية أدق من متوسط العوائد.
- القص يسمح بإعادة استعمال البيانات لعدة جولات.
- قسنا: PPO بلغ قرب الحد الأقصى وبقي مستقرًا، بعكس REINFORCE.

## المراجع

1. Schulman et al. (2017)، [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
2. Schulman et al. (2015)، [Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477)
3. Huang et al. (2022)، [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/06-ppo.md) · [السابق: تدرج السياسة](../15-reinforcement-learning/05-policy-gradients.md) · [التالي: RLHF: التعلم من تفضيل البشر](../15-reinforcement-learning/07-rlhf.md)
<!-- /nav -->
