<!-- nav -->
[الفهرس](README.md) · [English](../../en/25-robotics-and-world-models/04-world-models.md) · [السابق: المحاكاة](../25-robotics-and-world-models/03-simulation.md) · [التالي: JEPA](../25-robotics-and-world-models/05-jepa.md)
<!-- /nav -->

# نماذج العالم

## ماذا ستتعلم

- ما هو نموذج العالم: نموذج يتعلم «ماذا سيحدث لو فعلت كذا؟» من التجربة.
- التخطيط بالنموذج: تجربة خطط كثيرة في الخيال، وتنفيذ أفضلها في الواقع (MPC).
- كيف يتراكم خطأ النموذج مع طول الخيال، ولماذا نعيد التخطيط في كل خطوة، بقياس.

## المشكلة

في الوحدة 15، تعلم وكيل DQN موازنة العمود بعد عشرات آلاف الخطوات من التجربة والخطأ. لم يكن يعرف شيئًا عن الفيزياء: تعلم فقط أي فعل يعطي مكافأة أكبر. الإنسان لا يتعلم هكذا. حين تحمل كوب قهوة ممتلئًا، تتخيل ماذا سيحدث إن أسرعت، دون أن تسكبه عشر مرات أولًا. هل يستطيع النموذج أن يتعلم كيف يعمل العالم أولًا، ثم يخطط في رأسه؟

## مثال من الحياة

لاعب الشطرنج يفكر: «إذا حركت الحصان هنا، سيأخذه الفيل، ثم أحرك الوزير...». يجرب حركات كثيرة في رأسه، على رقعة متخيلة، ثم ينفذ واحدة فقط على الرقعة الحقيقية. وبعد رد الخصم، يفكر من جديد من الوضع الجديد. لا يلتزم بخطة طويلة، لأن توقعه للمستقبل البعيد غير دقيق.

## الفكرة بالرسم

```mermaid
flowchart LR
    D["لعب عشوائي: (حالة، فعل) ← حالة تالية"] --> M["نموذج العالم المتعلم"]
    M --> I["تخيل 64 خطة لـ15 خطوة"]
    I --> B["اختر الخطة الأقل تكلفة"]
    B --> A["نفذ أول فعل فقط"]
    A --> I
```

## الشرح

**تعلم النموذج.** نجمع انتقالات من أي سلوك، حتى العشوائي: الحالة، والفعل، والحالة التالية. ثم نتعلم دالة تتنبأ بالتغير: $\Delta s = f(s, a)$. هذا تعلم موجه عادي (الوحدة 04): المدخل حالة وفعل، والهدف التغير. وبما أن البيانات لا تحتاج مكافأة ولا سلوكًا جيدًا، يمكن جمعها من لعب عشوائي رخيص. في CartPole قرب الوضع القائم، تكاد الفيزياء تكون خطية، فيكفي انحدار خطي. وفي العوالم المعقدة نستعمل شبكات عصبية.

**التخطيط بالنموذج (MPC).** «التحكم التنبؤي بالنموذج»: في كل خطوة، نولد خططًا عشوائية كثيرة (64 خطة، كل منها 15 فعلًا)، ونتخيل كل خطة بالنموذج، ونحسب تكلفتها (زاوية العمود بعيدًا عن القائم)، ثم ننفذ أول فعل من أفضل خطة فقط. وفي الخطوة التالية نعيد كل شيء من الحالة الحقيقية الجديدة. إعادة التخطيط تصحح أخطاء النموذج باستمرار، كما يصحح الروبوت خطأه في الدرس 01.

**تراكم الخطأ.** النموذج يخطئ قليلًا في كل خطوة، وفي الخيال يبني كل خطوة على تنبؤه السابق لا على الواقع، فيتراكم الخطأ. لذلك الخيال الطويل جدًا غير موثوق. وأنظمة حديثة مثل Dreamer تتعلم النموذج في «فضاء كامن» مضغوط بدل البكسلات، وتدرب السياسة كلها في الخيال. وهذه فكرة «نماذج العالم» التي يراها كثيرون طريقًا إلى ذكاء يفهم الفيزياء ويخطط.

## احسبها بيدك

النموذج يخطئ في الزاوية بـ1% من التغير في كل خطوة. التغير في الخطوة نحو 0.01 راديان، فالخطأ 0.0001. بعد خطوة: 0.0001. لكن الخطأ يدخل في الخطوة التالية: العمود المائل أكثر قليلًا يسقط أسرع، فالخطأ ينمو. لو تضاعف كل 5 خطوات، فبعد 30 خطوة صار $0.0001 \times 2^6 = 0.0064$ راديان. لذلك نعيد التخطيط في كل خطوة بدل تنفيذ الخطة الطويلة كلها.

## جرّبها بالكود

```python
import numpy as np
from labs.cartpole import CartPole, evaluate

rng = np.random.default_rng(0)

def collect(episodes):
    env, states, actions, nexts, longest = CartPole(seed=0), [], [], [], 0
    for _ in range(episodes):
        state, done = env.reset(), False
        while not done:
            action = int(rng.integers(0, 2))                          # لعب عشوائي: بلا مكافأة ولا مهارة
            following, _, done = env.step(action)
            states.append(state), actions.append(action), nexts.append(following)
            state = following
        longest = max(longest, env.steps)
    return np.array(states), np.array(actions), np.array(nexts), longest

def features(states, actions):
    return np.column_stack([states, 2 * actions - 1, np.ones(len(states))])

def learn(episodes):
    states, actions, nexts, longest = collect(episodes)
    weights, *_ = np.linalg.lstsq(features(states, actions), nexts - states, rcond=None)   # تنبأ بالتغير: Δs = f(s, a)
    return weights, len(states), longest

def imagine(weights, states, actions):
    return states + features(states, actions) @ weights

def planner(weights, plans=64, horizon=15):
    plan_rng = np.random.default_rng(1)
    def act(observation):
        candidates = plan_rng.integers(0, 2, (plans, horizon))
        state, cost = np.repeat(observation[None], plans, 0), np.zeros(plans)
        for t in range(horizon):
            state = imagine(weights, state, candidates[:, t])          # كل الخطط معًا، في الخيال
            cost += state[:, 2] ** 2 + 0.01 * state[:, 0] ** 2
        return int(candidates[cost.argmin(), 0])                     # نفذ أول فعل فقط، ثم أعد التخطيط
    return act

models = {episodes: learn(episodes) for episodes in (1, 200)}
weights, transitions, longest = models[200]
print(f"world model learned from {transitions} random transitions; the longest random episode lasted {longest} of 500 steps")

env = CartPole(seed=7)
real = [env.reset()]
actions = rng.integers(0, 2, 30)
for action in actions:
    real.append(env.step(action)[0])
dream = real[0][None]
for step, action in enumerate(actions, 1):
    dream = imagine(weights, dream, np.array([action]))              # الخيال يبني على نفسه، لا على الواقع
    if step in (1, 10, 30):
        print(f"imagined {step:2} steps ahead: angle error {np.degrees(abs(dream[0, 2] - real[step][2])):.2f} degrees")

print(f"random policy: {evaluate(lambda o: int(rng.integers(0, 2))):.0f} steps")
for episodes, (w, n, _) in models.items():
    steps = evaluate(planner(w))                                      # حكم لا رقم: فرق عشري صغير بين الأجهزة يغير خطة أو اثنتين
    print(f"planning with a model from {episodes:3} random episodes ({n:4} transitions): at least 450 of 500 steps: {steps >= 450}")
```

```text
world model learned from 4655 random transitions; the longest random episode lasted 68 of 500 steps
imagined  1 steps ahead: angle error 0.00 degrees
imagined 10 steps ahead: angle error 0.01 degrees
imagined 30 steps ahead: angle error 0.22 degrees
random policy: 23 steps
planning with a model from   1 random episodes (  18 transitions): at least 450 of 500 steps: True
planning with a model from 200 random episodes (4655 transitions): at least 450 of 500 steps: True
```

تعلم النموذج من لعب عشوائي فقط، ولم ير قط عمودًا يبقى قائمًا طويلًا. وتنبؤه لخطوة واحدة شبه مثالي، لكن الخطأ يكبر كلما طال الخيال: من شبه صفر إلى أجزاء من الدرجة بعد 30 خطوة. ومع ذلك، التخطيط بخيال قصير مع إعادة التخطيط في كل خطوة وازن العمود قرابة الحد الأقصى، بينما السياسة العشوائية لم تتجاوز بضع عشرات من الخطوات. وحتى نموذج من حلقة عشوائية واحدة، أقل من 20 انتقالًا، وازن العمود مثل نموذج الحلقات المئتين، لأن فيزياء CartPole قرب الوضع القائم شبه خطية: معادلة صغيرة تكفيها نقاط قليلة. وفي عوالم أعقد، تحتاج النماذج بيانات أكثر بكثير. قارن هذا بآلاف الحلقات التي احتاجها DQN في الوحدة 15: معرفة كيف يعمل العالم توفر تجارب كثيرة.

## أخطاء شائعة

- **تنفيذ الخطة الطويلة كلها.** خطأ النموذج يتراكم؛ أعد التخطيط.
- **خيال طويل جدًا.** التنبؤ البعيد غير موثوق.
- **بيانات لا تغطي الحالات المهمة.** النموذج يخطئ حيث لم يرَ.
- **الثقة بالنموذج خارج نطاق بياناته.** المخطط يستغل أخطاءه ويجد «خططًا» مستحيلة.
- **نموذج خطي لعالم غير خطي بعيد عن نقطة التشغيل.** يكفي قرب القائم فقط.

## تمارين

**1.** 64 خطة، كل منها 15 خطوة. كم مرة يُستدعى النموذج لاختيار فعل واحد؟

<details>
<summary>الحل</summary>

$64 \times 15 = 960$ تنبؤًا (منفذة كـ15 استدعاء متجهًا لكل الخطط معًا).

</details>

**2.** لماذا لا يحتاج تعلم نموذج العالم مكافأة؟

<details>
<summary>الحل</summary>

لأنه يتنبأ بالحالة التالية فقط؛ المكافأة أو التكلفة تُستعمل لاحقًا في التخطيط، ويمكن تغييرها دون إعادة تعلم النموذج.

</details>

**3.** غيّر دالة التكلفة كي يبقى العمود قائمًا والعربة قرب الموقع 1 بدل 0.

<details>
<summary>الحل</summary>

`cost += state[:, 2] ** 2 + 0.01 * (state[:, 0] - 1) ** 2`؛ النموذج نفسه لا يتغير.

</details>

## الخلاصة

- نموذج العالم يتنبأ بالحالة التالية، ويُتعلم من أي تجربة، حتى العشوائية.
- MPC: تخيل خططًا كثيرة، ونفذ أول فعل من أفضلها، وأعد التخطيط.
- قسنا: خطأ الخيال يكبر مع الطول، لكن إعادة التخطيط وازنت العمود قرابة 500 خطوة.

## المراجع

1. Ha & Schmidhuber (2018)، [World Models](https://arxiv.org/abs/1803.10122)
2. Hafner et al. (2023)، [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104)
3. Nagabandi et al. (2017)، [Neural Network Dynamics for Model-Based Deep Reinforcement Learning with Model-Free Fine-Tuning](https://arxiv.org/abs/1708.02596)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/25-robotics-and-world-models/04-world-models.md) · [السابق: المحاكاة](../25-robotics-and-world-models/03-simulation.md) · [التالي: JEPA](../25-robotics-and-world-models/05-jepa.md)
<!-- /nav -->
