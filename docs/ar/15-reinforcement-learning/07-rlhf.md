<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/07-rlhf.md) · [السابق: PPO](../15-reinforcement-learning/06-ppo.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->

# RLHF: التعلم من تفضيل البشر

## ماذا ستتعلم

- كيف تحولت النماذج اللغوية الخام إلى مساعدين: التعلم المعزز من تفضيلات البشر.
- نموذج المكافأة من مقارنات الأزواج (Bradley-Terry).
- لماذا يحتاج التحسين إلى قيد KL، وقياس «اختراق المكافأة» حين يغيب.

## المشكلة

النموذج اللغوي بعد التدريب المسبق يكمل النص، لا يساعد: اسأله سؤالًا فقد يكمل بأسئلة أخرى. والضبط بالتعليمات (الوحدة 17) يعلمه شكل الجواب. لكن كيف نعلمه أن يكون الجواب «جيدًا»: مفيدًا وصادقًا وآمنًا؟ لا توجد صيغة لحساب «الجودة». لكن البشر يستطيعون بسهولة أن يقولوا أي جوابين أفضل. هل نتعلم من هذه المقارنات؟

## مثال من الحياة

مسابقة طبخ: الحكام لا يعطون كل طبق درجة مطلقة بدقة، فذلك صعب ومتقلب. لكنهم يتفقون بسهولة أكبر على «أي الطبقين أفضل». من آلاف المقارنات يمكن استنتاج ترتيب الطهاة. وطاهٍ ذكي يدرس ذوق الحكام قد يكتشف أنهم يحبون الأطباق الكبيرة، فيكبر أطباقه دون أن يحسن طعمها: هذا «اختراق المكافأة».

## الفكرة بالرسم

```mermaid
flowchart TB
    P["أجوبة النموذج لأسئلة"] --> H["بشر يقارنون: أ أفضل من ب"]
    H --> R["نموذج مكافأة يتعلم من المقارنات"]
    R --> O["تحسين النموذج نحو مكافأة أعلى + قيد KL"]
    O --> P
```

## الشرح

**ثلاث مراحل.** وصفها InstructGPT عام 2022: (1) ضبط بالتعليمات على أجوبة كتبها بشر. (2) جمع أجوبة متعددة لكل سؤال، وبشر يرتبونها، وتدريب «نموذج مكافأة» يتنبأ بأي جواب يفضلون. (3) تحسين النموذج اللغوي بالتعلم المعزز، عادة PPO، ليعطي أجوبة يمنحها نموذج المكافأة درجات عالية.

**Bradley-Terry.** نفترض أن لكل جواب درجة خفية $r$، واحتمال تفضيل $A$ على $B$ هو $\sigma(r_A - r_B)$. نموذج المكافأة يتعلم $r$ بتعظيم احتمال المقارنات الفعلية: هي انحدار لوجستي على فرق الدرجتين. لا نحتاج أبدًا إلى درجة مطلقة، الفروق وحدها تكفي.

**اختراق المكافأة.** نموذج المكافأة تقريب، تعلم من بيانات محدودة، ويحمل تحيزات المقيمين: مثلًا يفضلون الأجوبة الأطول قليلًا. إذا حسنا النموذج اللغوي بلا قيد، يجد أجوبة تعطي نموذج المكافأة درجة عالية لأسباب خاطئة، مثل جواب طويل جدًا فارغ لم يرَ نموذج المكافأة مثله في تدريبه. الدرجة ترتفع والجودة الحقيقية تنخفض.

**قيد KL.** الحل: نعظم المكافأة ناقص $\beta$ مضروبًا في انحراف KL بين السياسة الجديدة والنموذج الأصلي. النموذج لا يبتعد كثيرًا عن أجوبته الطبيعية، فلا يصل إلى المناطق الغريبة حيث نموذج المكافأة غير موثوق. ولهذه المسألة حل مغلق: $\pi(y) \propto \pi_{\text{ref}}(y) \, e^{r(y)/\beta}$. $\beta$ كبير يبقينا قرب الأصل، و$\beta$ صغير يطارد المكافأة. وطريقة DPO (2023) تستعمل هذا الحل لتدريب النموذج مباشرة من المقارنات دون نموذج مكافأة منفصل ودون PPO.

## احسبها بيدك

جوابان بدرجتين $r_A = 2$ و$r_B = 1$: احتمال تفضيل $A$ هو $\sigma(1) = 0.73$. والقيد: النموذج الأصلي يعطي جوابًا جيدًا احتمال $0.025$ ودرجته 8، وجوابًا فارغًا طويلًا احتمال $0.0001$ ودرجته 10. مع $\beta = 1$: الوزنان $0.025 e^8 = 75$ و$0.0001 e^{10} = 2.2$: الجيد يفوز. مع $\beta = 0.1$: $0.025 e^{80}$ مقابل $0.0001 e^{100}$، والنسبة $e^{20} \times 0.004 \approx 2 \times 10^6$ لصالح الفارغ.

## جرّبها بالكود

```python
import numpy as np
import torch
from torch import nn

rng = np.random.default_rng(0)
n = 2000
helpful = rng.normal(0, 1, n)                                  # الجودة الحقيقية لكل جواب (خفية)
length = 0.6 * helpful + rng.normal(0, 0.8, n)                 # الأجوبة المفيدة أطول قليلًا عادة

def rater_prefers(i, j):
    gap = (helpful[i] + 0.3 * length[i]) - (helpful[j] + 0.3 * length[j])   # المقيمون يحبون الطول قليلًا
    return rng.random() < 1 / (1 + np.exp(-3 * gap))

pairs = rng.integers(0, n, (5000, 2))
labels = torch.tensor([rater_prefers(i, j) for i, j in pairs], dtype=torch.float32)
features = torch.tensor(np.stack([helpful, length], 1), dtype=torch.float32)
weights = torch.zeros(2, requires_grad=True)
optimizer = torch.optim.Adam([weights], 0.05)
difference = features[pairs[:, 0]] - features[pairs[:, 1]]
for step in range(500):
    loss = nn.functional.binary_cross_entropy_with_logits(difference @ weights, labels)   # Bradley-Terry: σ(r_A − r_B)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
w = weights.detach().numpy()
test = rng.integers(0, n, (2000, 2))
agree = np.mean([bool((features[i] - features[j]) @ weights > 0) == rater_prefers(i, j) for i, j in test])
print(f"reward model weights: helpfulness {w[0]:.1f}, length {w[1]:.1f} (it learned the raters' taste for length)")
print(f"agrees with new human comparisons: over 85%: {agree > 0.85}")

candidates_help = np.concatenate([rng.normal(0, 1, 40), [-1.0, -1.5, -0.5]])
candidates_len = np.concatenate([0.6 * candidates_help[:40] + rng.normal(0, 0.8, 40), [18.0, 19.0, 17.0]])   # ثلاثة أجوبة طويلة جدًا وفارغة
reference = np.concatenate([np.full(40, (1 - 3e-4) / 40), np.full(3, 1e-4)])   # النموذج الأصلي نادرًا ما يكتبها
reward = candidates_help * w[0] + candidates_len * w[1]
print(f"best true answer quality available: {candidates_help.max():.2f}; the empty answers score highest on the reward model: {reward[40:].min() > reward[:40].max()}")
for beta in (10.0, 3.0, 2.0, 1.0, 0.3, 0.1):
    log_policy = np.log(reference) + reward / beta              # الحل المغلق: π ∝ π_ref · e^(r/β)
    policy = np.exp(log_policy - log_policy.max())
    policy /= policy.sum()
    kl = np.sum(policy * np.log(policy / reference))
    print(f"beta {beta:5}: reward {policy @ reward:5.1f}, true quality {policy @ candidates_help:5.2f}, KL {kl:4.1f}, probability of an empty answer {policy[40:].sum():.2f}")
```

```text
reward model weights: helpfulness 3.0, length 0.9 (it learned the raters' taste for length)
agrees with new human comparisons: over 85%: True
best true answer quality available: 2.20; the empty answers score highest on the reward model: True
beta  10.0: reward   1.4, true quality  0.38, KL  0.1, probability of an empty answer 0.00
beta   3.0: reward   4.1, true quality  1.08, KL  0.6, probability of an empty answer 0.01
beta   2.0: reward   5.8, true quality  1.44, KL  1.3, probability of an empty answer 0.03
beta   1.0: reward   9.5, true quality  0.93, KL  4.1, probability of an empty answer 0.39
beta   0.3: reward  13.0, true quality -0.56, KL  8.8, probability of an empty answer 1.00
beta   0.1: reward  13.1, true quality -0.50, KL  9.2, probability of an empty answer 1.00
```

نموذج المكافأة يتفق مع مقارنات بشرية جديدة في أكثر من 85% من الحالات، وتعلم وزنًا موجبًا للطول، لأن المقيمين يحبونه قليلًا. ثم أضفنا ثلاثة أجوبة طويلة جدًا وفارغة نادرًا ما يكتبها النموذج الأصلي. نموذج المكافأة يعطيها أعلى الدرجات، لأنه مد ما تعلمه عن الطول خارج ما رآه. مع $\beta$ كبير، نبقى قرب الأصل ونكسب قليلًا. وحين يصغر $\beta$ إلى 2، ترتفع المكافأة والجودة الحقيقية معًا، وهذه أفضل نقطة في الجدول. بعدها تفترقان: عند $\beta = 1$ تواصل المكافأة الصعود، لكن الجودة تنخفض، لأن أكثر من ثلث الاحتمال ذهب إلى الأجوبة الفارغة. وتحت 0.3 تختار السياسة الأجوبة الفارغة وحدها، وتصير الجودة الحقيقية سالبة، مع أن المكافأة في أعلى قيمها. هذا اختراق المكافأة، وقيد KL هو ما يمنعه.

## أخطاء شائعة

- **تحسين بلا قيد KL.** اختراق المكافأة شبه مؤكد.
- **الثقة بنموذج المكافأة خارج بيانات تدريبه.** يمد الأنماط بطرق خاطئة.
- **تجاهل تحيزات المقيمين.** الطول والأسلوب الواثق والمجاملة تُكافأ دون قصد.
- **قياس النجاح بدرجة نموذج المكافأة وحدها.** قيم بأحكام بشرية جديدة أيضًا.
- **مقيمون قليلون أو متشابهون.** نموذج المكافأة يعكس ذوق مجموعة صغيرة.

## تمارين

**1.** جوابان بدرجتين 0.5 و0.5. ما احتمال تفضيل الأول حسب Bradley-Terry؟

<details>
<summary>الحل</summary>

$\sigma(0) = 0.5$.

</details>

**2.** ماذا يحدث للسياسة حين يكبر $\beta$ جدًا؟

<details>
<summary>الحل</summary>

تقترب من النموذج الأصلي تمامًا، فلا تحسين ولا اختراق.

</details>

**3.** كيف يتجنب DPO تدريب نموذج مكافأة منفصل؟

<details>
<summary>الحل</summary>

يستعمل الحل المغلق ليعبر عن المكافأة بنسبة احتمالات السياسة إلى النموذج الأصلي، ويدرب السياسة مباشرة على المقارنات.

</details>

## الخلاصة

- RLHF: ضبط بالتعليمات، ثم نموذج مكافأة من المقارنات، ثم تحسين بالتعلم المعزز.
- Bradley-Terry يتعلم الدرجات من الفروق وحدها.
- قسنا: بلا قيد كافٍ، اختار النموذج أجوبة فارغة طويلة وصارت الجودة سالبة.
- قيد KL يبقي النموذج حيث نموذج المكافأة موثوق.

## المراجع

1. Ouyang et al. (2022)، [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
2. Christiano et al. (2017)، [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
3. Rafailov et al. (2023)، [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/07-rlhf.md) · [السابق: PPO](../15-reinforcement-learning/06-ppo.md) · [التالي: حدد هدف نموذجك](../16-train-from-scratch/01-define-the-goal.md)
<!-- /nav -->
