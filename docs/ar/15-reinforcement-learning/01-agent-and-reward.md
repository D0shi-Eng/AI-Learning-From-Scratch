<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/01-agent-and-reward.md) · [السابق: ابنِ نموذجًا صغيرًا متعدد الوسائط](../14-multimodal/04-build-tiny-multimodal.md) · [التالي: معضلة الاستكشاف والاستغلال](../15-reinforcement-learning/02-bandits.md)
<!-- /nav -->

# الوكيل والبيئة والمكافأة

## ماذا ستتعلم

- أجزاء التعلم المعزز: الوكيل، والبيئة، والحالة، والفعل، والمكافأة.
- العائد المخصوم، ولماذا نفضل المكافأة القريبة على البعيدة.
- معادلة بلمان، وحساب القيم المثلى لعالم شبكي صغير بتكرار القيم.

## المشكلة

في التعلم الموجه نعطي النموذج الجواب الصحيح لكل مثال. لكن كيف تعلم روبوتًا أن يمشي، أو برنامجًا أن يلعب لعبة لوحية؟ لا أحد يعرف «الحركة الصحيحة» في كل لحظة. نعرف فقط النتيجة: سقط الروبوت، أو فاز البرنامج، وغالبًا بعد خطوات كثيرة. المشكلة: كيف نتعلم من مكافأة متأخرة أي الأفعال السابقة كانت جيدة؟

## مثال من الحياة

تدريب كلب: لا تشرح له ماذا يفعل، بل تعطيه قطعة طعام حين يجلس. في البداية يجرب أشياء عشوائية، وحين يجلس صدفة ويُكافأ، يزيد احتمال أن يجلس المرة القادمة. وإذا كانت المكافأة تأتي بعد سلسلة أفعال، كإحضار الكرة، يجب أن يفهم أن كل خطوة في السلسلة ساهمت.

## الفكرة بالرسم

```mermaid
flowchart LR
    A["الوكيل"] -->|"فعل a"| E["البيئة"]
    E -->|"حالة جديدة s′"| A
    E -->|"مكافأة r"| A
```

## الشرح

**الحلقة.** في كل خطوة يرى الوكيل حالة $s$، ويختار فعلًا $a$، فتعطيه البيئة مكافأة $r$ وحالة جديدة $s'$. «السياسة» $\pi$ هي قاعدة الوكيل لاختيار الفعل في كل حالة. هدفه ليس أكبر مكافأة الآن، بل أكبر مجموع مكافآت عبر الزمن.

**العائد المخصوم.** $G = r_1 + \gamma r_2 + \gamma^2 r_3 + \dots$ حيث $\gamma$ بين 0 و1 «عامل الخصم». $\gamma = 0.9$ يعني أن مكافأة بعد خطوة تساوي 90% من قيمتها الآن، وبعد عشر خطوات 35% فقط. هذا يجعل المجموع محدودًا في المهام الطويلة، ويعكس أن المستقبل أقل يقينًا.

**القيمة.** قيمة الحالة $V(s)$ هي العائد المتوقع إذا بدأنا منها واتبعنا سياسة ما. حالة قريبة من الهدف قيمتها عالية، وحالة بجانب حفرة قيمتها منخفضة. لو عرفنا القيمة المثلى لكل حالة، لكان أفضل فعل ببساطة: انتقل إلى الحالة التالية ذات القيمة الأعلى.

**معادلة بلمان.** القيمة المثلى تحقق: $V^*(s) = \max_a [r(s, a) + \gamma V^*(s')]$. أي: قيمة حالتي = أفضل ما أستطيع من (مكافأة هذه الخطوة + قيمة ما بعدها مخصومة). إذا كنا نعرف قواعد البيئة، نحسب القيم بـ«تكرار القيم»: نبدأ بأصفار ونطبق المعادلة على كل الحالات مرارًا حتى تستقر. الدروس التالية تتعامل مع الحالة الأصعب: حين لا نعرف قواعد البيئة ونتعلم من التجربة.

## احسبها بيدك

مكافآت $[0, 0, 1]$ مع $\gamma = 0.9$: $G = 0 + 0.9 \times 0 + 0.81 \times 1 = 0.81$. والطريق الأطول $[0, 0, 0, 0, 1]$: $0.9^4 = 0.656$. الخصم يجعل الوكيل يفضل الطريق الأقصر إلى المكافأة نفسها. وبلمان لخانة بجانب الهدف: $V = 1 + 0.9 \times 0 = 1$، والتي قبلها: $V = 0 + 0.9 \times 1 = 0.9$.

## جرّبها بالكود

```python
import numpy as np

def discounted(rewards, gamma=0.9):
    return sum(r * gamma ** i for i, r in enumerate(rewards))

print("return of [0, 0, 1]:", round(discounted([0, 0, 1]), 3), "| of [0, 0, 0, 0, 1]:", round(discounted([0, 0, 0, 0, 1]), 3))

GRID = ["....G",
        ".#.#P",
        ".....",
        "S.#.."]                                                  # G هدف +1، P حفرة -1، # جدار
MOVES = {"^": (-1, 0), ">": (0, 1), "v": (1, 0), "<": (0, -1)}
H, W = len(GRID), len(GRID[0])

def step(state, move):
    r, c = state
    dr, dc = MOVES[move]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < H and 0 <= nc < W) or GRID[nr][nc] == "#":
        nr, nc = r, c                                             # الاصطدام بالجدار: ابقَ مكانك
    reward = {"G": 1.0, "P": -1.0}.get(GRID[nr][nc], -0.04)       # كلفة صغيرة لكل خطوة
    return (nr, nc), reward

def terminal(state):
    return GRID[state[0]][state[1]] in "GP"

V = np.zeros((H, W))
for sweep in range(1, 100):
    new = V.copy()
    for r in range(H):
        for c in range(W):
            if GRID[r][c] == "#" or terminal((r, c)):
                continue
            options = []
            for m in MOVES:
                (nr, nc), reward = step((r, c), m)
                options.append(reward + 0.9 * (0 if terminal((nr, nc)) else V[nr, nc]))   # معادلة بلمان
            new[r, c] = max(options)
    change = np.abs(new - V).max()
    V = new
    if change < 1e-6:
        break
print(f"value iteration settled after {sweep} sweeps")
for r in range(H):
    print("   " + " ".join(f"{V[r, c]:5.2f}" if GRID[r][c] not in "#GP" else f"  {GRID[r][c]}  " for c in range(W)))

def best_move(state):
    return max(MOVES, key=lambda m: step(state, m)[1] + 0.9 * (0 if terminal(step(state, m)[0]) else V[step(state, m)[0]]))
print("optimal policy:")
for r in range(H):
    print("   " + " ".join(GRID[r][c] if GRID[r][c] in "#GP" else best_move((r, c)) for c in range(W)))

rng = np.random.default_rng(0)
def episode(policy):
    state, rewards = (3, 0), []
    while not terminal(state) and len(rewards) < 100:
        state, reward = step(state, policy(state))
        rewards.append(reward)
    return discounted(rewards)
random_return = np.mean([episode(lambda s: rng.choice(list(MOVES))) for _ in range(2000)])
print(f"average return from S: random policy {random_return:.2f}, optimal policy {episode(best_move):.2f}, value table says {V[3, 0]:.2f}")
```

```text
return of [0, 0, 1]: 0.81 | of [0, 0, 0, 0, 1]: 0.656
value iteration settled after 8 sweeps
    0.62  0.73  0.86  1.00   G
    0.52   #    0.73   #     P
    0.43  0.52  0.62  0.52  0.43
    0.34  0.43   #    0.43  0.34
optimal policy:
   > > > > G
   ^ # ^ # P
   ^ > ^ < <
   ^ ^ # ^ ^
average return from S: random policy -0.39, optimal policy 0.34, value table says 0.34
```

تكرار القيم استقر بعد بضع جولات. الجدول يُظهر القيم تتناقص كلما ابتعدنا عن الهدف، وتنخفض قرب الحفرة. والسياسة المثلى، المستخرجة من القيم وحدها، تقود من البداية إلى الهدف بأقصر طريق وتتجنب الحفرة. والعائد الفعلي لاتباعها يطابق ما تقوله الخانة في الجدول تمامًا، بينما السياسة العشوائية تعطي عائدًا سالبًا لأنها تتجول وتسقط في الحفرة أحيانًا.

## أخطاء شائعة

- **مكافأة تكافئ الشيء الخطأ.** الوكيل يجد أسهل طريق للمكافأة، لا ما قصدته.
- **$\gamma$ صغير جدًا.** الوكيل قصير النظر ويتجاهل المكافآت البعيدة.
- **نسيان كلفة الخطوة.** الوكيل قد يتجول بلا نهاية.
- **خلط المكافأة بالقيمة.** المكافأة فورية، والقيمة مجموع متوقع للمستقبل.
- **ظن أن تكرار القيم يعمل دائمًا.** يحتاج معرفة قواعد البيئة، وعددًا صغيرًا من الحالات.

## تمارين

**1.** احسب العائد المخصوم لـ$[1, 1, 1]$ مع $\gamma = 0.5$.

<details>
<summary>الحل</summary>

$1 + 0.5 + 0.25 = 1.75$.

</details>

**2.** خانة قيمة جارتها الأفضل 0.8 وكلفة الخطوة $-0.04$ و$\gamma = 0.9$. ما قيمتها حسب بلمان؟

<details>
<summary>الحل</summary>

$-0.04 + 0.9 \times 0.8 = 0.68$.

</details>

**3.** لماذا لا نستطيع استعمال تكرار القيم لتعليم روبوت حقيقي أن يمشي؟

<details>
<summary>الحل</summary>

لأننا لا نعرف قواعد البيئة بدقة، والحالات مستمرة وعددها لا نهائي.

</details>

## الخلاصة

- الوكيل يتفاعل مع البيئة ويتعلم من المكافأة.
- الهدف أكبر عائد مخصوم، لا أكبر مكافأة فورية.
- معادلة بلمان تربط قيمة الحالة بقيم ما بعدها.
- قسنا: تكرار القيم أعطى سياسة مثلى عائدها يطابق الجدول، والعشوائية سالبة.

## المراجع

1. Sutton & Barto (2018)، [Reinforcement Learning: An Introduction, 2nd edition](http://incompleteideas.net/book/the-book-2nd.html)
2. Bellman (1952)، [On the Theory of Dynamic Programming](https://doi.org/10.1073/pnas.38.8.716)
3. Silver (2015)، [UCL Course on Reinforcement Learning](https://www.davidsilver.uk/teaching/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/01-agent-and-reward.md) · [السابق: ابنِ نموذجًا صغيرًا متعدد الوسائط](../14-multimodal/04-build-tiny-multimodal.md) · [التالي: معضلة الاستكشاف والاستغلال](../15-reinforcement-learning/02-bandits.md)
<!-- /nav -->
