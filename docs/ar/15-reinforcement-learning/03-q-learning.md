<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/03-q-learning.md) · [السابق: معضلة الاستكشاف والاستغلال](../15-reinforcement-learning/02-bandits.md) · [التالي: DQN](../15-reinforcement-learning/04-deep-q-networks.md)
<!-- /nav -->

# Q-Learning من الصفر

## ماذا ستتعلم

- التعلم من التجربة دون معرفة قواعد البيئة: الفرق الزمني.
- Q-learning وSARSA: الفرق بين التعلم عن السياسة المثلى والتعلم عن السياسة المتبعة.
- تجربة «المشي على حافة الجرف» الكلاسيكية: طريق أقصر أم طريق آمن؟

## المشكلة

تكرار القيم في الدرس الأول احتاج أن نعرف ماذا يحدث لكل فعل في كل حالة. في الواقع لا نعرف: الروبوت لا يملك نموذجًا دقيقًا للعالم. يجب أن يتعلم بالتجربة: يفعل شيئًا، ويرى النتيجة، ويحدث تقديراته. وكيف يتعلم قيمة فعل قبل أن تنتهي المحاولة كلها ويعرف العائد النهائي؟

## مثال من الحياة

تقود إلى العمل وتتوقع الوصول في 30 دقيقة. بعد 10 دقائق تجد زحامًا غير متوقع، فتغير توقعك إلى 40 دقيقة فورًا، دون أن تنتظر الوصول. تحدث تقديرك القديم بتقديرك الجديد. هذا «الفرق الزمني»: التعلم من تقدير أفضل قليلًا في الخطوة التالية.

## الفكرة بالرسم

```mermaid
flowchart RL
    S["حالة s، فعل a"] --> R["مكافأة r، حالة s′"]
    R --> QL["Q-learning: الهدف<br/>r + γ·max Q(s′, ·)"]
    R --> SA["SARSA: الهدف<br/>r + γ·Q(s′, a′)<br/>للفعل المختار فعلًا"]
```

## الشرح

**قيمة الفعل.** بدل $V(s)$ نتعلم $Q(s, a)$: العائد المتوقع إذا فعلنا $a$ في الحالة $s$ ثم تصرفنا جيدًا. ميزتها أن أفضل فعل يُقرأ مباشرة: $\arg\max_a Q(s, a)$، دون حاجة لمعرفة إلى أين يقود كل فعل.

**Q-learning.** بعد كل خطوة $(s, a, r, s')$ نحدث: $Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$. الحد بين القوسين «خطأ الفرق الزمني»: الفرق بين تقديرنا القديم وتقدير أفضل يستعمل المكافأة الحقيقية. نستعمل $\max$ لأننا نفترض أننا سنتصرف بأفضل شكل بعد ذلك، حتى لو كنا نستكشف الآن. لذلك يتعلم Q-learning قيم السياسة المثلى مهما كانت السياسة التي يجرب بها (off-policy).

**SARSA.** الفرق الوحيد: بدل $\max$ نستعمل قيمة الفعل $a'$ الذي سنختاره فعلًا، بما فيه الاستكشاف العشوائي. اسمه من الخمسة: $s, a, r, s', a'$. SARSA يتعلم قيم السياسة التي يتبعها فعلًا (on-policy)، بأخطائها الاستكشافية.

**لماذا يهم الفرق؟** في «المشي على حافة الجرف»: شبكة 4×12، البداية والهدف في الصف السفلي، وبينهما جرف: السقوط يكلف $-100$ ويعيدك إلى البداية، وكل خطوة $-1$. أقصر طريق يمشي على حافة الجرف مباشرة. Q-learning يتعلمه لأنه يفترض تصرفًا مثاليًا. لكن مع استكشاف 10%، الخطوة العشوائية على الحافة تعني السقوط. SARSA «يعرف» أنه سيستكشف، فيتعلم طريقًا أبعد عن الحافة: أطول، لكنه أكثر أمانًا أثناء التعلم.

## احسبها بيدك

$Q(s, \rightarrow) = -5$، و$\alpha = 0.5$، و$\gamma = 1$. الخطوة أعطت $r = -1$ والحالة التالية قيمها $[-4, -6, -100, -5]$. Q-learning: الهدف $-1 + (-4) = -5$، والتحديث $-5 + 0.5 \times 0 = -5$. SARSA، والفعل التالي المختار عشوائيًا هو الثالث: الهدف $-1 + (-100) = -101$، والتحديث $-5 + 0.5 \times (-96) = -53$. SARSA تعلم أن هذه الحالة خطرة بسبب الاستكشاف.

## جرّبها بالكود

```python
import numpy as np

H, W, START, GOAL = 4, 12, (3, 0), (3, 11)
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]

def step(state, action):
    r, c = state
    dr, dc = MOVES[action]
    r, c = min(max(r + dr, 0), H - 1), min(max(c + dc, 0), W - 1)
    if r == 3 and 0 < c < 11:
        return START, -100, False                              # سقطت من الجرف
    return (r, c), -1, (r, c) == GOAL

def learn(method, episodes=1000, alpha=0.5, epsilon=0.1, seed=0):
    rng, Q, totals = np.random.default_rng(seed), np.zeros((H, W, 4)), []
    choose = lambda s: int(rng.integers(4)) if rng.random() < epsilon else int(Q[s].argmax())
    for episode in range(episodes):
        state, total, done, steps = START, 0, False, 0
        action = choose(state)
        while not done and steps < 1000:
            nxt, reward, done = step(state, action)
            nxt_action = choose(nxt)
            follow = Q[nxt].max() if method == "Q-learning" else Q[nxt][nxt_action]   # الفرق الوحيد بين الطريقتين
            Q[state][action] += alpha * (reward + (0 if done else follow) - Q[state][action])
            state, action, total, steps = nxt, nxt_action, total + reward, steps + 1
        totals.append(total)
    state, path = START, [START]
    while state != GOAL and len(path) < 60:
        state = step(state, int(Q[state].argmax()))[0]
        path.append(state)
    return np.mean(totals[-100:]), path

for method in ("Q-learning", "SARSA"):
    online, path = learn(method)
    closest_row_to_cliff = max(r for r, c in path if 0 < c < 11)              # فوق الجرف فقط
    print(f"{method:10}: greedy path {len(path) - 1} steps, closest approach to the cliff: row {closest_row_to_cliff} "
          f"({'right on the edge' if closest_row_to_cliff == 2 else 'kept away'}), average return while learning {online:.0f}")
    grid = [["." for _ in range(W)] for _ in range(H)]
    for r, c in path:
        grid[r][c] = "o"
    for c in range(1, 11):
        grid[3][c] = "x"
    print("\n".join("   " + "".join(row) for row in grid))
```

```text
Q-learning: greedy path 13 steps, closest approach to the cliff: row 2 (right on the edge), average return while learning -44
   ............
   ............
   oooooooooooo
   oxxxxxxxxxxo
SARSA     : greedy path 17 steps, closest approach to the cliff: row 1 (kept away), average return while learning -34
   .ooooooooooo
   oo.........o
   o..........o
   oxxxxxxxxxxo
```

النتيجة هي المثال الكلاسيكي في كتاب Sutton وBarto بالضبط. Q-learning تعلم أقصر طريق، 13 خطوة على حافة الجرف مباشرة. SARSA تعلم طريقًا من 17 خطوة يصعد إلى أعلى الشبكة بعيدًا عن الحافة. لكن انظر إلى العائد أثناء التعلم: SARSA أفضل، لأن Q-learning يسقط من الجرف كلما قادته خطوة استكشاف عشوائية فوق الحافة. أيهما «أصح»؟ إذا كان الاستكشاف سيستمر، كما في روبوت يتعلم في العالم الحقيقي، فالطريق الآمن أحكم.

## أخطاء شائعة

- **معدل تعلم $\alpha$ كبير جدًا مع مكافآت عشوائية.** التقديرات تتأرجح ولا تستقر.
- **بلا استكشاف.** أفعال لم تُجرب لا تُتعلم قيمها أبدًا.
- **جدول Q لحالات كثيرة جدًا.** لا يتسع، ولا تُزار أغلب الحالات؛ نحتاج شبكة (الدرس التالي).
- **تقييم السياسة مع الاستكشاف مفعّلًا.** قس السياسة الجشعة وحدها أيضًا.
- **تحديث حالة نهائية بقيمة ما بعدها.** الحالة النهائية لا مستقبل لها.

## تمارين

**1.** $Q = 2$، و$\alpha = 0.1$، و$r = 1$، و$\gamma = 0.9$، و$\max Q(s') = 5$. ما التحديث في Q-learning؟

<details>
<summary>الحل</summary>

الهدف $1 + 4.5 = 5.5$، والجديد $2 + 0.1 \times 3.5 = 2.35$.

</details>

**2.** لماذا يُسمى Q-learning «خارج السياسة»؟

<details>
<summary>الحل</summary>

لأنه يتعلم قيم السياسة المثلى بينما يتصرف بسياسة أخرى تستكشف.

</details>

**3.** إذا خفضنا $\varepsilon$ إلى الصفر تدريجيًا، ماذا يحدث لطريق SARSA؟

<details>
<summary>الحل</summary>

يقترب من الطريق الأقصر، لأن خطر الخطوة العشوائية يختفي.

</details>

## الخلاصة

- الفرق الزمني: حدّث تقديرك بتقدير الخطوة التالية.
- Q-learning يستعمل أفضل فعل تالٍ، وSARSA الفعل المختار فعلًا.
- قسنا: Q-learning طريق 13 خطوة على الحافة، وSARSA 17 خطوة آمنة.
- SARSA أفضل أثناء التعلم لأنه يحسب حساب استكشافه.

## المراجع

1. Watkins & Dayan (1992)، [Q-learning](https://doi.org/10.1007/BF00992698)
2. Sutton & Barto (2018)، [Reinforcement Learning: An Introduction, chapter 6](http://incompleteideas.net/book/the-book-2nd.html)
3. van Seijen et al. (2009)، [A Theoretical and Empirical Analysis of Expected Sarsa](https://doi.org/10.1109/ADPRL.2009.4927542)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/03-q-learning.md) · [السابق: معضلة الاستكشاف والاستغلال](../15-reinforcement-learning/02-bandits.md) · [التالي: DQN](../15-reinforcement-learning/04-deep-q-networks.md)
<!-- /nav -->
