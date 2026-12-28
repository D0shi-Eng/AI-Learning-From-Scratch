<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/01-what-is-an-agent.md) · [السابق: ذاكرة المساعد](../21-prompting-and-rag/08-memory.md) · [التالي: استدعاء الأدوات](../22-agents/02-tool-calling.md)
<!-- /nav -->

# ما هو الوكيل؟

## ماذا ستتعلم

- ما الذي يجعل البرنامج «وكيلًا»: يرى، ويقرر، ويفعل، ويكرر حتى يبلغ هدفًا.
- الفرق بين محادثة، وسير عمل ثابت، ووكيل.
- لماذا يتفوق الوكيل الذي يخطط على الوكيل الذي يتفاعل فقط، بقياس على مئات الخرائط.

## المشكلة

تطلب من نموذج لغوي «احجز لي أرخص رحلة إلى جدة الخميس القادم». الجواب النصي وحده لا يكفي: يجب أن يبحث في مواقع، ويقارن، ويتحقق من التاريخ، وقد يكتشف أن الخميس لا رحلات فيه فيقترح الأربعاء. هذه سلسلة قرارات، كل قرار يعتمد على نتيجة سابقه. لا يمكن كتابتها مسبقًا كخطوات ثابتة، لأنك لا تعرف ما سيجده البحث. هذا هو العمل الذي نريد من «وكيل» أن يفعله.

## مثال من الحياة

سائق سيارة أجرة جديد في مدينة لا يعرفها: إذا سار في أي شارع يبدو متجهًا نحو الوجهة، فقد يدخل طريقًا مسدودًا ويضيع. أما إذا نظر إلى الخريطة أولًا، وخطط المسار، ثم سار وراقب الطريق وعدل عند الإغلاق، فسيصل. كلاهما «يقود»، لكن الثاني وكيل يخطط ويراقب ويصحح.

## الفكرة بالرسم

```mermaid
flowchart LR
    G["الهدف"] --> D["قرر: ما الخطوة التالية؟"]
    D --> A["افعل: استدعِ أداة"]
    A --> O["لاحظ: ماذا حدث؟"]
    O --> D
    D -->|"بلغت الهدف"| F["الجواب"]
```

## الشرح

**التعريف.** الوكيل نظام يرى بيئته، ويقرر فعلًا، وينفذه، ثم يرى النتيجة ويقرر من جديد، حتى يبلغ هدفًا. رأينا الفكرة في التعلم المعزز (الوحدة 15): وكيل وبيئة ومكافأة. وفي عالم النماذج اللغوية، «العقل» نموذج لغوي، و«الأفعال» استدعاء أدوات: بحث، وحساب، وقراءة ملف، وإرسال رسالة. والنموذج يقرأ نتيجة كل أداة ويقرر الخطوة التالية.

**محادثة، سير عمل، وكيل.** المحادثة: سؤال وجواب، بلا أفعال. وسير العمل (Workflow): خطوات ثابتة كتبها مبرمج، قد يستعمل نموذجًا في بعضها، مثل «استخرج البيانات ثم لخصها ثم أرسلها». والوكيل: النموذج نفسه يقرر عدد الخطوات وترتيبها. سير العمل أوثق وأرخص وأسهل اختبارًا، فاستعمله حين تعرف الخطوات مسبقًا. والوكيل أمرن، لكنه أصعب ضبطًا. القاعدة العملية: ابدأ بأبسط حل يعمل.

**وكيل متفاعل ووكيل مخطط.** الوكيل المتفاعل (Reflex) يقرر من الملاحظة الحالية فقط: «تحرك نحو الهدف». سريع وبسيط، لكنه يعلق أمام العوائق. والوكيل المخطط يبني نموذجًا للعالم، ويبحث فيه عن طريق كامل قبل أن يتحرك. النماذج اللغوية تجمع الاثنين: تفكر بخطة (الوحدة 11، الاستدلال)، ثم تتفاعل مع ما يحدث.

**مستويات الاستقلالية.** ليس كل وكيل يجب أن يفعل كل شيء وحده. أخطر الأفعال، كالدفع والحذف والإرسال، تحتاج موافقة إنسان. وكيل جيد التصميم يعرف متى يتوقف ويسأل. وسنقيس هذا في درس تقييم الوكلاء.

## احسبها بيدك

شبكة 3×3، البداية في الزاوية اليسرى العليا، والهدف في اليمنى السفلى، وجدار في الخانة الوسطى. الوكيل المتفاعل يتحرك يمينًا أو أسفل نحو الهدف؛ كلاهما ممكن هنا، فيصل في 4 خطوات. لكن لو كان الجدار يسد الطريق الأقرب في خريطة أكبر، يتحرك المتفاعل نحو الجدار ويعلق. أما البحث بالعرض أولًا (BFS) فيجرب كل الخانات على بعد 1 ثم 2 ثم 3، فيجد أقصر طريق إن وُجد.

## جرّبها بالكود

```python
from collections import deque
import numpy as np

MOVES = [(0, 1), (1, 0), (0, -1), (-1, 0)]

def reflex(grid, start, goal, limit=100):
    position, steps = start, 0
    while position != goal and steps < limit:
        options = [(position[0] + dr, position[1] + dc) for dr, dc in MOVES]
        options = [p for p in options if 0 <= p[0] < len(grid) and 0 <= p[1] < len(grid) and not grid[p]]
        if not options:
            return None
        position = min(options, key=lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1]))   # الأقرب للهدف الآن فقط
        steps += 1
    return steps if position == goal else None

def planner(grid, start, goal):
    distance, queue = {start: 0}, deque([start])
    while queue:                                                    # BFS: كل الخانات على بعد 1 ثم 2 ثم 3
        cell = queue.popleft()
        if cell == goal:
            return distance[cell]
        for dr, dc in MOVES:
            nxt = (cell[0] + dr, cell[1] + dc)
            if 0 <= nxt[0] < len(grid) and 0 <= nxt[1] < len(grid) and not grid[nxt] and nxt not in distance:
                distance[nxt] = distance[cell] + 1
                queue.append(nxt)
    return None

grid = np.zeros((3, 3), bool)
grid[1, 1] = True
print("3x3 with a wall in the middle: reflex", reflex(grid, (0, 0), (2, 2)), "steps, planner", planner(grid, (0, 0), (2, 2)), "steps")

rng = np.random.default_rng(0)
results = {"reflex": [], "planner": []}
solvable = 0
for _ in range(500):
    grid = rng.random((12, 12)) < 0.3                              # 30% من الخانات جدران
    grid[0, 0] = grid[11, 11] = False
    best = planner(grid, (0, 0), (11, 11))
    if best is None:
        continue
    solvable += 1
    results["planner"].append(best)
    results["reflex"].append(reflex(grid, (0, 0), (11, 11)))
reached = [r for r in results["reflex"] if r is not None]
print(f"{solvable} solvable maps out of 500")
print(f"planner reached the goal on {len(results['planner'])}/{solvable} maps")
print(f"reflex reached the goal on {len(reached)}/{solvable} maps ({len(reached) / solvable:.0%})")
print(f"when both arrive, reflex used the shortest path {np.mean([r == b for r, b in zip(results['reflex'], results['planner']) if r is not None]):.0%} of the time")
```

```text
3x3 with a wall in the middle: reflex 4 steps, planner 4 steps
257 solvable maps out of 500
planner reached the goal on 257/257 maps
reflex reached the goal on 17/257 maps (7%)
when both arrive, reflex used the shortest path 100% of the time
```

في الشبكة الصغيرة، وصل الاثنان في 4 خطوات. لكن على خرائط حقيقية فيها عوائق كثيرة، وصل المخطط إلى الهدف في كل خريطة قابلة للحل، والمتفاعل في 7% منها فقط: يعلق بين جدارين، أو يدور بين خانتين حتى ينفد حده. وحين يصل، يصل من أقصر طريق، لأن الخرائط التي ينجح فيها سهلة أصلًا. الدرس: التخطيط قبل الفعل يحل مسائل يعجز عنها التفاعل، وهذا ما تضيفه النماذج اللغوية للوكلاء.

## أخطاء شائعة

- **وكيل حيث يكفي سير عمل.** خطوات معروفة مسبقًا لا تحتاج قرارات النموذج.
- **وكيل بلا حد للخطوات.** قد يدور بلا نهاية ويستهلك المال.
- **أفعال خطيرة بلا موافقة إنسان.** الدفع والحذف والإرسال تحتاج تأكيدًا.
- **الحكم على الوكيل بمثال واحد.** نجاحه في خريطة سهلة لا يعني نجاحه في الصعبة.
- **الخلط بين الكلام والفعل.** النموذج الذي يقول «حجزت» لم يحجز إلا إذا استُدعيت الأداة فعلًا.

## تمارين

**1.** صنف: برنامج يستخرج الفواتير كل ليلة، ثم يلخصها، ثم يرسلها بالبريد، بالترتيب نفسه دائمًا.

<details>
<summary>الحل</summary>

سير عمل: الخطوات ثابتة، حتى لو استعمل نموذجًا في التلخيص.

</details>

**2.** في شبكة بلا جدران، هل يصل الوكيل المتفاعل دائمًا من أقصر طريق؟

<details>
<summary>الحل</summary>

نعم: كل خطوة تقلل المسافة إلى الهدف بواحد.

</details>

**3.** لماذا يحتاج الوكيل إلى «ملاحظة» نتيجة كل فعل؟

<details>
<summary>الحل</summary>

لأن العالم قد لا يستجيب كما توقع: أداة تفشل أو نتيجة غير متوقعة، فيعدل خطته.

</details>

## الخلاصة

- الوكيل: يرى، ويقرر، ويفعل، ويكرر حتى الهدف.
- سير العمل للخطوات المعروفة، والوكيل للقرارات التي تعتمد على النتائج.
- قسنا: المخطط حل كل الخرائط القابلة للحل، والمتفاعل 7% منها.
- الأفعال الخطيرة تحتاج حدًا وموافقة إنسان.

## المراجع

1. Russell & Norvig (2020)، [Artificial Intelligence: A Modern Approach, 4th edition](https://aima.cs.berkeley.edu/)
2. Anthropic (2024)، [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
3. Wang et al. (2023)، [A Survey on Large Language Model based Autonomous Agents](https://arxiv.org/abs/2308.11432)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/22-agents/01-what-is-an-agent.md) · [السابق: ذاكرة المساعد](../21-prompting-and-rag/08-memory.md) · [التالي: استدعاء الأدوات](../22-agents/02-tool-calling.md)
<!-- /nav -->
