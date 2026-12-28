<!-- nav -->
[الفهرس](README.md) · [English](../../en/25-robotics-and-world-models/02-search-and-planning.md) · [السابق: الإحساس والتخطيط والفعل](../25-robotics-and-world-models/01-sense-plan-act.md) · [التالي: المحاكاة](../25-robotics-and-world-models/03-simulation.md)
<!-- /nav -->

# البحث وتخطيط المسار

## ماذا ستتعلم

- تحويل مشكلة الحركة إلى بحث في رسم: خلايا، وحواف، وتكاليف.
- البحث بالعرض أولًا، وخوارزمية Dijkstra، وA* مع دالة تقدير.
- لماذا يجد A* المسار الأقصر نفسه بفحص خلايا أقل، ومتى يخطئ، بقياس.

## المشكلة

روبوت توصيل في مستودع يجب أن يصل من الباب إلى رف بعيد. أمامه جدران، وممرات ضيقة، ومنطقة مبللة تبطئه. يمكنه أن يجرب كل الطرق الممكنة، لكن عددها هائل في مستودع كبير، والروبوت يحتاج القرار في جزء من الثانية. كيف يجد أقصر طريق، أو أرخصه، بسرعة؟

## مثال من الحياة

تبحث عن صديقك في مدينة لا تعرفها. طريقة: تفتش كل الشوارع القريبة، ثم الأبعد، ثم الأبعد، في دوائر تتسع. ستجده، لكن ببطء. طريقة أذكى: تعرف أنه في الشمال، فتبدأ بالشوارع التي تقربك من الشمال، وتؤجل ما يبعدك عنه. هذا الفرق بين Dijkstra وA*: الثانية تعرف اتجاه الهدف.

## الفكرة بالرسم

```mermaid
flowchart LR
    S["البداية"] --> Q["قائمة أولويات: الخلية الأرخص أولًا"]
    Q --> X["افحص الخلية: هل هي الهدف؟"]
    X -->|"لا"| N["أضف جيرانها بتكلفتهم"]
    N --> Q
    X -->|"نعم"| P["تتبع المسار للخلف"]
```

## الشرح

**الخريطة كرسم.** نقسم المستودع إلى شبكة خلايا. كل خلية حرة عقدة، وكل خليتين متجاورتين حافة. وللحافة تكلفة: 1 للخطوة العادية، و5 للخلية المبللة. ومشكلة «أقصر طريق» صارت: أرخص مسار في الرسم من عقدة البداية إلى عقدة الهدف.

**البحث بالعرض وDijkstra.** البحث بالعرض أولًا يفحص الخلايا بترتيب عدد الخطوات: يجد أقل عدد خطوات، لكنه يتجاهل التكاليف، فقد يمر في المنطقة المبللة. وDijkstra يفحص الخلايا بترتيب التكلفة المتراكمة من البداية، باستعمال قائمة أولويات: الأرخص أولًا. يجد الأرخص دائمًا، لكنه يتسع في كل الاتجاهات بالتساوي، حتى البعيدة عن الهدف.

**A*.** يرتب الخلايا بـ$f = g + h$: $g$ التكلفة من البداية، و$h$ تقدير التكلفة المتبقية إلى الهدف. على شبكة بخطوات أفقية ورأسية، تقدير جيد هو مسافة مانهاتن: $|x_1 - x_2| + |y_1 - y_2|$. إذا لم يبالغ التقدير أبدًا (لا يقول أكثر من التكلفة الحقيقية)، يجد A* المسار الأرخص مضمونًا، ويفحص خلايا أقل بكثير. وإذا بالغ، يصير أسرع لكنه قد يعيد مسارًا ليس الأرخص. هذه مقايضة يختارها المهندس بوعي.

## احسبها بيدك

البداية (0, 0) والهدف (3, 4). مسافة مانهاتن $3 + 4 = 7$. الخلية (1, 0) بعد خطوة: $g = 1$، و$h = 2 + 4 = 6$، فـ$f = 7$. ولو اتجهنا بعيدًا إلى (−1, 0): $g = 1$، و$h = 4 + 4 = 8$، فـ$f = 9$. A* يفحص (1, 0) أولًا، ويؤجل (−1, 0)، لأنها تبعد عن الهدف. Dijkstra يرى الخليتين متساويتين ($g = 1$ لكل منهما)، فيفحص الاثنتين.

## جرّبها بالكود

```python
import heapq
from collections import deque
import numpy as np

rng = np.random.default_rng(0)
SIZE = 40
walls = rng.random((SIZE, SIZE)) < 0.25
walls[18:22, 5:35] = False
cost = np.ones((SIZE, SIZE))
cost[10:30, 15:25] = 5                                                # منطقة مبللة: كل خطوة فيها بـ5
start, goal = (0, 0), (SIZE - 1, SIZE - 1)
walls[start] = walls[goal] = False

def neighbours(cell):
    r, c = cell
    for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
        if 0 <= nr < SIZE and 0 <= nc < SIZE and not walls[nr, nc]:
            yield (nr, nc)

def path_cost(came_from):
    if goal not in came_from:
        return None
    total, cell = 0.0, goal
    while cell != start:
        total += cost[cell]
        cell = came_from[cell]
    return total

def bfs():
    came_from, queue = {start: None}, deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            break
        for nxt in neighbours(cell):
            if nxt not in came_from:
                came_from[nxt] = cell
                queue.append(nxt)
    return path_cost(came_from), len(came_from)

def best_first(heuristic_weight):
    """الوزن 0 = Dijkstra، و1 = A*، وأكبر من 1 = A* مبالغ"""
    h = lambda cell: heuristic_weight * (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1]))
    came_from, best, queue, examined = {start: None}, {start: 0.0}, [(h(start), start)], 0
    while queue:
        _, cell = heapq.heappop(queue)                                # الأقل f أولًا
        examined += 1
        if cell == goal:
            break
        for nxt in neighbours(cell):
            g = best[cell] + cost[nxt]
            if g < best.get(nxt, float("inf")):
                best[nxt], came_from[nxt] = g, cell
                heapq.heappush(queue, (g + h(nxt), nxt))
    return path_cost(came_from), examined

print(f"by hand: f(1, 0) = {1 + 2 + 4}, f(-1, 0) = {1 + 4 + 4}")
results = {"breadth-first": bfs(), "Dijkstra": best_first(0), "A* (Manhattan)": best_first(1), "A* overestimating x3": best_first(3)}
cheapest = results["Dijkstra"][0]
for name, (total, examined) in results.items():
    print(f"{name:21} path cost {total:5.0f} ({'cheapest' if total == cheapest else f'{total / cheapest - 1:+.0%} vs cheapest'}), cells examined {examined}")
```

```text
by hand: f(1, 0) = 7, f(-1, 0) = 9
breadth-first         path cost   106 (+32% vs cheapest), cells examined 1233
Dijkstra              path cost    80 (cheapest), cells examined 1233
A* (Manhattan)        path cost    80 (cheapest), cells examined 479
A* overestimating x3  path cost    90 (+12% vs cheapest), cells examined 105
```

الحساب اليدوي مطابق. والبحث بالعرض وجد أقل عدد خطوات، لكن مساره عبر المنطقة المبللة أغلى من الأرخص. وDijkstra وA* وجدا التكلفة الدنيا نفسها، لكن A* فحص خلايا أقل، لأن مسافة مانهاتن وجهته نحو الهدف. وA* المبالغ (تقدير مضروب في 3) فحص خلايا أقل بكثير، لكن مساره أغلى: سرعة مقابل جودة. ولاحظ أن عدد الخلايا التي فحصها البحث بالعرض هو كل ما زاره، لأنه لا يتوقف إلا عند الهدف بعد أن يتسع في كل اتجاه.

## أخطاء شائعة

- **البحث بالعرض حين تختلف التكاليف.** يجد أقل خطوات، لا أرخص طريق.
- **تقدير مبالغ دون قصد.** A* يفقد ضمان الأرخص.
- **مسافة إقليدية مع حركة شبكية رباعية فقط.** صالحة لكنها أضعف من مانهاتن؛ اختر تقديرًا يناسب الحركة.
- **شبكة دقيقة جدًا.** عدد الخلايا ينفجر؛ اختر الدقة حسب حجم الروبوت.
- **التخطيط مرة واحدة في عالم متغير.** أعد التخطيط حين تظهر عقبة جديدة.

## تمارين

**1.** البداية (2, 2) والهدف (7, 5). ما مسافة مانهاتن؟

<details>
<summary>الحل</summary>

$|7 - 2| + |5 - 2| = 5 + 3 = 8$.

</details>

**2.** لماذا يساوي A* بتقدير صفر خوارزمية Dijkstra؟

<details>
<summary>الحل</summary>

لأن $f = g + 0 = g$: الترتيب بالتكلفة من البداية فقط، وهذا تعريف Dijkstra.

</details>

**3.** إذا كانت أرخص خطوة في الخريطة تكلف 1، هل مسافة مانهاتن تبالغ؟

<details>
<summary>الحل</summary>

لا: كل خطوة تكلف 1 على الأقل، وأي مسار يحتاج على الأقل مسافة مانهاتن خطوات، فالتكلفة الحقيقية لا تقل عنها.

</details>

## الخلاصة

- الخريطة رسم: خلايا وحواف بتكاليف.
- البحث بالعرض لأقل خطوات، وDijkstra لأرخص مسار، وA* لأرخص مسار بفحص أقل.
- قسنا: A* وجد الأرخص بخلايا أقل، والتقدير المبالغ أسرع بمسار أغلى.

## المراجع

1. Dijkstra (1959)، [A note on two problems in connexion with graphs](https://doi.org/10.1007/BF01386390)
2. Hart, Nilsson & Raphael (1968)، [A Formal Basis for the Heuristic Determination of Minimum Cost Paths](https://doi.org/10.1109/TSSC.1968.300136)
3. LaValle (2006)، [Planning Algorithms](https://lavalle.pl/planning/)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/25-robotics-and-world-models/02-search-and-planning.md) · [السابق: الإحساس والتخطيط والفعل](../25-robotics-and-world-models/01-sense-plan-act.md) · [التالي: المحاكاة](../25-robotics-and-world-models/03-simulation.md)
<!-- /nav -->
