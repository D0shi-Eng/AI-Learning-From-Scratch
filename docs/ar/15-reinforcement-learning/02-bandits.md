<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/02-bandits.md) · [السابق: الوكيل والبيئة والمكافأة](../15-reinforcement-learning/01-agent-and-reward.md) · [التالي: Q-Learning من الصفر](../15-reinforcement-learning/03-q-learning.md)
<!-- /nav -->

# معضلة الاستكشاف والاستغلال

## ماذا ستتعلم

- مشكلة «ماكينات القمار متعددة الأذرع»: أبسط صورة للتعلم المعزز.
- المقايضة بين الاستكشاف والاستغلال.
- مقارنة الجشع وإبسلون-الجشع وUCB على ألفي تجربة.

## المشكلة

أمامك عشر ماكينات، كل واحدة تعطي مكافأة عشوائية بمتوسط مختلف لا تعرفه. لديك ألف محاولة. إذا جربت كل ماكينة مرة واخترت الأفضل للأبد، قد تكون خدعتك الصدفة. وإذا ظللت تجرب كل شيء، تضيع المحاولات على ماكينات سيئة. هذه المشكلة نفسها تواجه أي نظام يختار بين خيارات: أي إعلان يعرض، وأي دواء يجرب، وأي مقالة يقترح.

## مثال من الحياة

مطاعم مدينتك: لديك مطعم مفضل جيد. هل تذهب إليه دائمًا (استغلال)، أم تجرب مطعمًا جديدًا قد يكون أفضل أو أسوأ (استكشاف)؟ من لا يستكشف أبدًا قد يفوته أفضل مطعم، ومن يستكشف دائمًا يأكل وجبات سيئة كثيرة.

## الفكرة بالرسم

```mermaid
flowchart TB
    A["اختر ذراعًا"] --> R["مكافأة عشوائية"]
    R --> U["حدّث تقدير متوسط الذراع"]
    U --> D{"استكشف أم استغل؟"}
    D --> A
```

## الشرح

**التقدير.** لكل ذراع نحتفظ بمتوسط المكافآت التي أعطاها حتى الآن $Q(a)$ وعدد مرات تجربته $N(a)$. بعد كل مكافأة $R$ نحدث: $Q(a) \leftarrow Q(a) + (R - Q(a)) / N(a)$، وهي طريقة لحساب المتوسط دون حفظ كل القيم.

**الجشع.** اختر دائمًا الذراع ذا التقدير الأعلى. المشكلة: ذراع جيد أعطى مكافأة سيئة في أول تجربة، فتقديره منخفض، لن يُجرب مرة أخرى أبدًا. الجشع يعلق غالبًا على ذراع متوسط.

**إبسلون-الجشع.** في نسبة $\varepsilon$ من المرات (مثلًا 10%) اختر ذراعًا عشوائيًا، وفي الباقي اختر الأفضل. بسيط وفعال: كل ذراع يُجرب في النهاية بما يكفي ليُعرف متوسطه. لكنه يستكشف «بغباء»: يجرب الذراع السيئ المعروف بالقدر نفسه الذي يجرب به الذراع المجهول.

**UCB.** «التفاؤل أمام عدم اليقين»: اختر الذراع الذي يعظم $Q(a) + c\sqrt{\ln t / N(a)}$. الحد الثاني كبير للأذرع القليلة التجربة، فتُجرب لأنها «قد تكون» ممتازة، وينكمش كلما جُربت. فالاستكشاف يتركز على ما لا نعرفه، لا على ما نعرف أنه سيئ. هذه الفكرة نفسها في قلب AlphaGo عند اختيار الحركات للبحث.

## احسبها بيدك

الخطوة $t = 100$، و$c = 2$. ذراع جُرب 50 مرة بمتوسط 1.0: $1.0 + 2\sqrt{\ln 100 / 50} = 1.0 + 2 \times 0.30 = 1.61$. وذراع جُرب مرتين بمتوسط 0.5: $0.5 + 2\sqrt{4.6 / 2} = 0.5 + 3.03 = 3.53$. UCB يختار الثاني: متوسطه أقل، لكننا لا نعرف عنه شيئًا تقريبًا.

## جرّبها بالكود

```python
import numpy as np

RUNS, STEPS, ARMS = 2000, 1000, 10
true_means = np.random.default_rng(0).normal(0, 1, (RUNS, ARMS))   # ألفا مسألة، كل منها بعشرة أذرع
best_arm = true_means.argmax(1)
rows = np.arange(RUNS)

def play(strategy, epsilon=0.0, c=2.0):
    Q, N = np.zeros((RUNS, ARMS)), np.zeros((RUNS, ARMS))
    rng = np.random.default_rng(1)
    rewards, optimal = np.zeros(STEPS), np.zeros(STEPS)
    for t in range(STEPS):
        if strategy == "ucb":
            bonus = Q + c * np.sqrt(np.log(t + 1) / np.maximum(N, 1))           # التفاؤل أمام المجهول
            arm = np.where(N.min(1) == 0, N.argmin(1), bonus.argmax(1))
        else:
            arm = np.where(rng.random(RUNS) < epsilon, rng.integers(0, ARMS, RUNS), Q.argmax(1))
        reward = rng.normal(true_means[rows, arm], 1)
        N[rows, arm] += 1
        Q[rows, arm] += (reward - Q[rows, arm]) / N[rows, arm]                   # تحديث المتوسط
        rewards[t], optimal[t] = reward.mean(), (arm == best_arm).mean()
    return rewards[-100:].mean(), optimal[-100:].mean()

print(f"ideal (always the best arm): average reward {true_means.max(1).mean():.2f}")
results = {}
for name, strategy, epsilon in (("greedy", "eps", 0.0), ("epsilon 0.01", "eps", 0.01), ("epsilon 0.1", "eps", 0.1), ("UCB c=2", "ucb", 0.0)):
    results[name] = play(strategy, epsilon)
    reward, optimal = results[name]
    print(f"{name:13} last 100 steps: average reward {reward:.2f}, best arm chosen {optimal:.0%}")
print("ranking by reward, worst to best:", sorted(results, key=lambda n: results[n][0]))
```

```text
ideal (always the best arm): average reward 1.53
greedy        last 100 steps: average reward 1.03, best arm chosen 36%
epsilon 0.01  last 100 steps: average reward 1.30, best arm chosen 59%
epsilon 0.1   last 100 steps: average reward 1.36, best arm chosen 80%
UCB c=2       last 100 steps: average reward 1.49, best arm chosen 86%
ranking by reward, worst to best: ['greedy', 'epsilon 0.01', 'epsilon 0.1', 'UCB c=2']
```

الجشع يعلق: في آخر الخطوات يختار الذراع الأفضل في نحو ثلث التجارب فقط. إبسلون 0.01 أفضل، و0.1 أفضل منه لأنه يستكشف بما يكفي في ألف خطوة. وUCB يتفوق على الجميع، ومتوسط مكافأته قريب من المثالي، لأنه يركز استكشافه على الأذرع غير المعروفة. والترتيب هو بالضبط ما تتنبأ به النظرية.

## أخطاء شائعة

- **الجشع البحت.** يعلق على أول ذراع جيد بما يكفي.
- **إبسلون ثابت للأبد.** يستمر في إضاعة محاولات بعد أن عرفنا الأفضل؛ خفضه تدريجيًا.
- **قياس استراتيجية بتجربة واحدة.** العشوائية كبيرة؛ كرر مئات المرات.
- **تجاهل أن المتوسطات قد تتغير مع الزمن.** استعمل متوسطًا متحركًا يعطي وزنًا أكبر للحديث.
- **ظن أن اختبار A/B ثابت التقسيم دائمًا أفضل.** الـbandits تقلل الخسارة أثناء التجربة.

## تمارين

**1.** ذراع متوسطه 2.0 بعد 4 محاولات، والمكافأة الخامسة 7. ما المتوسط الجديد؟

<details>
<summary>الحل</summary>

$2.0 + (7 - 2.0) / 5 = 3.0$.

</details>

**2.** مع $\varepsilon = 0.1$ وعشرة أذرع، ما احتمال اختيار ذراع معين سيئ في خطوة ما؟

<details>
<summary>الحل</summary>

$0.1 \times 1/10 = 0.01$، إذا لم يكن الأفضل في التقدير.

</details>

**3.** لماذا يقل حد الاستكشاف في UCB مع زيادة $N(a)$؟

<details>
<summary>الحل</summary>

لأن تقديرنا للذراع يصير أدق، فلا داعي للتفاؤل بشأنه.

</details>

## الخلاصة

- الـbandit: اختيار متكرر بين خيارات مجهولة المكافأة.
- التحدي: الاستكشاف مقابل الاستغلال.
- إبسلون-الجشع بسيط، وUCB يستكشف بذكاء نحو المجهول.
- قسنا على ألفي تجربة: UCB > إبسلون 0.1 > إبسلون 0.01 > الجشع.

## المراجع

1. Sutton & Barto (2018)، [Reinforcement Learning: An Introduction, chapter 2](http://incompleteideas.net/book/the-book-2nd.html)
2. Auer, Cesa-Bianchi & Fischer (2002)، [Finite-time Analysis of the Multiarmed Bandit Problem](https://doi.org/10.1023/A:1013689704352)
3. Lattimore & Szepesvári (2020)، [Bandit Algorithms](https://tor-lattimore.com/downloads/book/book.pdf)

<!-- nav -->
[الفهرس](README.md) · [English](../../en/15-reinforcement-learning/02-bandits.md) · [السابق: الوكيل والبيئة والمكافأة](../15-reinforcement-learning/01-agent-and-reward.md) · [التالي: Q-Learning من الصفر](../15-reinforcement-learning/03-q-learning.md)
<!-- /nav -->
